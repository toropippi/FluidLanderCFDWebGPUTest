const WX: u32 = 192u;
const WY: u32 = 144u;
const CELL_COUNT: u32 = WX * WY;
const DT: f32 = 1.0;
const ALPHA: f32 = 1.79;
const LIMITF: f32 = 0.85;
const CIP_TRANSVERSE_EPS: f32 = 0.001;
const REPAIR_BLEND: f32 = 0.1;
const ADVECT_CIP: u32 = 0u;
const ADVECT_SEMI_LINEAR: u32 = 1u;
const ADVECT_UPWIND: u32 = 2u;
const ADVECT_LAX_WENDROFF: u32 = 3u;
const ADVECT_MACCORMACK: u32 = 4u;
const ADVECT_BFECC: u32 = 5u;
const ADVECT_WENO: u32 = 6u;
const ADVECT_CENTRAL: u32 = 7u;
const ADVECT_QUICK: u32 = 8u;
const ADVECT_QUICKEST: u32 = 9u;
const ADVECT_KAWAMURA_KUWABARA: u32 = 10u;
const ADVECT_ENO: u32 = 11u;
const ADVECT_QUICK_RK: u32 = 12u;
const ADVECT_QUICKEST_RK: u32 = 13u;
const ADVECT_ENO_RK: u32 = 14u;
const ADVECT_WENO_RK: u32 = 15u;
const ADVECT_RCIP: u32 = 16u;

const CELL_STRIDE: u32 = 19u;
const F_YU: u32 = 0u;
const F_YUN: u32 = 1u;
const F_YUV: u32 = 2u;
const F_YV: u32 = 3u;
const F_YVN: u32 = 4u;
const F_YVU: u32 = 5u;
const F_GXU: u32 = 6u;
const F_GYU: u32 = 7u;
const F_GXV: u32 = 8u;
const F_GYV: u32 = 9u;
const F_GXD0: u32 = 10u;
const F_GYD0: u32 = 11u;
const F_GXD1: u32 = 12u;
const F_GYD1: u32 = 13u;
const F_YPN: u32 = 14u;
const F_DIV: u32 = 15u;
const F_DIVEX: u32 = 16u;
const F_RKU0: u32 = 17u;
const F_RKV0: u32 = 18u;

const WALL_STRIDE: u32 = 4u;
const W_KABEP: u32 = 0u;
const W_KABEPORI: u32 = 1u;
const W_KABEX: u32 = 2u;
const W_KABEY: u32 = 3u;

struct Edit {
  x: u32,
  y: u32,
  mode: u32,
  advectionMode: u32,
};

@group(0) @binding(0) var<storage, read_write> cells: array<f32>;
@group(0) @binding(1) var<storage, read_write> walls: array<u32>;
@group(0) @binding(2) var<uniform> edit: Edit;

fn wrap(v: i32, size: i32) -> i32 {
  return ((v % size) + size) % size;
}

fn idx_i(x: i32, y: i32) -> u32 {
  return u32(wrap(x, i32(WX))) + u32(wrap(y, i32(WY))) * WX;
}

fn cell_off(c: u32, field: u32) -> u32 {
  return c * CELL_STRIDE + field;
}

fn wall_off(c: u32, field: u32) -> u32 {
  return c * WALL_STRIDE + field;
}

fn rf(c: u32, field: u32) -> f32 {
  return cells[cell_off(c, field)];
}

fn wf(c: u32, field: u32, value: f32) {
  cells[cell_off(c, field)] = value;
}

fn rw(c: u32, field: u32) -> u32 {
  return walls[wall_off(c, field)];
}

fn ww(c: u32, field: u32, value: u32) {
  walls[wall_off(c, field)] = value;
}

fn rfi(x: i32, y: i32, field: u32) -> f32 {
  return rf(idx_i(x, y), field);
}

fn clamp_limit(v: f32) -> f32 {
  return clamp(v, -LIMITF, LIMITF);
}

fn safe_nonzero(v: f32) -> f32 {
  let eps = 0.000001;
  if (abs(v) > eps) {
    return v;
  }
  if (v < 0.0) {
    return -eps;
  }
  return eps;
}

fn rcip_coeff(f0: f32, f1: f32, d0: f32, d1: f32, interval: f32) -> vec4<f32> {
  if (abs(interval) < 0.5) {
    return vec4<f32>(d0, 0.0, 0.0, 0.0);
  }
  let slope = (f1 - f0) / interval;
  let left = slope - d0;
  let right = d1 - slope;
  var beta = 0.0;
  if (abs(left) > 0.000001 || abs(right) > 0.000001) {
    beta = (abs(left / safe_nonzero(right)) - 1.0) / interval;
  }
  let a1 = d0 + f0 * beta;
  let a3 = (d0 - slope + (d1 - slope) * (1.0 + beta * interval)) / (interval * interval);
  let a2 = slope * beta + (slope - d0) / interval - a3 * interval;
  return vec4<f32>(a1, a2, a3, beta);
}

fn rcip_eval_1d(f0: f32, f1: f32, d0: f32, d1: f32, interval: f32, x: f32) -> vec2<f32> {
  let coef = rcip_coeff(f0, f1, d0, d1, interval);
  let numerator = f0 + coef.x * x + coef.y * x * x + coef.z * x * x * x;
  let denominator = safe_nonzero(1.0 + coef.w * x);
  let numerator_dx = coef.x + 2.0 * coef.y * x + 3.0 * coef.z * x * x;
  let derivative = (numerator_dx * denominator - coef.w * numerator) / (denominator * denominator);
  return vec2<f32>(numerator / denominator, derivative);
}

fn rcip_sample_x(field: u32, gx_field: u32, x: i32, y: i32, xx: f32, isn: i32) -> vec2<f32> {
  let c0 = idx_i(x, y);
  let c1 = idx_i(x - isn, y);
  return rcip_eval_1d(
    rf(c0, field),
    rf(c1, field),
    rf(c0, gx_field),
    rf(c1, gx_field),
    -f32(isn),
    xx
  );
}

fn rcip_split_x_then_y(field: u32, gx_field: u32, x: i32, y: i32, xx: f32, yy: f32, isn: i32, jsn: i32) -> vec3<f32> {
  let y0 = y;
  let y1 = y - jsn;

  let value_y0 = rcip_sample_x(field, gx_field, x, y0, xx, isn);
  let value_y1 = rcip_sample_x(field, gx_field, x, y1, xx, isn);

  let value_y0p = rcip_sample_x(field, gx_field, x, y0 + 1, xx, isn);
  let value_y0m = rcip_sample_x(field, gx_field, x, y0 - 1, xx, isn);
  let value_y1p = rcip_sample_x(field, gx_field, x, y1 + 1, xx, isn);
  let value_y1m = rcip_sample_x(field, gx_field, x, y1 - 1, xx, isn);

  let dy0 = 0.5 * (value_y0p.x - value_y0m.x);
  let dy1 = 0.5 * (value_y1p.x - value_y1m.x);
  let y_value = rcip_eval_1d(value_y0.x, value_y1.x, dy0, dy1, -f32(jsn), yy);

  let gx_dy0 = 0.5 * (value_y0p.y - value_y0m.y);
  let gx_dy1 = 0.5 * (value_y1p.y - value_y1m.y);
  let y_gx = rcip_eval_1d(value_y0.y, value_y1.y, gx_dy0, gx_dy1, -f32(jsn), yy);

  return vec3<f32>(y_value.x, y_gx.x, y_value.y);
}

fn sample_linear_field(field: u32, x: f32, y: f32) -> f32 {
  let x0f = floor(x);
  let y0f = floor(y);
  let tx = x - x0f;
  let ty = y - y0f;
  let x0 = i32(x0f);
  let y0 = i32(y0f);
  let f00 = rfi(x0, y0, field);
  let f10 = rfi(x0 + 1, y0, field);
  let f01 = rfi(x0, y0 + 1, field);
  let f11 = rfi(x0 + 1, y0 + 1, field);
  return mix(mix(f00, f10, tx), mix(f01, f11, tx), ty);
}

fn upwind_dx(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  if (velocity >= 0.0) {
    return rfi(i, j, field) - rfi(i - 1, j, field);
  }
  return rfi(i + 1, j, field) - rfi(i, j, field);
}

fn upwind_dy(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  if (velocity >= 0.0) {
    return rfi(i, j, field) - rfi(i, j - 1, field);
  }
  return rfi(i, j + 1, field) - rfi(i, j, field);
}

fn upwind_euler_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  return rf(c, field) - DT * (ax * upwind_dx(field, i, j, ax) + ay * upwind_dy(field, i, j, ay));
}

fn central_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  let dx = 0.5 * (rfi(i + 1, j, field) - rfi(i - 1, j, field));
  let dy = 0.5 * (rfi(i, j + 1, field) - rfi(i, j - 1, field));
  return rf(c, field) - DT * (ax * dx + ay * dy);
}

fn lax_wendroff_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let f0 = rf(c, field);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  let fx = 0.5 * (rfi(i + 1, j, field) - rfi(i - 1, j, field));
  let fy = 0.5 * (rfi(i, j + 1, field) - rfi(i, j - 1, field));
  let fxx = rfi(i + 1, j, field) - 2.0 * f0 + rfi(i - 1, j, field);
  let fyy = rfi(i, j + 1, field) - 2.0 * f0 + rfi(i, j - 1, field);
  let fxy = 0.25 * (
    rfi(i + 1, j + 1, field) - rfi(i + 1, j - 1, field) -
    rfi(i - 1, j + 1, field) + rfi(i - 1, j - 1, field)
  );
  return f0 - DT * (ax * fx + ay * fy) +
    0.5 * DT * DT * (ax * ax * fxx + 2.0 * ax * ay * fxy + ay * ay * fyy);
}

fn mac_predict(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  return upwind_euler_value(field, ax_field, ay_field, i, j);
}

fn maccormack_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  let p0 = mac_predict(field, ax_field, ay_field, i, j);

  var dxp: f32;
  if (ax >= 0.0) {
    dxp = mac_predict(field, ax_field, ay_field, i + 1, j) - p0;
  } else {
    dxp = p0 - mac_predict(field, ax_field, ay_field, i - 1, j);
  }

  var dyp: f32;
  if (ay >= 0.0) {
    dyp = mac_predict(field, ax_field, ay_field, i, j + 1) - p0;
  } else {
    dyp = p0 - mac_predict(field, ax_field, ay_field, i, j - 1);
  }

  return 0.5 * (rf(c, field) + p0 - DT * (ax * dxp + ay * dyp));
}

fn forward_linear_at_cell(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  return sample_linear_field(field, f32(i) - rf(c, ax_field) * DT, f32(j) - rf(c, ay_field) * DT);
}

fn sample_forward_linear(field: u32, ax_field: u32, ay_field: u32, x: f32, y: f32) -> f32 {
  let x0f = floor(x);
  let y0f = floor(y);
  let tx = x - x0f;
  let ty = y - y0f;
  let x0 = i32(x0f);
  let y0 = i32(y0f);
  let f00 = forward_linear_at_cell(field, ax_field, ay_field, x0, y0);
  let f10 = forward_linear_at_cell(field, ax_field, ay_field, x0 + 1, y0);
  let f01 = forward_linear_at_cell(field, ax_field, ay_field, x0, y0 + 1);
  let f11 = forward_linear_at_cell(field, ax_field, ay_field, x0 + 1, y0 + 1);
  return mix(mix(f00, f10, tx), mix(f01, f11, tx), ty);
}

fn bfecc_backward_error(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let back = sample_forward_linear(field, ax_field, ay_field, f32(i) + rf(c, ax_field) * DT, f32(j) + rf(c, ay_field) * DT);
  return 0.5 * (rf(c, field) - back);
}

fn corrected_at_cell(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  return rf(c, field) + bfecc_backward_error(field, ax_field, ay_field, i, j);
}

fn sample_corrected(field: u32, ax_field: u32, ay_field: u32, x: f32, y: f32) -> f32 {
  let x0f = floor(x);
  let y0f = floor(y);
  let tx = x - x0f;
  let ty = y - y0f;
  let x0 = i32(x0f);
  let y0 = i32(y0f);
  let f00 = corrected_at_cell(field, ax_field, ay_field, x0, y0);
  let f10 = corrected_at_cell(field, ax_field, ay_field, x0 + 1, y0);
  let f01 = corrected_at_cell(field, ax_field, ay_field, x0, y0 + 1);
  let f11 = corrected_at_cell(field, ax_field, ay_field, x0 + 1, y0 + 1);
  return mix(mix(f00, f10, tx), mix(f01, f11, tx), ty);
}

fn bfecc_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  return sample_corrected(field, ax_field, ay_field, f32(i) - rf(c, ax_field) * DT, f32(j) - rf(c, ay_field) * DT);
}

fn quick_face_x(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(i + 1, i, positive);
  let fm = rfi(base - s, j, field);
  let f0 = rfi(base, j, field);
  let fp = rfi(base + s, j, field);
  return (-fm + 6.0 * f0 + 3.0 * fp) / 8.0;
}

fn quick_face_y(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(j + 1, j, positive);
  let fm = rfi(i, base - s, field);
  let f0 = rfi(i, base, field);
  let fp = rfi(i, base + s, field);
  return (-fm + 6.0 * f0 + 3.0 * fp) / 8.0;
}

fn quick_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  let dx = quick_face_x(field, i, j, ax) - quick_face_x(field, i - 1, j, ax);
  let dy = quick_face_y(field, i, j, ay) - quick_face_y(field, i, j - 1, ay);
  return rf(c, field) - DT * (ax * dx + ay * dy);
}

fn quickest_face_x(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(i + 1, i, positive);
  let a = abs(velocity * DT);
  let fm = rfi(base - s, j, field);
  let f0 = rfi(base, j, field);
  let fp = rfi(base + s, j, field);
  return 0.5 * (f0 + fp) - ((1.0 - a * a) / 6.0) * (fp - 2.0 * f0 + fm);
}

fn quickest_face_y(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(j + 1, j, positive);
  let a = abs(velocity * DT);
  let fm = rfi(i, base - s, field);
  let f0 = rfi(i, base, field);
  let fp = rfi(i, base + s, field);
  return 0.5 * (f0 + fp) - ((1.0 - a * a) / 6.0) * (fp - 2.0 * f0 + fm);
}

fn quickest_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  let dx = quickest_face_x(field, i, j, ax) - quickest_face_x(field, i - 1, j, ax);
  let dy = quickest_face_y(field, i, j, ay) - quickest_face_y(field, i, j - 1, ay);
  return rf(c, field) - DT * (ax * dx + ay * dy);
}

fn kawamura_kuwabara_dx(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  if (velocity >= 0.0) {
    return (2.0 * rfi(i + 1, j, field) + 3.0 * rfi(i, j, field) - 6.0 * rfi(i - 1, j, field) + rfi(i - 2, j, field)) / 6.0;
  }
  return (-2.0 * rfi(i - 1, j, field) - 3.0 * rfi(i, j, field) + 6.0 * rfi(i + 1, j, field) - rfi(i + 2, j, field)) / 6.0;
}

fn kawamura_kuwabara_dy(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  if (velocity >= 0.0) {
    return (2.0 * rfi(i, j + 1, field) + 3.0 * rfi(i, j, field) - 6.0 * rfi(i, j - 1, field) + rfi(i, j - 2, field)) / 6.0;
  }
  return (-2.0 * rfi(i, j - 1, field) - 3.0 * rfi(i, j, field) + 6.0 * rfi(i, j + 1, field) - rfi(i, j + 2, field)) / 6.0;
}

fn kawamura_kuwabara_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  return rf(c, field) - DT * (
    ax * kawamura_kuwabara_dx(field, i, j, ax) +
    ay * kawamura_kuwabara_dy(field, i, j, ay)
  );
}

fn eno_face_x(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(i + 1, i, positive);
  let fmm = rfi(base - 2 * s, j, field);
  let fm = rfi(base - s, j, field);
  let f0 = rfi(base, j, field);
  let fp = rfi(base + s, j, field);
  let fpp = rfi(base + 2 * s, j, field);
  let smooth_left = abs(fmm - 2.0 * fm + f0);
  let smooth_center = abs(fm - 2.0 * f0 + fp);
  let smooth_right = abs(f0 - 2.0 * fp + fpp);
  if (smooth_left <= smooth_center && smooth_left <= smooth_right) {
    return (2.0 * fmm - 7.0 * fm + 11.0 * f0) / 6.0;
  }
  if (smooth_center <= smooth_right) {
    return (-fm + 5.0 * f0 + 2.0 * fp) / 6.0;
  }
  return (2.0 * f0 + 5.0 * fp - fpp) / 6.0;
}

fn eno_face_y(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(j + 1, j, positive);
  let fmm = rfi(i, base - 2 * s, field);
  let fm = rfi(i, base - s, field);
  let f0 = rfi(i, base, field);
  let fp = rfi(i, base + s, field);
  let fpp = rfi(i, base + 2 * s, field);
  let smooth_left = abs(fmm - 2.0 * fm + f0);
  let smooth_center = abs(fm - 2.0 * f0 + fp);
  let smooth_right = abs(f0 - 2.0 * fp + fpp);
  if (smooth_left <= smooth_center && smooth_left <= smooth_right) {
    return (2.0 * fmm - 7.0 * fm + 11.0 * f0) / 6.0;
  }
  if (smooth_center <= smooth_right) {
    return (-fm + 5.0 * f0 + 2.0 * fp) / 6.0;
  }
  return (2.0 * f0 + 5.0 * fp - fpp) / 6.0;
}

fn eno_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  let dx = eno_face_x(field, i, j, ax) - eno_face_x(field, i - 1, j, ax);
  let dy = eno_face_y(field, i, j, ay) - eno_face_y(field, i, j - 1, ay);
  return rf(c, field) - DT * (ax * dx + ay * dy);
}

fn weno_face_x(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(i + 1, i, positive);
  let fm2 = rfi(base - 2 * s, j, field);
  let fm1 = rfi(base - s, j, field);
  let f0 = rfi(base, j, field);
  let fp1 = rfi(base + s, j, field);
  let fp2 = rfi(base + 2 * s, j, field);
  let q0 = (2.0 * fm2 - 7.0 * fm1 + 11.0 * f0) / 6.0;
  let q1 = (-fm1 + 5.0 * f0 + 2.0 * fp1) / 6.0;
  let q2 = (2.0 * f0 + 5.0 * fp1 - fp2) / 6.0;
  let b0a = fm2 - 2.0 * fm1 + f0;
  let b0b = fm2 - 4.0 * fm1 + 3.0 * f0;
  let b1a = fm1 - 2.0 * f0 + fp1;
  let b1b = fm1 - fp1;
  let b2a = f0 - 2.0 * fp1 + fp2;
  let b2b = 3.0 * f0 - 4.0 * fp1 + fp2;
  let b0 = (13.0 / 12.0) * b0a * b0a + 0.25 * b0b * b0b;
  let b1 = (13.0 / 12.0) * b1a * b1a + 0.25 * b1b * b1b;
  let b2 = (13.0 / 12.0) * b2a * b2a + 0.25 * b2b * b2b;
  let eps = 0.000001;
  let a0 = 0.1 / ((eps + b0) * (eps + b0));
  let a1 = 0.6 / ((eps + b1) * (eps + b1));
  let a2 = 0.3 / ((eps + b2) * (eps + b2));
  return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2);
}

fn weno_face_y(field: u32, i: i32, j: i32, velocity: f32) -> f32 {
  let positive = velocity >= 0.0;
  let s: i32 = select(-1, 1, positive);
  let base = select(j + 1, j, positive);
  let fm2 = rfi(i, base - 2 * s, field);
  let fm1 = rfi(i, base - s, field);
  let f0 = rfi(i, base, field);
  let fp1 = rfi(i, base + s, field);
  let fp2 = rfi(i, base + 2 * s, field);
  let q0 = (2.0 * fm2 - 7.0 * fm1 + 11.0 * f0) / 6.0;
  let q1 = (-fm1 + 5.0 * f0 + 2.0 * fp1) / 6.0;
  let q2 = (2.0 * f0 + 5.0 * fp1 - fp2) / 6.0;
  let b0a = fm2 - 2.0 * fm1 + f0;
  let b0b = fm2 - 4.0 * fm1 + 3.0 * f0;
  let b1a = fm1 - 2.0 * f0 + fp1;
  let b1b = fm1 - fp1;
  let b2a = f0 - 2.0 * fp1 + fp2;
  let b2b = 3.0 * f0 - 4.0 * fp1 + fp2;
  let b0 = (13.0 / 12.0) * b0a * b0a + 0.25 * b0b * b0b;
  let b1 = (13.0 / 12.0) * b1a * b1a + 0.25 * b1b * b1b;
  let b2 = (13.0 / 12.0) * b2a * b2a + 0.25 * b2b * b2b;
  let eps = 0.000001;
  let a0 = 0.1 / ((eps + b0) * (eps + b0));
  let a1 = 0.6 / ((eps + b1) * (eps + b1));
  let a2 = 0.3 / ((eps + b2) * (eps + b2));
  return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2);
}

fn weno_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let ax = rf(c, ax_field);
  let ay = rf(c, ay_field);
  let dx = weno_face_x(field, i, j, ax) - weno_face_x(field, i - 1, j, ax);
  let dy = weno_face_y(field, i, j, ay) - weno_face_y(field, i, j - 1, ay);
  return rf(c, field) - DT * (ax * dx + ay * dy);
}

fn advect_non_cip_value(field: u32, ax_field: u32, ay_field: u32, i: i32, j: i32) -> f32 {
  let c = idx_i(i, j);
  let mode = edit.advectionMode;
  if (mode == ADVECT_SEMI_LINEAR) {
    return sample_linear_field(field, f32(i) - rf(c, ax_field) * DT, f32(j) - rf(c, ay_field) * DT);
  }
  if (mode == ADVECT_UPWIND) {
    return upwind_euler_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_LAX_WENDROFF) {
    return lax_wendroff_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_MACCORMACK) {
    return maccormack_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_BFECC) {
    return bfecc_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_WENO) {
    return weno_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_CENTRAL) {
    return central_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_QUICK) {
    return quick_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_QUICKEST) {
    return quickest_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_KAWAMURA_KUWABARA) {
    return kawamura_kuwabara_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_ENO) {
    return eno_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_QUICK_RK) {
    return quick_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_QUICKEST_RK) {
    return quickest_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_ENO_RK) {
    return eno_value(field, ax_field, ay_field, i, j);
  }
  if (mode == ADVECT_WENO_RK) {
    return weno_value(field, ax_field, ay_field, i, j);
  }
  return rf(c, field);
}

fn cip_x_value(field: u32, gx_field: u32, row_y: i32, x: i32, xx: f32, isn: i32) -> f32 {
  let c0 = idx_i(x, row_y);
  let c1 = idx_i(x - isn, row_y);
  let u0 = rf(c0, field);
  let u1 = rf(c1, field);
  let gx0 = rf(c0, gx_field);
  let gx1 = rf(c1, gx_field);
  let s = f32(isn);
  let b = gx1 + gx0 - 2.0 * s * (u0 - u1);
  let f = 3.0 * (u1 - u0) + (gx1 + 2.0 * gx0) * s;
  return ((b * xx + f) * xx + gx0) * xx + u0;
}

fn cip_x_grad(field: u32, gx_field: u32, row_y: i32, x: i32, xx: f32, isn: i32) -> f32 {
  let c0 = idx_i(x, row_y);
  let c1 = idx_i(x - isn, row_y);
  let u0 = rf(c0, field);
  let u1 = rf(c1, field);
  let gx0 = rf(c0, gx_field);
  let gx1 = rf(c1, gx_field);
  let s = f32(isn);
  let b = gx1 + gx0 - 2.0 * s * (u0 - u1);
  let f = 3.0 * (u1 - u0) + (gx1 + 2.0 * gx0) * s;
  return (3.0 * b * xx + 2.0 * f) * xx + gx0;
}

fn cip_y_value(field: u32, gy_field: u32, x: i32, y: i32, yy: f32, jsn: i32) -> f32 {
  let c0 = idx_i(x, y);
  let c1 = idx_i(x, y - jsn);
  let v0 = rf(c0, field);
  let v1 = rf(c1, field);
  let gy0 = rf(c0, gy_field);
  let gy1 = rf(c1, gy_field);
  let s = f32(jsn);
  let b = gy1 + gy0 - 2.0 * s * (v0 - v1);
  let f = 3.0 * (v1 - v0) + (gy1 + 2.0 * gy0) * s;
  return ((b * yy + f) * yy + gy0) * yy + v0;
}

fn cip_y_grad(field: u32, gy_field: u32, x: i32, y: i32, yy: f32, jsn: i32) -> f32 {
  let c0 = idx_i(x, y);
  let c1 = idx_i(x, y - jsn);
  let v0 = rf(c0, field);
  let v1 = rf(c1, field);
  let gy0 = rf(c0, gy_field);
  let gy1 = rf(c1, gy_field);
  let s = f32(jsn);
  let b = gy1 + gy0 - 2.0 * s * (v0 - v1);
  let f = 3.0 * (v1 - v0) + (gy1 + 2.0 * gy0) * s;
  return (3.0 * b * yy + 2.0 * f) * yy + gy0;
}

@compute @workgroup_size(192, 1, 1)
fn copy_kabep(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let c = id.x + id.y * WX;
  ww(c, W_KABEP, rw(c, W_KABEPORI));
}

@compute @workgroup_size(192, 1, 1)
fn kabemapping_x(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  let left = idx_i(i - 1, j);
  let kp = rw(c, W_KABEP);
  let left_kp = rw(left, W_KABEP);
  if (kp <= 64u) {
    if (rw(c, W_KABEX) > 1u) {
      ww(c, W_KABEX, kp);
    }
  } else {
    if (left_kp <= 64u) {
      if (rw(c, W_KABEX) > 1u) {
        ww(c, W_KABEX, left_kp);
      }
    } else {
      ww(c, W_KABEX, 255u);
    }
  }
}

@compute @workgroup_size(192, 1, 1)
fn kabemapping_y(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  let up = idx_i(i, j - 1);
  let kp = rw(c, W_KABEP);
  let up_kp = rw(up, W_KABEP);
  if (kp <= 64u) {
    if (rw(c, W_KABEY) > 1u) {
      ww(c, W_KABEY, kp);
    }
  } else {
    if (up_kp <= 64u) {
      if (rw(c, W_KABEY) > 1u) {
        ww(c, W_KABEY, up_kp);
      }
    } else {
      ww(c, W_KABEY, 255u);
    }
  }
}

@compute @workgroup_size(192, 1, 1)
fn copy_uv_current(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let c = id.x + id.y * WX;
  wf(c, F_YU, rf(c, F_YUN));
  wf(c, F_YV, rf(c, F_YVN));
}

@compute @workgroup_size(192, 1, 1)
fn snapshot_grad(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let c = id.x + id.y * WX;
  wf(c, F_GXD0, rf(c, F_GXU));
  wf(c, F_GYD0, rf(c, F_GYU));
  wf(c, F_GXD1, rf(c, F_GXV));
  wf(c, F_GYD1, rf(c, F_GYV));
}

@compute @workgroup_size(192, 1, 1)
fn veloc(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  let tv = rf(c, F_YVN) + rfi(i, j + 1, F_YVN);
  let tu = rf(c, F_YUN) + rfi(i + 1, j, F_YUN);
  wf(c, F_YVU, 0.25 * (tv + rfi(i - 1, j, F_YVN) + rfi(i - 1, j + 1, F_YVN)));
  wf(c, F_YUV, 0.25 * (tu + rfi(i, j - 1, F_YUN) + rfi(i + 1, j - 1, F_YUN)));
}

@compute @workgroup_size(192, 1, 1)
fn dcip0(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  let kb = rw(c, W_KABEX);

  let ui0 = rfi(i - 1, j, F_YU);
  let u_jwx = rf(c, F_YU);
  let ui1 = rfi(i + 1, j, F_YU);
  let vi0 = rfi(i - 1, j, F_YVU);
  let vi1 = rfi(i + 1, j, F_YVU);
  let yy = -rf(c, F_YVU) * DT;
  let xx = -u_jwx * DT;

  var isn: i32;
  var jsn: i32;
  var u_im1: f32;
  if (xx == 0.0) {
    isn = 0;
    u_im1 = u_jwx;
  } else if (xx > 0.0) {
    isn = -1;
    u_im1 = ui1;
  } else {
    isn = 1;
    u_im1 = ui0;
  }
  if (yy == 0.0) {
    jsn = 0;
  } else if (yy > 0.0) {
    jsn = -1;
  } else {
    jsn = 1;
  }

  let im1 = idx_i(i - isn, j);
  let jj = idx_i(i, j - jsn);
  let jm1 = idx_i(i - isn, j - jsn);
  let gxd_jwx = rf(c, F_GXD0);
  let gyd_jwx = rf(c, F_GYD0);
  let u_j = rf(jj, F_YU);
  let gxd_im1 = rf(im1, F_GXD0);
  let gyd_j = rf(jj, F_GYD0);

  var a1 = u_jwx - u_j - u_im1 + rf(jm1, F_YU);
  var b1 = rf(im1, F_GYD0) - gyd_jwx;
  let d1 = (-a1 - b1 * f32(jsn)) * f32(isn);
  let c1 = (-a1 - (rf(jj, F_GXD0) - gxd_jwx) * f32(isn)) * f32(jsn);
  let g1 = (c1 - b1) * f32(isn);
  a1 = gxd_im1 + gxd_jwx - 2.0 * f32(isn) * (u_jwx - u_im1);
  b1 = gyd_j + gyd_jwx - 2.0 * f32(jsn) * (u_jwx - u_j);
  let e1 = 3.0 * (u_im1 - u_jwx) + (gxd_im1 + 2.0 * gxd_jwx) * f32(isn);
  let f1 = 3.0 * (u_j - u_jwx) + (gyd_j + 2.0 * gyd_jwx) * f32(jsn);
  a1 *= xx;
  b1 *= yy;

  var raw_gx_adv = (3.0 * a1 + 2.0 * (c1 * yy + e1)) * xx + (d1 * yy + g1) * yy + gxd_jwx;
  var raw_gy_adv = (3.0 * b1 + 2.0 * (d1 * xx + f1)) * yy + (c1 * xx + g1) * xx + gyd_jwx;
  var raw_value = clamp_limit(((a1 + c1 * yy + e1) * xx + g1 * yy + gxd_jwx) * xx + ((b1 + d1 * xx + f1) * yy + gyd_jwx) * yy + u_jwx);

  if (edit.advectionMode == ADVECT_RCIP) {
    let rcip = rcip_split_x_then_y(F_YU, F_GXD0, i, j, xx, yy, isn, jsn);
    raw_value = clamp_limit(rcip.x);
    raw_gx_adv = rcip.y;
    raw_gy_adv = rcip.z;
  }

  if (kb > 128u) {
    wf(c, F_YUN, raw_value);
    let raw_gx = clamp_limit(raw_gx_adv - 0.5 * DT * (raw_gx_adv * (ui1 - ui0) + raw_gy_adv * (vi1 - vi0)));

    var uj0: f32;
    var uj1: f32;
    if (jsn == 0) {
      uj0 = rfi(i, j - 1, F_YU);
      uj1 = rfi(i, j + 1, F_YU);
    } else if (jsn == 1) {
      uj0 = u_j;
      uj1 = rfi(i, j + 1, F_YU);
    } else {
      uj0 = rfi(i, j - 1, F_YU);
      uj1 = u_j;
    }
    let raw_gy = clamp_limit(raw_gy_adv - 0.5 * DT * (raw_gx_adv * (uj1 - uj0) + raw_gy_adv * (rfi(i, j + 1, F_YVU) - rfi(i, j - 1, F_YVU))));

    var out_gx = raw_gx;
    var out_gy = raw_gy;
    if (edit.advectionMode != ADVECT_RCIP && abs(yy) < CIP_TRANSVERSE_EPS && abs(xx) >= CIP_TRANSVERSE_EPS && isn != 0) {
      let gx_adv = cip_x_grad(F_YU, F_GXD0, j, i, xx, isn);
      let u_adv_yp = cip_x_value(F_YU, F_GXD0, j + 1, i, xx, isn);
      let u_adv_ym = cip_x_value(F_YU, F_GXD0, j - 1, i, xx, isn);
      let gy_adv = 0.5 * (u_adv_yp - u_adv_ym);
      let d_v_dx = 0.5 * (rfi(i + 1, j, F_YVU) - rfi(i - 1, j, F_YVU));
      let d_v_dy = 0.5 * (rfi(i, j + 1, F_YVU) - rfi(i, j - 1, F_YVU));
      let repair_gx = clamp_limit(gx_adv - DT * (gx_adv * gx_adv + gy_adv * d_v_dx));
      let repair_gy = clamp_limit(gy_adv - DT * (gx_adv * gy_adv + gy_adv * d_v_dy));
      out_gx = raw_gx * (1.0 - REPAIR_BLEND) + repair_gx * REPAIR_BLEND;
      out_gy = raw_gy * (1.0 - REPAIR_BLEND) + repair_gy * REPAIR_BLEND;
    }
    wf(c, F_GXU, out_gx);
    wf(c, F_GYU, out_gy);
  }
}

@compute @workgroup_size(192, 1, 1)
fn dcip1(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  let kb = rw(c, W_KABEY);

  let vi0 = rfi(i - 1, j, F_YV);
  let v_jwx = rf(c, F_YV);
  let vi1 = rfi(i + 1, j, F_YV);
  let ui0 = rfi(i - 1, j, F_YUV);
  let ui1 = rfi(i + 1, j, F_YUV);
  let xx = -rf(c, F_YUV) * DT;
  let yy = -v_jwx * DT;

  var isn: i32;
  var jsn: i32;
  var v_im1: f32;
  if (xx == 0.0) {
    isn = 0;
    v_im1 = v_jwx;
  } else if (xx > 0.0) {
    isn = -1;
    v_im1 = vi1;
  } else {
    isn = 1;
    v_im1 = vi0;
  }
  if (yy == 0.0) {
    jsn = 0;
  } else if (yy > 0.0) {
    jsn = -1;
  } else {
    jsn = 1;
  }

  let im1 = idx_i(i - isn, j);
  let jj = idx_i(i, j - jsn);
  let jm1 = idx_i(i - isn, j - jsn);
  let gxd_jwx = rf(c, F_GXD1);
  let gyd_jwx = rf(c, F_GYD1);
  let v_j = rf(jj, F_YV);
  let gxd_im1 = rf(im1, F_GXD1);
  let gyd_j = rf(jj, F_GYD1);

  var a1 = v_jwx - v_j - v_im1 + rf(jm1, F_YV);
  var b1 = rf(im1, F_GYD1) - gyd_jwx;
  let d1 = (-a1 - b1 * f32(jsn)) * f32(isn);
  let c1 = (-a1 - (rf(jj, F_GXD1) - gxd_jwx) * f32(isn)) * f32(jsn);
  let g1 = (c1 - b1) * f32(isn);
  a1 = gxd_im1 + gxd_jwx - 2.0 * f32(isn) * (v_jwx - v_im1);
  b1 = gyd_j + gyd_jwx - 2.0 * f32(jsn) * (v_jwx - v_j);
  let e1 = 3.0 * (v_im1 - v_jwx) + (gxd_im1 + 2.0 * gxd_jwx) * f32(isn);
  let f1 = 3.0 * (v_j - v_jwx) + (gyd_j + 2.0 * gyd_jwx) * f32(jsn);
  a1 *= xx;
  b1 *= yy;

  var raw_gx_adv = (3.0 * a1 + 2.0 * (c1 * yy + e1)) * xx + (d1 * yy + g1) * yy + gxd_jwx;
  var raw_gy_adv = (3.0 * b1 + 2.0 * (d1 * xx + f1)) * yy + (c1 * xx + g1) * xx + gyd_jwx;
  var raw_value = clamp_limit(((a1 + c1 * yy + e1) * xx + g1 * yy + gxd_jwx) * xx + ((b1 + d1 * xx + f1) * yy + gyd_jwx) * yy + v_jwx);

  if (edit.advectionMode == ADVECT_RCIP) {
    let rcip = rcip_split_x_then_y(F_YV, F_GXD1, i, j, xx, yy, isn, jsn);
    raw_value = clamp_limit(rcip.x);
    raw_gx_adv = rcip.y;
    raw_gy_adv = rcip.z;
  }

  if (kb > 128u) {
    wf(c, F_YVN, raw_value);
    let raw_gx = clamp_limit(raw_gx_adv - 0.5 * DT * (raw_gx_adv * (ui1 - ui0) + raw_gy_adv * (vi1 - vi0)));

    var vj0: f32;
    var vj1: f32;
    if (jsn == 0) {
      vj0 = rfi(i, j - 1, F_YV);
      vj1 = rfi(i, j + 1, F_YV);
    } else if (jsn == 1) {
      vj0 = v_j;
      vj1 = rfi(i, j + 1, F_YV);
    } else {
      vj0 = rfi(i, j - 1, F_YV);
      vj1 = v_j;
    }
    let raw_gy = clamp_limit(raw_gy_adv - 0.5 * DT * (raw_gx_adv * (rfi(i, j + 1, F_YUV) - rfi(i, j - 1, F_YUV)) + raw_gy_adv * (vj1 - vj0)));

    var out_gx = raw_gx;
    var out_gy = raw_gy;
    if (edit.advectionMode != ADVECT_RCIP && abs(xx) < CIP_TRANSVERSE_EPS && abs(yy) >= CIP_TRANSVERSE_EPS && jsn != 0) {
      let gy_adv = cip_y_grad(F_YV, F_GYD1, i, j, yy, jsn);
      let v_adv_xp = cip_y_value(F_YV, F_GYD1, i + 1, j, yy, jsn);
      let v_adv_xm = cip_y_value(F_YV, F_GYD1, i - 1, j, yy, jsn);
      let gx_adv = 0.5 * (v_adv_xp - v_adv_xm);
      let d_u_dx = 0.5 * (rfi(i + 1, j, F_YUV) - rfi(i - 1, j, F_YUV));
      let d_u_dy = 0.5 * (rfi(i, j + 1, F_YUV) - rfi(i, j - 1, F_YUV));
      let repair_gx = clamp_limit(gx_adv - DT * (d_u_dx * gx_adv + gx_adv * gy_adv));
      let repair_gy = clamp_limit(gy_adv - DT * (d_u_dy * gx_adv + gy_adv * gy_adv));
      out_gx = raw_gx * (1.0 - REPAIR_BLEND) + repair_gx * REPAIR_BLEND;
      out_gy = raw_gy * (1.0 - REPAIR_BLEND) + repair_gy * REPAIR_BLEND;
    }
    wf(c, F_GXV, out_gx);
    wf(c, F_GYV, out_gy);
  }
}

@compute @workgroup_size(192, 1, 1)
fn advect_non_cip(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  if (rw(c, W_KABEX) > 128u) {
    wf(c, F_YUN, clamp_limit(advect_non_cip_value(F_YU, F_YU, F_YVU, i, j)));
  }
  if (rw(c, W_KABEY) > 128u) {
    wf(c, F_YVN, clamp_limit(advect_non_cip_value(F_YV, F_YUV, F_YV, i, j)));
  }
}

@compute @workgroup_size(192, 1, 1)
fn rk_store_base(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let c = id.x + id.y * WX;
  wf(c, F_RKU0, rf(c, F_YUN));
  wf(c, F_RKV0, rf(c, F_YVN));
}

@compute @workgroup_size(192, 1, 1)
fn rk_stage2_blend(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let c = id.x + id.y * WX;
  if (rw(c, W_KABEX) > 128u) {
    wf(c, F_YUN, clamp_limit(0.75 * rf(c, F_RKU0) + 0.25 * rf(c, F_YUN)));
  }
  if (rw(c, W_KABEY) > 128u) {
    wf(c, F_YVN, clamp_limit(0.75 * rf(c, F_RKV0) + 0.25 * rf(c, F_YVN)));
  }
}

@compute @workgroup_size(192, 1, 1)
fn rk_stage3_blend(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let c = id.x + id.y * WX;
  if (rw(c, W_KABEX) > 128u) {
    wf(c, F_YUN, clamp_limit((1.0 / 3.0) * rf(c, F_RKU0) + (2.0 / 3.0) * rf(c, F_YUN)));
  }
  if (rw(c, W_KABEY) > 128u) {
    wf(c, F_YVN, clamp_limit((1.0 / 3.0) * rf(c, F_RKV0) + (2.0 / 3.0) * rf(c, F_YVN)));
  }
}

@compute @workgroup_size(192, 1, 1)
fn div_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  let divexp = rf(c, F_DIVEX);
  wf(c, F_DIV, rfi(i + 1, j, F_YUN) - rf(c, F_YUN) + rfi(i, j + 1, F_YVN) - rf(c, F_YVN) - 0.005 * divexp);
  if (divexp != 0.0) {
    var next = divexp;
    if (next > 0.0) {
      next -= 1.0;
      if (next < 0.0) { next = 0.0; }
    } else {
      next += 1.0;
      if (next > 0.0) { next = 0.0; }
    }
    wf(c, F_DIVEX, next);
  }
}

fn pressure_common(linear_id: u32, phase: u32) {
  var linear = linear_id * 2u + 1u;
  let j = linear / WX;
  if (j >= WY) { return; }
  var i = linear - j * WX;
  if ((j % 2u) == phase) {
    if (i == 0u) { return; }
    i -= 1u;
  }
  let c = i + j * WX;
  let ii = i32(i);
  let jj = i32(j);
  let i0 = idx_i(ii - 1, jj);
  let i1 = idx_i(ii + 1, jj);
  let j0 = idx_i(ii, jj - 1);
  let j1 = idx_i(ii, jj + 1);
  var ff = rf(c, F_DIV);
  let p = rf(c, F_YPN);
  if (rw(i0, W_KABEP) > 64u) { ff -= rf(i0, F_YPN); } else { ff -= p; }
  if (rw(i1, W_KABEP) > 64u) { ff -= rf(i1, F_YPN); } else { ff -= p; }
  if (rw(j0, W_KABEP) > 64u) { ff -= rf(j0, F_YPN); } else { ff -= p; }
  if (rw(j1, W_KABEP) > 64u) { ff -= rf(j1, F_YPN); } else { ff -= p; }
  if (rw(c, W_KABEP) > 128u) {
    wf(c, F_YPN, p - (0.25 * ff + p) * ALPHA);
  }
}

@compute @workgroup_size(128, 1, 1)
fn pressure0(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= CELL_COUNT / 2u) { return; }
  pressure_common(id.x, 1u);
}

@compute @workgroup_size(128, 1, 1)
fn pressure1(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= CELL_COUNT / 2u) { return; }
  pressure_common(id.x, 0u);
}

@compute @workgroup_size(192, 1, 1)
fn rhs(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  if (rw(c, W_KABEX) > 128u) {
    wf(c, F_YUN, rf(c, F_YUN) - (rf(c, F_YPN) - rfi(i - 1, j, F_YPN)));
  }
  if (rw(c, W_KABEY) > 128u) {
    wf(c, F_YVN, rf(c, F_YVN) - (rf(c, F_YPN) - rfi(i, j - 1, F_YPN)));
  }
}

@compute @workgroup_size(192, 1, 1)
fn newgrad_v(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  if (rw(c, W_KABEY) > 128u) {
    let gx = rf(c, F_GXV) + (rfi(i + 1, j, F_YVN) - rfi(i - 1, j, F_YVN) - rfi(i + 1, j, F_YV) + rfi(i - 1, j, F_YV)) * 0.5;
    let gy = rf(c, F_GYV) + (rfi(i, j + 1, F_YVN) - rfi(i, j - 1, F_YVN) - rfi(i, j + 1, F_YV) + rfi(i, j - 1, F_YV)) * 0.5;
    wf(c, F_GXV, gx);
    wf(c, F_GYV, gy);
  }
}

@compute @workgroup_size(192, 1, 1)
fn newgrad_u(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= WX || id.y >= WY) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let c = idx_i(i, j);
  if (rw(c, W_KABEX) > 128u) {
    let gx = rf(c, F_GXU) + (rfi(i + 1, j, F_YUN) - rfi(i - 1, j, F_YUN) - rfi(i + 1, j, F_YU) + rfi(i - 1, j, F_YU)) * 0.5;
    let gy = rf(c, F_GYU) + (rfi(i, j + 1, F_YUN) - rfi(i, j - 1, F_YUN) - rfi(i, j + 1, F_YU) + rfi(i, j - 1, F_YU)) * 0.5;
    wf(c, F_GXU, gx);
    wf(c, F_GYU, gy);
  }
}

@compute @workgroup_size(1, 1, 1)
fn edit_wall() {
  let i = i32(edit.x);
  let j = i32(edit.y);
  let c = idx_i(i, j);
  if (edit.mode == 1u) {
    ww(c, W_KABEPORI, 1u);
    ww(c, W_KABEP, 1u);
    ww(c, W_KABEX, 0u);
    ww(idx_i(i + 1, j), W_KABEX, 0u);
    ww(c, W_KABEY, 0u);
    ww(idx_i(i, j + 1), W_KABEY, 0u);
    wf(c, F_YUN, 0.0);
    wf(idx_i(i + 1, j), F_YUN, 0.0);
    wf(c, F_YVN, 0.0);
    wf(idx_i(i, j + 1), F_YVN, 0.0);
  } else {
    ww(c, W_KABEPORI, 255u);
    ww(c, W_KABEP, 255u);
  }
}

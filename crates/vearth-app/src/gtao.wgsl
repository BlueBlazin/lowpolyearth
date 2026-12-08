// Half-resolution (960x540 at 1080p) horizon-based GTAO + short-range
// screen-space contact shadows, bilateral 3x3 depth-aware blur, and full-res
// multiplicative HDR apply pass.
//
// Invariants:
// - Reads reversed-Z `scene_depth_tex` (0.0 = sky, larger = closer).
// - Uses `rgba16float` storage textures (standard WebGPU core format):
//     .r = ao [0..1]
//     .g = contact_vis [0..1]
//     .b = clamped linear camera distance in metres [0..60000] for bilateral blur
//     .a = 1.0
// - Min-difference depth derivatives prevent dark halos on building corners and
//   cliff silhouettes.

struct Globals {
    view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,
    moon_dir: vec4<f32>,
    ambient: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    planet_center: vec4<f32>,
    viewport: vec4<f32>,
    sky: vec4<f32>,
    horizon_glow_0: vec4<f32>,
    horizon_glow_1: vec4<f32>,
    weather0: vec4<f32>,
    weather1: vec4<f32>,
    wind: vec4<f32>,
    surface: vec4<f32>,
    weather2: vec4<f32>,
    weather3: vec4<f32>,
    weather4: vec4<f32>,
    weather5: vec4<f32>,
    weather6: vec4<f32>,
    wind_low: vec4<f32>,
    wind_mid: vec4<f32>,
    wind_upper: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_to_prev: vec4<f32>,
    temporal: vec4<f32>,
    material_origin: vec4<f32>,
    aerial_sunward: vec4<f32>,
    aerial_side: vec4<f32>,
    aerial_away: vec4<f32>,
    cloud_drift: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var scene_depth_tex: texture_depth_2d;
@group(1) @binding(1) var gtao_dst_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var gtao_src_tex: texture_2d<f32>;
@group(1) @binding(3) var gtao_samp: sampler;

const PI: f32 = 3.14159265359;
const HALF_PI: f32 = 1.57079632679;

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn reconstruct_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = g.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

fn load_depth_px(px: vec2<i32>, max_px: vec2<i32>) -> f32 {
    return textureLoad(scene_depth_tex, clamp(px, vec2<i32>(0), max_px), 0);
}

fn load_depth_uv(uv: vec2<f32>, full_dims_f: vec2<f32>, max_px: vec2<i32>) -> f32 {
    let px = clamp(vec2<i32>(uv * full_dims_f), vec2<i32>(0), max_px);
    return textureLoad(scene_depth_tex, px, 0);
}

fn reconstruct_normal_min_diff(
    center_px: vec2<i32>,
    center_pos: vec3<f32>,
    center_dist: f32,
    view_dir: vec3<f32>,
    full_dims_f: vec2<f32>,
    max_px: vec2<i32>,
) -> vec3<f32> {
    let px_l = clamp(center_px + vec2<i32>(-1, 0), vec2<i32>(0), max_px);
    let px_r = clamp(center_px + vec2<i32>(1, 0), vec2<i32>(0), max_px);
    let px_u = clamp(center_px + vec2<i32>(0, -1), vec2<i32>(0), max_px);
    let px_d = clamp(center_px + vec2<i32>(0, 1), vec2<i32>(0), max_px);

    let d_l = textureLoad(scene_depth_tex, px_l, 0);
    let d_r = textureLoad(scene_depth_tex, px_r, 0);
    let d_u = textureLoad(scene_depth_tex, px_u, 0);
    let d_d = textureLoad(scene_depth_tex, px_d, 0);

    var best_dx = vec3<f32>(0.0);
    var err_l = 1e20;
    var err_r = 1e20;
    var p_l = center_pos;
    var p_r = center_pos;
    if (d_l > 0.0) {
        p_l = reconstruct_pos((vec2<f32>(px_l) + vec2<f32>(0.5)) / full_dims_f, d_l);
        err_l = abs(length(p_l) - center_dist);
    }
    if (d_r > 0.0) {
        p_r = reconstruct_pos((vec2<f32>(px_r) + vec2<f32>(0.5)) / full_dims_f, d_r);
        err_r = abs(length(p_r) - center_dist);
    }
    if (err_r < err_l && d_r > 0.0) {
        best_dx = p_r - center_pos;
    } else if (d_l > 0.0) {
        best_dx = center_pos - p_l;
    }

    var best_dy = vec3<f32>(0.0);
    var err_u = 1e20;
    var err_d = 1e20;
    var p_u = center_pos;
    var p_d = center_pos;
    if (d_u > 0.0) {
        p_u = reconstruct_pos((vec2<f32>(px_u) + vec2<f32>(0.5)) / full_dims_f, d_u);
        err_u = abs(length(p_u) - center_dist);
    }
    if (d_d > 0.0) {
        p_d = reconstruct_pos((vec2<f32>(px_d) + vec2<f32>(0.5)) / full_dims_f, d_d);
        err_d = abs(length(p_d) - center_dist);
    }
    if (err_d < err_u && d_d > 0.0) {
        best_dy = p_d - center_pos;
    } else if (d_u > 0.0) {
        best_dy = center_pos - p_u;
    }

    let c = cross(best_dx, best_dy);
    let c_len = length(c);
    if (c_len <= 1e-6) {
        return view_dir;
    }
    var n = c / c_len;
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }
    return n;
}

@compute @workgroup_size(8, 8, 1)
fn cs_gtao(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_dims = textureDimensions(gtao_dst_tex);
    if (id.x >= dst_dims.x || id.y >= dst_dims.y) {
        return;
    }

    let full_dims = textureDimensions(scene_depth_tex);
    let full_dims_f = vec2<f32>(full_dims);
    let max_px = vec2<i32>(full_dims) - vec2<i32>(1);
    let dst_dims_f = vec2<f32>(dst_dims);

    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / dst_dims_f;
    let center_px = clamp(vec2<i32>(uv * full_dims_f), vec2<i32>(0), max_px);
    let center_d = textureLoad(scene_depth_tex, center_px, 0);

    // Sky or ultra-distant horizon pixel (> 50 km): unoccluded before normal reconstruction.
    if (center_d <= 1e-6) {
        textureStore(gtao_dst_tex, vec2<i32>(id.xy), vec4<f32>(1.0, 1.0, 60000.0, 1.0));
        return;
    }

    let center_uv = (vec2<f32>(center_px) + vec2<f32>(0.5)) / full_dims_f;
    let pos = reconstruct_pos(center_uv, center_d);
    let dist = length(pos);
    let stored_dist = min(dist, 60000.0);

    // Smoothly fade GTAO across 180..750 m; skip distant vistas & orbit.
    if (dist >= 755.0 || dist <= 0.05) {
        textureStore(gtao_dst_tex, vec2<i32>(id.xy), vec4<f32>(1.0, 1.0, stored_dist, 1.0));
        return;
    }

    let view_dir = -pos / dist;
    let normal = reconstruct_normal_min_diff(center_px, pos, dist, view_dir, full_dims_f, max_px);

    // Local screen-space tangent basis orthogonal to view_dir for exact slice projection.
    let dir_c = -view_dir;
    let dir_r = normalize(reconstruct_pos(center_uv + vec2<f32>(0.01, 0.0), 0.5));
    let dir_d = normalize(reconstruct_pos(center_uv + vec2<f32>(0.0, 0.01), 0.5));
    let tangent_r = normalize(dir_r - dir_c * dot(dir_r, dir_c));
    let tangent_d = normalize(dir_d - dir_c * dot(dir_d, dir_c));

    // World-space GTAO radius: slightly richer at close urban distances (< 450 m)
    // to anchor building bases and street canyons while staying tight on open terrain.
    let close_urban = 1.0 - smoothstep(180.0, 450.0, dist);
    let world_radius = mix(3.6, 4.8, close_urban);
    let tan_half_fov = max(g.viewport.z, 0.12);
    let aspect = full_dims_f.x / max(full_dims_f.y, 1.0);
    let radius_uv_y = clamp(
        world_radius / max(2.0 * dist * tan_half_fov, 0.25),
        2.2 / max(full_dims_f.y, 1.0),
        mix(0.075, 0.092, close_urban),
    );
    let radius_uv = vec2<f32>(radius_uv_y / aspect, radius_uv_y);

    let temporal_shift = fract(g.temporal.y * (1.0 / 64.0)) * 64.0;
    let temporal_offset = vec2<f32>(5.588238 * temporal_shift);
    let rot_noise = ign(vec2<f32>(id.xy) + temporal_offset);
    let step_noise = ign(vec2<f32>(id.xy) + vec2<f32>(19.0, 37.0) + temporal_offset);
    let inv_r2 = 1.0 / (world_radius * world_radius);
    let frame_parity = u32(g.temporal.y) & 1u;

    // 2 temporally rotated slices x 3 depth taps (6 total; bilateral blur + TAA
    // integrate across frames for smooth horizon occlusion at 2.67x fewer taps).
    var ao_sum = 0.0;
    for (var s = 0u; s < 2u; s += 1u) {
        let phi = (rot_noise + f32(s) * 0.5) * PI;
        let dir_2d = vec2<f32>(cos(phi), sin(phi));
        let ortho_v = normalize(tangent_r * dir_2d.x + tangent_d * dir_2d.y);
        let axis_v = normalize(cross(ortho_v, view_dir));
        let proj_n = normal - axis_v * dot(normal, axis_v);
        let proj_n_len = length(proj_n);
        let cos_n = clamp(dot(proj_n, view_dir) / max(proj_n_len, 1e-5), 0.0, 1.0);
        let sign_n = select(-1.0, 1.0, dot(proj_n, ortho_v) >= 0.0);
        let n_angle = sign_n * acos(cos_n);

        var max_cos_pos = -1.0;
        var max_cos_neg = -1.0;

        // Alternate which half-ray receives the 2nd outer step across pixels & frames
        // while the opposite half-ray takes a full-range jittered step (3 taps/slice).
        let pos_double = ((id.x + id.y + s + frame_parity) & 1u) == 0u;
        let t_near_lin = 0.16 + 0.30 * step_noise;
        let t_near = t_near_lin * t_near_lin * 0.72 + t_near_lin * 0.28;
        let t_far_lin = 0.56 + 0.42 * step_noise;
        let t_far = t_far_lin * t_far_lin * 0.72 + t_far_lin * 0.28;
        let t_mid_lin = 0.26 + 0.68 * step_noise;
        let t_mid = t_mid_lin * t_mid_lin * 0.72 + t_mid_lin * 0.28;

        // Tap 1: Positive side (near if pos_double, else full-range jittered)
        let uv_p0 = center_uv + dir_2d * radius_uv * select(t_mid, t_near, pos_double);
        if (uv_p0.x > 0.001 && uv_p0.x < 0.999 && uv_p0.y > 0.001 && uv_p0.y < 0.999) {
            let d_p = load_depth_uv(uv_p0, full_dims_f, max_px);
            if (d_p > 0.0) {
                let s_pos = reconstruct_pos(uv_p0, d_p);
                let delta = s_pos - pos;
                let len2 = dot(delta, delta);
                if (len2 > 1e-5) {
                    let falloff = clamp(1.0 - len2 * inv_r2, 0.0, 1.0);
                    let cos_h = mix(-1.0, dot(delta * inverseSqrt(len2), view_dir) - 0.048, falloff);
                    max_cos_pos = max(max_cos_pos, cos_h);
                }
            }
        }

        // Tap 2: Negative side (full-range jittered if pos_double, else near)
        let uv_n0 = center_uv - dir_2d * radius_uv * select(t_near, t_mid, pos_double);
        if (uv_n0.x > 0.001 && uv_n0.x < 0.999 && uv_n0.y > 0.001 && uv_n0.y < 0.999) {
            let d_n = load_depth_uv(uv_n0, full_dims_f, max_px);
            if (d_n > 0.0) {
                let s_pos = reconstruct_pos(uv_n0, d_n);
                let delta = s_pos - pos;
                let len2 = dot(delta, delta);
                if (len2 > 1e-5) {
                    let falloff = clamp(1.0 - len2 * inv_r2, 0.0, 1.0);
                    let cos_h = mix(-1.0, dot(delta * inverseSqrt(len2), view_dir) - 0.048, falloff);
                    max_cos_neg = max(max_cos_neg, cos_h);
                }
            }
        }

        // Tap 3: Outer far step on the alternating side
        let far_sign = select(-1.0, 1.0, pos_double);
        let uv_far = center_uv + dir_2d * radius_uv * (far_sign * t_far);
        if (uv_far.x > 0.001 && uv_far.x < 0.999 && uv_far.y > 0.001 && uv_far.y < 0.999) {
            let d_f = load_depth_uv(uv_far, full_dims_f, max_px);
            if (d_f > 0.0) {
                let s_pos = reconstruct_pos(uv_far, d_f);
                let delta = s_pos - pos;
                let len2 = dot(delta, delta);
                if (len2 > 1e-5) {
                    let falloff = clamp(1.0 - len2 * inv_r2, 0.0, 1.0);
                    let cos_h = mix(-1.0, dot(delta * inverseSqrt(len2), view_dir) - 0.048, falloff);
                    if (pos_double) {
                        max_cos_pos = max(max_cos_pos, cos_h);
                    } else {
                        max_cos_neg = max(max_cos_neg, cos_h);
                    }
                }
            }
        }

        let h1 = clamp(-acos(clamp(max_cos_neg, -1.0, 1.0)), n_angle - HALF_PI, 0.0);
        let h2 = clamp(acos(clamp(max_cos_pos, -1.0, 1.0)), 0.0, n_angle + HALF_PI);
        let sin_n = sin(n_angle);
        let arc1 = -cos(2.0 * h1 - n_angle) + cos_n + 2.0 * h1 * sin_n;
        let arc2 = -cos(2.0 * h2 - n_angle) + cos_n + 2.0 * h2 * sin_n;
        ao_sum += proj_n_len * 0.25 * (arc1 + arc2);
    }

    let gtao_fade = 1.0 - smoothstep(220.0, 750.0, dist);
    let raw_ao = clamp(pow(clamp(ao_sum * 0.5, 0.14, 1.0), mix(1.0, 1.26, close_urban)), 0.14, 1.0);
    let ao = mix(1.0, raw_ao, gtao_fade);

    // Short-range screen-space contact shadow (4 steps along sun_dir over 3.1 m reach)
    // to ground building bases, eaves, curbs, and street furniture up to 450 m.
    var contact_vis = 1.0;
    let sun_dir = normalize(g.sun_dir.xyz);
    let up = normalize(pos - g.planet_center.xyz);
    let sun_above = smoothstep(0.01, 0.08, dot(up, sun_dir));
    let ndl_cs = dot(normal, sun_dir);
    let contact_fade = (1.0 - smoothstep(180.0, 450.0, dist)) * sun_above * smoothstep(0.06, 0.24, ndl_cs);
    if (contact_fade > 0.005) {
        let p_start = pos + normal * (0.042 + dist * 0.0013);
        let p_end = p_start + sun_dir * 3.1;
        var max_occ = 0.0;
        let cs_jitter = ign(vec2<f32>(id.xy) + vec2<f32>(53.0, 11.0) + temporal_offset);
        for (var i = 0u; i < 4u; i += 1u) {
            let t = (f32(i) + 0.35 + 0.55 * cs_jitter) / 4.0;
            let p_step = mix(p_start, p_end, t);
            let clip = g.view_proj * vec4<f32>(p_step, 1.0);
            if (clip.w <= 0.05) {
                continue;
            }
            let ndc = clip.xy / clip.w;
            let uv_s = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (uv_s.x <= 0.002 || uv_s.x >= 0.998 || uv_s.y <= 0.002 || uv_s.y >= 0.998) {
                continue;
            }
            let scene_d = load_depth_uv(uv_s, full_dims_f, max_px);
            if (scene_d <= 0.0) {
                continue;
            }
            let surf_pos = reconstruct_pos(uv_s, scene_d);
            let ray_dist = length(p_step);
            let surf_dist = length(surf_pos);
            let delta_d = ray_dist - surf_dist;
            if (delta_d > 0.05 && delta_d < 2.6) {
                let w_near = smoothstep(0.05, 0.15, delta_d);
                let w_far = 1.0 - smoothstep(1.30, 2.60, delta_d);
                let edge_dist = max(abs(uv_s.x - 0.5), abs(uv_s.y - 0.5));
                let w_edge = 1.0 - smoothstep(0.45, 0.50, edge_dist);
                max_occ = max(max_occ, w_near * w_far * w_edge);
            }
        }
        contact_vis = 1.0 - max_occ * contact_fade;
    }

    textureStore(gtao_dst_tex, vec2<i32>(id.xy), vec4<f32>(ao, contact_vis, stored_dist, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_gtao_blur(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(gtao_dst_tex);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let max_coord = vec2<i32>(dims) - vec2<i32>(1);
    let center = vec2<i32>(id.xy);
    let c = textureLoad(gtao_src_tex, center, 0);
    let d0 = c.b;
    if (d0 >= 59000.0) {
        textureStore(gtao_dst_tex, center, c);
        return;
    }

    let inv_sigma = 1.0 / max(d0 * 0.035, 0.35);
    var acc = vec2<f32>(0.0);
    var w_sum = 0.0;
    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let p = clamp(center + vec2<i32>(dx, dy), vec2<i32>(0), max_coord);
            let s = textureLoad(gtao_src_tex, p, 0);
            let spatial = select(select(0.42, 0.65, dx == 0 || dy == 0), 1.0, dx == 0 && dy == 0);
            let diff = abs(s.b - d0) * inv_sigma;
            let w = spatial * exp(-diff * diff);
            acc += s.rg * w;
            w_sum += w;
        }
    }
    let out_rg = acc / max(w_sum, 1e-5);
    textureStore(gtao_dst_tex, center, vec4<f32>(out_rg, d0, 1.0));
}

struct ApplyVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_gtao_apply(@builtin(vertex_index) vi: u32) -> ApplyVsOut {
    var out: ApplyVsOut;
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    out.pos = vec4<f32>(x, y, 0.5, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_gtao_apply(in: ApplyVsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let dims = textureDimensions(scene_depth_tex);
    let clamped_px = clamp(px, vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let depth = textureLoad(scene_depth_tex, clamped_px, 0);
    // Sky pixels remain untouched (multiplicative identity).
    if (depth <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let s = textureSampleLevel(gtao_src_tex, gtao_samp, in.uv, 0.0);
    let ao_val = clamp(s.r, 0.14, 1.0);
    let contact_vis = clamp(s.g, 0.0, 1.0);
    let close_grounding = 1.0 - smoothstep(220.0, 460.0, s.b);
    let strength = mix(0.56, 0.72, close_grounding);
    let contact_floor = mix(0.76, 0.64, close_grounding);
    // Ease AO floor upward at dusk/night so emissive storefronts, recessed windows,
    // and neon signage are not crushed before bloom while ambient geometry stays moody.
    let up = normalize(-g.planet_center.xyz);
    let sun_dir = normalize(g.sun_dir.xyz);
    let night_w = 1.0 - smoothstep(-0.08, 0.10, dot(up, sun_dir));
    let night_floor = mix(0.0, 0.55, night_w);
    let occ = max(ao_val * mix(contact_floor, 1.0, contact_vis), night_floor);
    let factor = mix(1.0, occ, strength);
    return vec4<f32>(factor, factor, factor, 1.0);
}

// Instanced 8-view GPU tree impostors for mid-range and distant forests.
// Concatenated with aerial_perspective.wgsl, cloud_shadow_common.wgsl, cloud_shadow_sample.wgsl.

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

struct SunShadow {
    light_view_proj_0: mat4x4<f32>,
    light_view_proj_1: mat4x4<f32>,
    splits: vec4<f32>,
    tuning: vec4<f32>,
    normal_bias: vec4<f32>,
};

struct ImpostorFrame {
    half_w: f32,
    half_h: f32,
    centre_y: f32,
    canonical_h: f32,
};

struct FoliagePalette {
    // xyz: linear dark shadow core, w: autumn_prob
    col_a_autumn_prob: vec4<f32>,
    // xyz: linear warm sunlit tips, w: silhouette_group (0..4)
    col_b_silhouette: vec4<f32>,
    // xyz: linear bark/twig color
    bark_pad: vec4<f32>,
    // xyz: linear autumn core
    autumn_a_pad: vec4<f32>,
    // xyz: linear autumn sunlit tips
    autumn_b_pad: vec4<f32>,
};

struct ImpostorInstance {
    // xyz: tree root camera-relative ECEF, w: scale (height_m / canonical_h)
    origin_scale: vec4<f32>,
    // xyz: tree local X axis (east rotated by yaw), w: per-tree random [0,1)
    axis_x_rnd: vec4<f32>,
    // xyz: tree local Y axis (globe up), w: color_scale
    axis_y_color: vec4<f32>,
    // xyz: tree local Z axis (south rotated by yaw), w: unused
    axis_z_pad: vec4<f32>,
    // x: cell LOD fade, y: impostor outer blend [0..1], z: 3D near-tree blend [0..1], w: packed meta
    fade_meta: vec4<f32>,
};

struct CompactTreeImpostor {
    // xyz: tree.origin - cell_center_ecef, w: scale (height_m / canonical_h)
    local_pos_scale: vec4<f32>,
    // xyz: tree local X axis (east rotated by yaw), w: per-tree random [0,1)
    axis_x_rnd: vec4<f32>,
    // xyz: tree local Y axis (globe up), w: color_scale
    axis_y_color: vec4<f32>,
    // xyz: tree local Z axis (south rotated by yaw), w: packed meta bits
    axis_z_meta: vec4<f32>,
};

struct ActiveImpostorCell {
    // xyz: cell_center_ecef - cam_pos, w: cell LOD fade
    cell_center_rel_fade: vec4<f32>,
    // x: impostor_blend, y: near_3d_blend, z: bitcast<f32>(arena_offset), w: bitcast<f32>(record_count)
    blend_and_range: vec4<f32>,
    // x: prefix_sum_start, y: total_candidate_count, z: 0, w: 0
    prefix_pad: vec4<u32>,
};

struct VisibleImpostorRef {
    record_idx: u32,
    cell_idx: u32,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> instances: array<ImpostorInstance>;
@group(1) @binding(1) var<uniform> frames: array<ImpostorFrame, 48>;
@group(1) @binding(2) var impostor_albedo_tex: texture_2d_array<f32>;
@group(1) @binding(3) var impostor_normal_tex: texture_2d_array<f32>;
@group(1) @binding(4) var impostor_samp: sampler;
@group(1) @binding(5) var<uniform> palettes: array<FoliagePalette, 48>;
@group(1) @binding(6) var<storage, read> impostor_arena: array<CompactTreeImpostor>;
@group(1) @binding(7) var<storage, read> active_impostor_cells: array<ActiveImpostorCell>;
@group(1) @binding(8) var<storage, read> visible_impostor_refs: array<VisibleImpostorRef>;
@group(2) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(2) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(2) @binding(2) var<uniform> sun_shadow: SunShadow;

struct ImpostorVsOut {
    @builtin(position) clip: vec4<f32>,
    // xy: atlas_uv, z: mirrored quad_x [0..1], w: quad_y [0 bottom .. 1 top]
    @location(0) uv_quad: vec4<f32>,
    @location(1) world_pos: vec3<f32>,
    // xyz: axis_x * mirror_sign, w: camera distance (m)
    @location(2) @interpolate(flat) axis_x_dist: vec4<f32>,
    // xyz: globe up (axis_y), w: analytic atlas mip level
    @location(3) @interpolate(flat) axis_y_lod: vec4<f32>,
    // xyz: axis_z, w: per-tree random [0,1)
    @location(4) @interpolate(flat) axis_z_rnd: vec4<f32>,
    // x: cell_fade, y: impostor_blend, z: near_3d_blend, w: profile_id
    @location(5) @interpolate(flat) fade_profile: vec4<f32>,
    // rgb: pre-tinted shadow-core leaf albedo * color_var, w: daylight [0..1]
    @location(6) @interpolate(flat) leaf_col_a_day: vec4<f32>,
    // rgb: pre-tinted sunlit-tip leaf albedo * color_var, w: moon_visibility
    @location(7) @interpolate(flat) leaf_col_b_moon: vec4<f32>,
    // rgb: bark albedo * color_var, w: backlit factor (pow(max(dot(-cam_dir, sun_dir), 0), 3))
    @location(8) @interpolate(flat) bark_backlit: vec4<f32>,
    // rgb: lower-hemisphere ambient (ground fill + moon + bounce), w: silhouette_group
    @location(9) @interpolate(flat) amb_lo_sil: vec4<f32>,
    // rgb: upper-hemisphere ambient (sky fill + moon + bounce), w: far_t [0..1]
    @location(10) @interpolate(flat) amb_hi_far: vec4<f32>,
    @location(11) aerial_trans: vec3<f32>,
    // rgb: aerial_inscatter, w: sakura spring bloom weight [0..0.90] for soft rose SSS
    @location(12) aerial_inscatter_sakura: vec4<f32>,
};

struct ImpostorAerial {
    trans: vec3<f32>,
    inscatter: vec3<f32>,
};

fn compute_impostor_aerial(position: vec3<f32>) -> ImpostorAerial {
    let distance_m = length(position);
    if (distance_m < 0.001) {
        return ImpostorAerial(vec3<f32>(1.0), vec3<f32>(0.0));
    }
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    let orbital_fade = 1.0 - smoothstep(250000.0, 420000.0, observer_height);
    if (orbital_fade <= 0.0) {
        return ImpostorAerial(vec3<f32>(1.0), vec3<f32>(0.0));
    }
    let observer_up = -g.planet_center.xyz / max(planet_r, 1.0);
    let depth = min(
        aerial_optical_depth_with(position, distance_m, observer_height, observer_up),
        40.0,
    );
    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    let spectral_w = smoothstep(3500.0, 14000.0, visibility) * ld.sun_color_intensity.w;
    let spectral_k = mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.84, 0.98, 1.24), spectral_w);
    let trans = mix(vec3<f32>(1.0), exp(-spectral_k * depth), orbital_fade);
    let horizon = aerial_haze_color(position / distance_m, observer_up, normalize(g.sun_dir.xyz));
    return ImpostorAerial(trans, horizon * (vec3<f32>(1.0) - trans));
}

const IMPOSTOR_VIEWS: f32 = 8.0;
const TAU: f32 = 6.28318530718;

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + vec2<f32>(45.32));
    return fract(r.x * r.y);
}

/// Smooth continuous 2D value noise (zero square-cell checkerboard seams).
fn smooth_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn build_impostor_vs(vid: u32, inst: ImpostorInstance) -> ImpostorVsOut {
    let meta_bits = bitcast<u32>(inst.fade_meta.w);
    let profile_id = min(meta_bits & 255u, 47u);
    let season_class = (meta_bits >> 8u) & 15u;
    let frame = frames[profile_id];

    let root = inst.origin_scale.xyz;
    let scale = inst.origin_scale.w;
    let ax = inst.axis_x_rnd.xyz;
    let up = normalize(inst.axis_y_color.xyz);
    let az = inst.axis_z_pad.xyz;
    let rnd = inst.axis_x_rnd.w;

    // Anchor root slightly below terrain surface so sloped mountain trees never float.
    let height_m = frame.canonical_h * scale;
    let anchored_root = root - up * (0.08 * height_m);
    let crown_mid = anchored_root + up * (frame.centre_y * scale);
    let to_cam = -crown_mid;
    let dist = max(length(to_cam), 1.0);
    let cam_dir = to_cam / dist;

    var horiz = to_cam - up * dot(to_cam, up);
    let horiz_len = length(horiz);
    if (horiz_len > 1e-4) {
        horiz = horiz / horiz_len;
    } else {
        horiz = normalize(az);
    }
    let right = normalize(cross(up, horiz));

    // Restrained pitch tilt (max 0.15) keeps mountain skylines upright without squashing.
    let look_down = clamp(dot(cam_dir, up), 0.0, 1.0);
    let cam_up = normalize(cross(right, cam_dir));
    let pitch_tilt = smoothstep(0.24, 0.85, look_down) * 0.15;
    let bill_up = normalize(mix(up, cam_up, pitch_tilt));

    // True physical proportions (no far_widen or height stretch inflation).
    let width_jitter = 0.92 + 0.16 * fract(rnd * 7.31);
    let half_w = frame.half_w * scale * width_jitter;
    let half_h = frame.half_h * scale;

    // Analytic screen-space size for both sub-pixel culling and mip level selection.
    let px_per_m = (0.5 * g.viewport.y) / max(dist * g.viewport.z, 1e-3);
    let px_w = (2.0 * half_w) * px_per_m;
    let pitch_cos = max(abs(dot(bill_up, cam_up)), 0.25);
    let px_h = (2.0 * half_h * pitch_cos) * px_per_m;

    // Smooth stochastic sub-pixel thinning across 1.6..2.8 px culls invisible
    // distant impostor quads before rasterization (all 6 vertices agree).
    let subpx_keep = smoothstep(1.6, 2.8, px_h);
    let thin_rnd = fract(rnd * 13.71);
    if (px_h < 1.6 || (px_h < 2.8 && thin_rnd >= subpx_keep)) {
        var culled: ImpostorVsOut;
        culled.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return culled;
    }

    // Quad corners (two CCW triangles): q.x in [0,1], q.y in [0 bottom, 1 top]
    var q = vec2<f32>(0.0, 0.0);
    switch vid {
        case 0u: { q = vec2<f32>(0.0, 0.0); }
        case 1u: { q = vec2<f32>(1.0, 0.0); }
        case 2u: { q = vec2<f32>(1.0, 1.0); }
        case 3u: { q = vec2<f32>(0.0, 0.0); }
        case 4u: { q = vec2<f32>(1.0, 1.0); }
        default: { q = vec2<f32>(0.0, 1.0); }
    }

    var world_pos = crown_mid
        + right * ((q.x - 0.5) * 2.0 * half_w)
        + bill_up * ((q.y - 0.5) * 2.0 * half_h);

    // Unified phase-coherent canopy wind sway matching 3D trees & ground cover.
    let wind_len = length(g.wind.xy);
    let wind_strength = clamp(wind_len + g.wind.w * 0.35, 0.0, 18.0);
    if (wind_strength > 0.05 && q.y > 0.05) {
        let pole_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
        let east_t = normalize(cross(pole_ref, up));
        let north_t = cross(up, east_t);
        let wind_vec = east_t * g.wind.x + north_t * g.wind.y;
        let wind_dir = select(
            east_t * 0.8 + north_t * 0.6,
            wind_vec / max(wind_len, 1e-4),
            wind_len > 0.05,
        );
        let root_m = root + g.material_origin.xyz;
        let root_phase = dot(root_m, wind_dir) * 0.08 + dot(root_m, cross(up, wind_dir)) * 0.03;
        let h_scale = clamp(height_m / 12.0, 0.4, 1.4);
        let sway = sin(g.temporal.w * 1.4 + root_phase)
            * wind_strength * 0.025 * (q.y * q.y) * h_scale;
        let cross_sway = cos(g.temporal.w * 2.1 + root_phase * 1.37)
            * wind_strength * 0.008 * (q.y * q.y) * h_scale;
        world_pos += wind_dir * sway + cross(up, wind_dir) * cross_sway;
    }

    // Select nearest of the 8 azimuth views in tree-local (ax, az) space,
    // with per-instance horizontal mirroring to double silhouette variety.
    let mirrored = fract(rnd * 3.17) < 0.5;
    let mirror_sign = select(1.0, -1.0, mirrored);
    let lx = dot(horiz, ax);
    let lz = dot(horiz, az);
    let raw_heading = atan2(lx, lz);
    let heading = select(raw_heading, -raw_heading, mirrored);
    let view_f = fract(heading / TAU + 1.0) * IMPOSTOR_VIEWS;
    let view_idx = floor(view_f + 0.5) % IMPOSTOR_VIEWS;

    let local_u = clamp(select(q.x, 1.0 - q.x, mirrored), 0.008, 0.992);
    let local_v = clamp(1.0 - q.y, 0.006, 0.994);
    let atlas_uv = vec2<f32>((view_idx + local_u) / IMPOSTOR_VIEWS, local_v);

    // Per-tree two-tone FoliagePalette + 240 m stand drift + strictly per-instance
    // autumn/seasonal tint evaluated in VS (affine in warm_tip, exact parity with FS).
    let pal = palettes[profile_id];
    let tree_world = crown_mid + g.material_origin.xyz;
    let stand_drift = smooth_noise_2d(tree_world.xz * (1.0 / 240.0));
    let stand_tint = mix(vec3<f32>(0.92, 0.99, 1.04), vec3<f32>(1.08, 1.02, 0.90), stand_drift);
    let inst_val = (0.91 + 0.18 * fract(rnd * 3.73)) * (0.94 + 0.12 * stand_drift);
    var col_a = pal.col_a_autumn_prob.rgb * stand_tint * inst_val;
    var col_b = pal.col_b_silhouette.rgb * stand_tint * inst_val;

    let phase = g.surface.x;
    let autumn = smoothstep(0.56, 0.69, phase) * (1.0 - smoothstep(0.84, 0.94, phase));
    let spring = smoothstep(0.08, 0.18, phase) * (1.0 - smoothstep(0.28, 0.38, phase));
    let autumn_prob = pal.col_a_autumn_prob.w;
    var sakura_w = 0.0;
    if (autumn_prob > 0.01 && autumn > 0.001) {
        let thresh = 1.0 - autumn_prob;
        let turn_w = smoothstep(thresh - 0.05, thresh + 0.05, rnd) * autumn * 0.96;
        col_a = mix(col_a, pal.autumn_a_pad.rgb * inst_val, turn_w);
        col_b = mix(col_b, pal.autumn_b_pad.rgb * inst_val, turn_w);
    } else if (season_class == 6u) {
        let dry = clamp((1.0 - g.weather0.y) * (1.0 - g.weather1.x), 0.0, 1.0) * 0.65;
        col_a = mix(col_a, pal.autumn_a_pad.rgb, dry);
        col_b = mix(col_b, pal.autumn_b_pad.rgb, dry);
    } else if (season_class == 7u) {
        // Luminous cloud-like pale Sakura cherry-blossom pink/white (Somei Yoshino):
        // warm pale petal-white/pink outer canopy over soft rose inner crown.
        let blush = fract(rnd * 5.17);
        let sakura_inner = mix(vec3<f32>(0.78, 0.48, 0.58), vec3<f32>(0.84, 0.56, 0.66), blush * 0.40);
        let sakura_outer = mix(vec3<f32>(0.95, 0.74, 0.80), vec3<f32>(0.98, 0.84, 0.88), blush * 0.45);
        sakura_w = spring * 0.90;
        col_a = mix(col_a, sakura_inner * inst_val, sakura_w);
        col_b = mix(col_b, sakura_outer * inst_val, sakura_w);
    } else if (season_class == 8u) {
        let blossom = vec3<f32>(0.72, 0.54, 0.58);
        col_a = mix(col_a, blossom, spring * 0.55);
        col_b = mix(col_b, blossom, spring * 0.55);
    }
    let raw_color_var = mix(1.0, inst.axis_y_color.w, 0.42);
    let color_var = mix(raw_color_var, 1.0, sakura_w * 0.65);
    col_a *= color_var;
    col_b *= color_var;
    let bark_col = pal.bark_pad.rgb * raw_color_var;

    // Per-tree lighting invariants & hemisphere ambient endpoints.
    let tree_up = normalize(crown_mid - g.planet_center.xyz);
    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let solar_alt = dot(tree_up, sun_dir);
    let daylight = smoothstep(-0.03, 0.12, solar_alt);
    let lunar_alt = dot(tree_up, moon_dir);
    let moon_visibility = smoothstep(-0.01, 0.025, lunar_alt) * g.moon_dir.w;
    let moon_fill = vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;
    let bounce_day = ld.bounce_color.rgb * (0.65 * daylight);
    let amb_lo = ld.hemi_ground.rgb * ld.hemi_ground.w + moon_fill + bounce_day;
    let amb_hi = ld.hemi_sky.rgb + moon_fill + bounce_day * 0.5;
    let backlit_raw = pow(max(dot(-cam_dir, sun_dir), 0.0), 3.0);

    // Analytic mip level for the 8-view 512x96 (64x96/view) atlas.
    let texels_per_px = max(64.0 / max(px_w, 1.0), 96.0 / max(px_h, 1.0));
    let atlas_lod = clamp(log2(max(texels_per_px, 1.0)), 0.0, 4.0);
    let far_t = smoothstep(560.0, 760.0, dist);
    let aerial = compute_impostor_aerial(world_pos);

    var out: ImpostorVsOut;
    out.clip = g.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv_quad = vec4<f32>(atlas_uv, select(q.x, 1.0 - q.x, mirrored), q.y);
    out.world_pos = world_pos;
    out.axis_x_dist = vec4<f32>(ax * mirror_sign, dist);
    out.axis_y_lod = vec4<f32>(up, atlas_lod);
    out.axis_z_rnd = vec4<f32>(az, rnd);
    out.fade_profile = vec4<f32>(
        inst.fade_meta.x,
        inst.fade_meta.y,
        inst.fade_meta.z,
        f32(profile_id),
    );
    out.leaf_col_a_day = vec4<f32>(col_a, daylight);
    out.leaf_col_b_moon = vec4<f32>(col_b, moon_visibility);
    out.bark_backlit = vec4<f32>(bark_col, backlit_raw);
    out.amb_lo_sil = vec4<f32>(amb_lo, pal.col_b_silhouette.w);
    out.amb_hi_far = vec4<f32>(amb_hi, far_t);
    out.aerial_trans = aerial.trans;
    out.aerial_inscatter_sakura = vec4<f32>(aerial.inscatter, sakura_w);
    return out;
}

@vertex
fn vs_impostor(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ImpostorVsOut {
    return build_impostor_vs(vid, instances[iid]);
}

@vertex
fn vs_impostor_indirect(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ImpostorVsOut {
    let vref = visible_impostor_refs[iid];
    let rec = impostor_arena[vref.record_idx];
    let cell = active_impostor_cells[vref.cell_idx];
    var inst: ImpostorInstance;
    inst.origin_scale = vec4<f32>(
        cell.cell_center_rel_fade.xyz + rec.local_pos_scale.xyz,
        rec.local_pos_scale.w,
    );
    inst.axis_x_rnd = rec.axis_x_rnd;
    inst.axis_y_color = rec.axis_y_color;
    inst.axis_z_pad = vec4<f32>(rec.axis_z_meta.xyz, 0.0);
    inst.fade_meta = vec4<f32>(
        cell.cell_center_rel_fade.w,
        cell.blend_and_range.x,
        cell.blend_and_range.y,
        rec.axis_z_meta.w,
    );
    return build_impostor_vs(vid, inst);
}

fn hash_u32(value: u32) -> u32 {
    var x = value;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn pixel_hash(pixel: vec2<u32>) -> f32 {
    return f32(hash_u32(pixel.x ^ (pixel.y * 0x9e3779b9u)) >> 8u) * (1.0 / 16777216.0);
}

fn dither_keeps(alpha: f32, noise: f32) -> bool {
    if (alpha >= 1.0) {
        return true;
    }
    return select(noise >= 1.0 + alpha, noise < alpha, 0.0 <= alpha);
}

/// Analytic ragged far-crown silhouette SDF (`golden-line` style) preventing
/// coarse far mips from turning mountain skylines into flat-topped square pegs.
/// Uses Chebyshev angle harmonics and polynomial envelopes (zero `atan2`/`pow`).
/// Returns `vec2(alpha_01, trunk_mask_01)`.
fn far_crown_silhouette(qx: f32, qy: f32, group: u32, rnd: f32) -> vec2<f32> {
    let sx = (qx - 0.5) * 2.0;
    let sy = qy;
    let ph = rnd * TAU;
    let ragged = sin(sy * 21.0 + ph * 2.7 + sx * 4.5) * 0.55
        + cos(sy * 39.0 - ph * 4.3 + sx * 9.0) * 0.45;

    // Grounded trunk/foot stem so distant crowns never float detached from slopes.
    var foot_half_w = 0.13;
    var foot_top = 0.22;
    var crown_sdf = 1.0;

    switch group {
        // 0: Spire (spruce, fir, cedar, larch, redwood)
        case 0u: {
            foot_half_w = 0.12;
            foot_top = 0.18;
            let t = clamp((sy - 0.10) / 0.89, 0.0, 1.0);
            let tier_notches = 0.80 + 0.28 * (0.5 + 0.5 * sin(t * 28.0 + ph * 3.1));
            let asym = 0.08 * sin(t * 11.0 + ph);
            let u = 1.0 - t;
            let spire_env = u * 0.78 + sqrt(u) * 0.22;
            let max_r = spire_env * 0.84 * tier_notches * (1.0 + 0.14 * ragged);
            let vert_cap = max(0.10 - sy, sy - 0.99);
            crown_sdf = max(abs(sx - asym) - max_r, vert_cap * 2.2);
        }
        // 1: Round broadleaf / pine canopy
        case 1u: {
            foot_half_w = 0.14;
            foot_top = 0.34;
            let dx = sx / 0.82;
            let dy = (sy - 0.58) / 0.40;
            let r2 = dx * dx + dy * dy;
            let inv_r = inverseSqrt(max(r2, 1e-6));
            let r = r2 * inv_r;
            let cx = dx * inv_r;
            let cy = dy * inv_r;
            let c2 = cx * cx - cy * cy;
            let s2 = 2.0 * cx * cy;
            let c4 = c2 * c2 - s2 * s2;
            let s4 = 2.0 * c2 * s2;
            let c5 = c4 * cx - s4 * cy;
            let s5 = s4 * cx + c4 * cy;
            let c9 = c5 * c4 - s5 * s4;
            let s9 = s5 * c4 + c5 * s4;
            let p2 = ph * 2.0;
            let p37 = ph * 3.7;
            let lobes = 0.86
                + 0.18 * (s5 * cos(p2) + c5 * sin(p2))
                + 0.10 * (c9 * cos(p37) + s9 * sin(p37))
                + 0.07 * ragged;
            crown_sdf = r - lobes;
        }
        // 2: Spindle (birch, aspen, cypress, columnar poplar)
        case 2u: {
            foot_half_w = 0.11;
            foot_top = 0.24;
            let t = clamp((sy - 0.12) / 0.86, 0.0, 1.0);
            let env = max(4.0 * t * (1.0 - t), 0.0);
            let max_r = (env * 0.65 + sqrt(env) * 0.35) * 0.56 * (0.88 + 0.18 * ragged);
            let vert_cap = max(0.12 - sy, sy - 0.98);
            crown_sdf = max(abs(sx) - max_r, vert_cap * 2.4);
        }
        // 3: Mound / scrub / olive / acacia / stone pine
        case 3u: {
            foot_half_w = 0.14;
            foot_top = 0.32;
            let dx = sx / 0.88;
            let dy = (sy - 0.54) / 0.34;
            let r2 = dx * dx + dy * dy;
            let inv_r = inverseSqrt(max(r2, 1e-6));
            let r = r2 * inv_r;
            let cx = dx * inv_r;
            let cy = dy * inv_r;
            let c2 = cx * cx - cy * cy;
            let s2 = 2.0 * cx * cy;
            let c3 = c2 * cx - s2 * cy;
            let s3 = s2 * cx + c2 * cy;
            let c6 = c3 * c3 - s3 * s3;
            let s6 = 2.0 * s3 * c3;
            let p19 = ph * 1.9;
            let lobes = 0.86 + 0.16 * (s6 * cos(p19) + c6 * sin(p19)) + 0.09 * ragged;
            crown_sdf = r - lobes;
        }
        // 4: Palm (slender curved trunk + star-burst arching fronds)
        default: {
            let lean = 0.16 * sin(ph) * sy * sy;
            foot_half_w = 0.09;
            foot_top = 0.78;
            let px = (sx - lean) / 0.86;
            let py = (sy - 0.78) / 0.24;
            let r2 = px * px + py * py;
            let inv_r = inverseSqrt(max(r2, 1e-6));
            let r = r2 * inv_r;
            let cx = px * inv_r;
            let cy = py * inv_r;
            let c2 = cx * cx - cy * cy;
            let s2 = 2.0 * cx * cy;
            let c3 = c2 * cx - s2 * cy;
            let s3 = s2 * cx + c2 * cy;
            let c4 = c2 * c2 - s2 * s2;
            let s4 = 2.0 * c2 * s2;
            let c7 = c4 * c3 - s4 * s3;
            let s7 = s4 * c3 + c4 * s3;
            let w = max(0.5 + 0.5 * (c7 * cos(ph) - s7 * sin(ph)), 0.0);
            let fronds = 0.54 + 0.44 * (w * sqrt(w));
            crown_sdf = r - fronds;
            let trunk_sdf = max(abs(sx - lean) - foot_half_w, max(0.02 - sy, sy - foot_top) * 3.0);
            let is_trunk = select(0.0, 1.0, trunk_sdf < crown_sdf);
            let d = min(crown_sdf, trunk_sdf);
            return vec2<f32>(smoothstep(0.06, -0.05, d), is_trunk);
        }
    }

    let trunk_sdf = max(abs(sx) - foot_half_w, max(0.01 - sy, sy - foot_top) * 3.0);
    let is_trunk = select(0.0, 1.0, trunk_sdf < crown_sdf);
    let d = min(crown_sdf, trunk_sdf);
    return vec2<f32>(smoothstep(0.06, -0.05, d), is_trunk);
}

fn cascade_sun_visibility(world_pos: vec3<f32>, ndl: f32, cascade: u32) -> f32 {
    var light_view_proj = sun_shadow.light_view_proj_0;
    if (cascade == 1u) {
        light_view_proj = sun_shadow.light_view_proj_1;
    }
    let projected = light_view_proj * vec4<f32>(world_pos, 1.0);
    let uv = projected.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (projected.z <= 0.0 || projected.z >= 1.0
        || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return 1.0;
    }
    let reference = projected.z
        - sun_shadow.tuning.z
        - sun_shadow.tuning.w * (1.0 - ndl);
    let visibility = textureSampleCompareLevel(
        sun_shadow_tex, sun_shadow_samp, uv, i32(cascade), reference,
    );
    return mix(1.0, visibility, sun_shadow.tuning.y);
}

fn sun_visibility(world_pos: vec3<f32>, ndl: f32, pixel: vec2<u32>) -> f32 {
    if (sun_shadow.tuning.y <= 0.0 || ndl <= 0.0) {
        return 1.0;
    }
    let distance_m = length(world_pos);
    if (distance_m >= sun_shadow.splits.y) {
        return 1.0;
    }
    var visibility: f32;
    if (distance_m < sun_shadow.splits.z) {
        visibility = cascade_sun_visibility(world_pos, ndl, 0u);
    } else if (distance_m < sun_shadow.splits.x) {
        let cascade_blend = smoothstep(sun_shadow.splits.z, sun_shadow.splits.x, distance_m);
        let v0 = cascade_sun_visibility(world_pos, ndl, 0u);
        let v1 = cascade_sun_visibility(world_pos, ndl, 1u);
        visibility = mix(v0, v1, cascade_blend);
    } else {
        visibility = cascade_sun_visibility(world_pos, ndl, 1u);
    }
    if (distance_m >= sun_shadow.splits.w) {
        let fade = smoothstep(sun_shadow.splits.w, sun_shadow.splits.y, distance_m);
        return mix(visibility, 1.0, fade);
    }
    return visibility;
}

@fragment
fn fs_impostor(in: ImpostorVsOut) -> @location(0) vec4<f32> {
    let pixel = vec2<u32>(floor(in.clip.xy));
    let p_noise = pixel_hash(pixel);
    let cell_fade = in.fade_profile.x;
    if (!dither_keeps(cell_fade, p_noise)) {
        discard;
    }
    let impostor_blend = in.fade_profile.y;
    let near_3d_blend = in.fade_profile.z;
    // Exact complement to 3D near trees (which keep p_noise < near_3d_blend)
    // and to chunk-baked fallback trees (which keep p_noise >= max(near, impostor)).
    if (near_3d_blend > 0.0 && p_noise < near_3d_blend) {
        discard;
    }
    if (impostor_blend < 1.0 && p_noise >= impostor_blend) {
        discard;
    }

    let profile_idx = min(u32(in.fade_profile.w + 0.5), 47u);
    let atlas_uv = in.uv_quad.xy;
    let qx = in.uv_quad.z;
    let qy = in.uv_quad.w;
    let axis_x_m = in.axis_x_dist.xyz;
    let dist = in.axis_x_dist.w;
    let up = in.axis_y_lod.xyz;
    let atlas_lod = in.axis_y_lod.w;
    let axis_z = in.axis_z_rnd.xyz;
    let rnd = in.axis_z_rnd.w;
    let sil_group = u32(in.amb_lo_sil.w + 0.5);
    let far_t = in.amb_hi_far.w;

    // Blend photographed impostor silhouette cleanly into analytic ragged far-crown
    // outline SDF across 560..760 m so distant mountain skylines never turn into
    // flat-topped square mip pegs. Skip unused silhouette SDF in the near zone and
    // skip both atlas textures in the far zone.
    var albedo_s = vec4<f32>(0.0);
    var far_sil = vec2<f32>(0.0, 0.0);
    if (far_t <= 0.001) {
        albedo_s = textureSampleLevel(
            impostor_albedo_tex, impostor_samp, atlas_uv, i32(profile_idx), atlas_lod,
        );
        if (albedo_s.a < 0.42) {
            discard;
        }
    } else if (far_t >= 0.999) {
        far_sil = far_crown_silhouette(qx, qy, sil_group, rnd);
        if (far_sil.x < 0.48) {
            discard;
        }
    } else {
        albedo_s = textureSampleLevel(
            impostor_albedo_tex, impostor_samp, atlas_uv, i32(profile_idx), atlas_lod,
        );
        far_sil = far_crown_silhouette(qx, qy, sil_group, rnd);
        let eff_alpha = mix(albedo_s.a, far_sil.x, far_t);
        let cutoff = mix(0.42, 0.48, far_t);
        if (eff_alpha < cutoff) {
            discard;
        }
    }

    // Reconstruct tintable linear material channels with edge un-bleed to prevent
    // dark outline ringing where hardware bilinear filtering blends covered crown
    // texels against transparent (0,0,0,0) atlas background, transitioning smoothly
    // into crisp analytic crown shading at far distance.
    let analytic_lum_ao = mix(0.56, 1.06, clamp(qy, 0.0, 1.0));
    let analytic_warm = smoothstep(0.18, 0.86, qy);
    var leaf_lum_ao = analytic_lum_ao;
    var warm_tip = analytic_warm;
    var bark_mask = far_sil.y;
    var crown_y = qy;
    let sx = (qx - 0.5) * 2.0;
    let n_far = normalize(
        axis_x_m * (sx * 0.65)
        + up * (0.45 + 0.45 * qy)
        + axis_z * 0.42,
    );
    var n = n_far;
    if (far_t < 0.999) {
        let edge_unbleed = 1.0 / max(albedo_s.a, 0.42);
        let tex_valid = smoothstep(0.18, 0.58, albedo_s.a) * (1.0 - far_t * 0.72);
        let tex_lum_ao = clamp(albedo_s.r * 2.0 * mix(1.0, edge_unbleed, 0.65), 0.50, 1.15);
        let tex_warm = clamp(albedo_s.g * mix(1.0, edge_unbleed, 0.55), 0.0, 1.0);
        let tex_bark = clamp(albedo_s.b, 0.0, 1.0);
        leaf_lum_ao = mix(analytic_lum_ao, tex_lum_ao, tex_valid);
        warm_tip = mix(analytic_warm, tex_warm, tex_valid);
        bark_mask = mix(far_sil.y, tex_bark, tex_valid);
        // Skip normal-map fetch beyond 480 m, smoothly fading out across 360..480 m.
        let normal_valid = tex_valid * (1.0 - smoothstep(360.0, 480.0, dist));
        if (normal_valid > 0.001) {
            let normal_s = textureSampleLevel(
                impostor_normal_tex, impostor_samp, atlas_uv, i32(profile_idx), atlas_lod,
            );
            crown_y = mix(qy, normal_s.a, normal_valid);
            let n_obj = normal_s.rgb * 2.0 - vec3<f32>(1.0);
            let n_tex_raw = axis_x_m * n_obj.x + up * n_obj.y + axis_z * n_obj.z;
            let n_tex = select(n_far, normalize(n_tex_raw), dot(n_tex_raw, n_tex_raw) > 1e-4);
            let n_mix = mix(n_far, n_tex, normal_valid);
            n = select(n_far, normalize(n_mix), dot(n_mix, n_mix) > 1e-4);
        }
    }

    // Two-tone pre-tinted foliage albedo + bark evaluated in VS; interpolate by warm_tip.
    let leaf_col = mix(in.leaf_col_a_day.rgb, in.leaf_col_b_moon.rgb, warm_tip);
    let base_albedo = mix(leaf_col, in.bark_backlit.rgb, bark_mask) * leaf_lum_ao;

    // --- Unified LookDev ThinLightingModel pass with sunlit SSS & crown gradient ---
    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let daylight = in.leaf_col_a_day.w;
    let moon_visibility = in.leaf_col_b_moon.w;

    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w);
    let cloud_transmission = max(
        cloud_sunlight(in.world_pos, 1.0, mix(1.0, 0.38, local_overcast)),
        0.38,
    );
    let direct_color = ld.sun_color_intensity.rgb;

    // Vertical canopy crown lighting gradient: bright sunlit treetop crowns
    // contrasting against deep cool-shaded forest-floor bases so sweeping
    // hillsides read as dense, velvety 3D forest carpets. Luminous Sakura
    // clouds lift the interior floor gently so blossoms read airy and soft.
    let sakura_w = in.aerial_inscatter_sakura.w;
    let crown_h = clamp(crown_y, 0.0, 1.0);
    let hemi = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
    let crown_ao = mix(mix(0.36, 0.58, sakura_w), 1.14, smoothstep(0.04, 0.86, crown_h));
    let crown_shade_tint = mix(
        mix(vec3<f32>(0.76, 0.88, 1.06), vec3<f32>(0.96, 0.86, 0.94), sakura_w),
        vec3<f32>(1.05, 1.03, 0.95),
        smoothstep(0.08, 0.82, crown_h),
    );
    let crown_sun_grad = mix(mix(0.48, 0.68, sakura_w), 1.28, smoothstep(0.10, 0.88, crown_h));
    let ambient_term = mix(in.amb_lo_sil.rgb, in.amb_hi_far.rgb, hemi) * crown_ao * crown_shade_tint;

    // Shadow-killed direct sun with soft foliar wrap diffuse.
    let ndl = max(dot(n, sun_dir), 0.0);
    let shadow_pos = in.world_pos + sun_dir * 3.0;
    let key_visibility = sun_visibility(shadow_pos, ndl, pixel) * cloud_transmission;
    let sun_wrap = max(dot(n, sun_dir) * 0.65 + 0.35, 0.0);
    let direct_sun = direct_color * (sun_wrap * crown_sun_grad * daylight * key_visibility);
    let direct_moon = vec3<f32>(0.038, 0.060, 0.120)
        * (max(dot(n, moon_dir), 0.0) * moon_visibility);

    // Sunlit backlit foliage subsurface scattering (warm golden-emerald translucency
    // shifting to soft luminous rose-petal translucency on blooming Sakura).
    let backlit = in.bark_backlit.w * daylight;
    let back_n = max(dot(-n, sun_dir), 0.0) * 0.30 * daylight;
    let crown_trans = mix(0.35, 1.15, smoothstep(0.18, 0.90, crown_h));
    let leaf_mask = 1.0 - bark_mask;
    let sss_tint = mix(
        vec3<f32>(1.28, 1.24, 0.42),
        vec3<f32>(1.36, 0.96, 1.10),
        sakura_w,
    );
    let sss_energy = (backlit * mix(0.78, 1.05, sakura_w) + back_n * mix(1.0, 1.32, sakura_w));
    let sss = direct_color * base_albedo * sss_tint
        * (sss_energy * leaf_mask * crown_trans * key_visibility);

    var lit = base_albedo * (ambient_term + direct_sun + direct_moon) + sss;

    // Weather wetness & restrained winter snow dusting (max 0.30 on strictly upward upper boughs).
    let wet = clamp(g.weather1.x, 0.0, 1.0);
    lit *= mix(1.0, 0.84, wet);
    let snow = clamp(g.weather1.y, 0.0, 1.0)
        * smoothstep(0.62, 0.90, dot(n, up))
        * smoothstep(0.35, 0.80, crown_y);
    let snow_lit = vec3<f32>(0.76, 0.82, 0.90) * (ambient_term + direct_sun * 0.72);
    lit = mix(lit, snow_lit, snow * 0.30);

    return vec4<f32>(lit * in.aerial_trans + in.aerial_inscatter_sakura.rgb, 1.0);
}

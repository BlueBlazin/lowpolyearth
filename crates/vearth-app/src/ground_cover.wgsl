// Global GPU-instanced natural ground cover: slender curved 3-segment meadow
// grass blades, forest-floor shade ferns, standing golden wheat stalks with
// nodding ears, shoreline reeds, woody forest understory shrubs, and half-buried
// weathered alpine/shoreline boulders, with 5-part seamless terrain melt.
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

struct GroundCoverInstance {
    // xyz: root camera-relative ECEF, w: height_m
    origin_height: vec4<f32>,
    // xyz: globe up unit vector, w: blade half-width (m)
    up_width: vec4<f32>,
    // rgb: linear terrain-anchored base tint, w: yaw_rad
    color_yaw: vec4<f32>,
    // x: rnd [0..1], y: distance scale fade [0..1], z: cell LOD fade, w: kind (0..5)
    params: vec4<f32>,
};

struct CompactGroundCover {
    // xyz: tuft.origin_ecef - cell_center_ecef, w: height_m
    local_pos_height: vec4<f32>,
    // xyz: globe up unit vector, w: blade half-width / shrub width / boulder diameter (m)
    up_width: vec4<f32>,
    // rgb: linear terrain-anchored base tint, w: yaw_rad
    color_yaw: vec4<f32>,
    // x: rnd [0..1], y: kind (0..5), z: unused, w: unused
    rnd_kind_pad: vec4<f32>,
};

struct ActiveGroundCoverCell {
    // xyz: cell_center_ecef - cam_pos, w: cell LOD fade
    cell_center_rel_fade: vec4<f32>,
    // x: bitcast<f32>(arena_offset), y: bitcast<f32>(record_count), z: fully_inside, w: unused
    range_and_flags: vec4<f32>,
    // x: prefix_sum_start, y: total_candidate_count, z: 0, w: 0
    prefix_pad: vec4<u32>,
};

struct VisibleCoverRef {
    record_idx: u32,
    cell_idx: u32,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> tufts: array<GroundCoverInstance>;
@group(1) @binding(1) var<storage, read> cover_arena: array<CompactGroundCover>;
@group(1) @binding(2) var<storage, read> active_cover_cells: array<ActiveGroundCoverCell>;
@group(1) @binding(3) var<storage, read> visible_cover_refs: array<VisibleCoverRef>;
@group(2) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(2) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(2) @binding(2) var<uniform> sun_shadow: SunShadow;

struct CoverVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    // x: blade vertical fraction [0 root .. 1 tip] (boulder: height above soil),
    // y: blade across [-1..1] (boulder: facet_rnd), z: cell_fade, w: kind
    @location(3) blade_info: vec4<f32>,
    // x: per-blade deterministic random [0..1], y: per-tuft rnd [0..1]
    @location(4) extra: vec2<f32>,
};

const TAU: f32 = 6.28318530718;

// Deterministic vertex position on a half-buried weathered 6-sided two-tier
// natural boulder (returns xyz camera-relative offset from `root`, w = unclamped
// height above ground line where 0.0 is soil contact and ~1.0 is the broad dome).
fn boulder_ring_point(
    ring: u32,
    side: u32,
    radius_m: f32,
    height_m: f32,
    yaw: f32,
    rnd: f32,
    east: vec3<f32>,
    north: vec3<f32>,
    up: vec3<f32>,
) -> vec4<f32> {
    let elong_dir = east * cos(yaw) + north * sin(yaw);
    let elong_perp = -east * sin(yaw) + north * cos(yaw);
    let elong_var = fract(rnd * 4.13 + 0.21);
    let elong_major = 1.12 + 0.16 * elong_var;
    let elong_minor = 0.90 - 0.10 * elong_var;

    if (ring >= 2u) {
        let top_ang = yaw + rnd * TAU;
        let top_r = radius_m * (0.04 + 0.10 * fract(rnd * 9.37 + 0.13));
        // Gently domed broad top (0.66..0.82 * height_m), never a sharp crystal spike.
        let top_y = height_m * (0.66 + 0.16 * fract(rnd * 5.71 + 0.29));
        let off = (east * cos(top_ang) + north * sin(top_ang)) * top_r + up * top_y;
        let norm_h = top_y / max(height_m * 0.74, 0.01);
        return vec4<f32>(off, norm_h);
    }

    let s = side % 6u;
    let sf = f32(s);
    let rf = f32(ring);
    let h_a = fract(rnd * (7.31 + sf * 2.17 + rf * 5.43) + sf * 0.19 + rf * 0.37);
    let h_b = fract(rnd * (11.13 + sf * 3.71 + rf * 4.19) + sf * 0.41 + rf * 0.11);
    let h_c = fract(rnd * (5.89 + sf * 4.23 + rf * 3.11) + sf * 0.29 + rf * 0.53);

    let twist = select(0.0, 0.26, ring == 1u);
    let ang = yaw + (sf + twist) * (TAU / 6.0) + (h_a - 0.5) * 0.26;
    // Ring 0: broad buried footprint (0.94..1.18 * radius_m).
    // Ring 1: wide organic shoulder (0.72..0.90 * radius_m).
    let r_base = select(0.94 + 0.24 * h_b, 0.72 + 0.18 * h_b, ring == 1u) * radius_m;
    let raw_dir = east * cos(ang) + north * sin(ang);
    let horiz = elong_dir * (dot(raw_dir, elong_dir) * r_base * elong_major)
        + elong_perp * (dot(raw_dir, elong_perp) * r_base * elong_minor);
    // Base ring deeply embedded (-0.42 * height_m); shoulder ring at 0.46..0.62 * height_m.
    let y = select(-0.42 * height_m, height_m * (0.46 + 0.16 * h_c), ring == 1u);
    let norm_h = y / max(height_m * 0.74, 0.01);
    return vec4<f32>(horiz + up * y, norm_h);
}

const GROUND_COVER_INNER_M: f32 = 105.0;
const GROUND_COVER_OUTER_M: f32 = 175.0;

// 5 arched slender 3-segment curved blades per tuft * 15 verts (5 triangles) = 75 vertices.
// Archetype `kind = 4` (UnderstoryShrub) uses 5 arched leafy shrub fronds (75 verts).
// Archetype `kind = 5` (AlpineBoulder) uses an 18-triangle (54-vert) half-buried weathered
// boulder mesh, clamping remaining vertices `54..75` to degenerate triangles.
fn build_ground_cover_vs(vid: u32, inst: GroundCoverInstance) -> CoverVsOut {
    let kind = inst.params.w;
    let is_boulder = kind > 4.5;
    let is_shrub = kind > 3.5 && kind < 4.5;
    let is_reed = kind > 2.5 && kind < 3.5;
    let is_wheat = kind > 1.5 && kind < 2.5;

    let root = inst.origin_height.xyz;
    let cam_dist = length(root);
    let up = normalize(inst.up_width.xyz);
    let rnd = inst.params.x;

    // Per-tuft smooth jittered radial distance fade with organic world-space contour
    // wave so grass feathers smoothly into terrain with zero straight cell-edge cutoff.
    // Furthest jittered tuft fades to 0.0 at <= 199 m (grass) / <= 215 m (boulders),
    // staying well inside GROUND_COVER_OUTER_M (235 m) so cells never pop out early.
    let root_world = root + g.material_origin.xyz;
    let spatial_wave = sin(root_world.x * 0.052 + root_world.z * 0.041)
        * cos(root_world.y * 0.047 - root_world.x * 0.035);
    let jitter_m = (rnd - 0.5) * 26.0 + spatial_wave * 10.0;
    let fade_start = select(88.0, 110.0, is_boulder);
    let fade_end = select(176.0, 192.0, is_boulder);
    let radial_fade = 1.0 - smoothstep(fade_start, fade_end, cam_dist + jitter_m);
    // Smooth cell-LOD scale transition in VS keeps `fs_ground_cover` 100% discard-free
    // for full hardware Early-Z across all grass, shrub, and boulder fragments.
    let cell_scale = clamp(abs(inst.params.z), 0.0, 1.0);
    let scale_fade = clamp(inst.params.y * radial_fade * cell_scale, 0.0, 1.0);
    let h_m = inst.origin_height.w * scale_fade;

    // Local orthonormal tangent frame from globe `up`.
    let pole = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
    let east = normalize(cross(pole, up));
    let north = cross(up, east);

    if (is_boulder) {
        var out: CoverVsOut;
        if (vid >= 54u || scale_fade <= 0.005) {
            out.clip = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            out.world_pos = root - up * 2.0;
            out.normal = up;
            out.color = inst.color_yaw.rgb;
            out.blade_info = vec4<f32>(0.0, 0.0, inst.params.z, kind);
            out.extra = vec2<f32>(0.0, rnd);
            return out;
        }
        let tri_idx = vid / 3u;
        let corner = vid % 3u;
        let radius_m = inst.up_width.w * 0.5 * scale_fade;
        let yaw = inst.color_yaw.w;

        var v0: vec4<f32>;
        var v1: vec4<f32>;
        var v2: vec4<f32>;
        if (tri_idx < 6u) {
            let k = tri_idx;
            v0 = boulder_ring_point(1u, k, radius_m, h_m, yaw, rnd, east, north, up);
            v1 = boulder_ring_point(1u, k + 1u, radius_m, h_m, yaw, rnd, east, north, up);
            v2 = boulder_ring_point(2u, 0u, radius_m, h_m, yaw, rnd, east, north, up);
        } else if (tri_idx < 12u) {
            let k = tri_idx - 6u;
            v0 = boulder_ring_point(0u, k, radius_m, h_m, yaw, rnd, east, north, up);
            v1 = boulder_ring_point(0u, k + 1u, radius_m, h_m, yaw, rnd, east, north, up);
            v2 = boulder_ring_point(1u, k + 1u, radius_m, h_m, yaw, rnd, east, north, up);
        } else {
            let k = tri_idx - 12u;
            v0 = boulder_ring_point(0u, k, radius_m, h_m, yaw, rnd, east, north, up);
            v1 = boulder_ring_point(1u, k + 1u, radius_m, h_m, yaw, rnd, east, north, up);
            v2 = boulder_ring_point(1u, k, radius_m, h_m, yaw, rnd, east, north, up);
        }

        let center_ref = up * (-0.15 * h_m);
        let tri_mid = (v0.xyz + v1.xyz + v2.xyz) * (1.0 / 3.0);
        var facet_n = cross(v1.xyz - v0.xyz, v2.xyz - v0.xyz);
        if (dot(facet_n, tri_mid - center_ref) < 0.0) {
            facet_n = -facet_n;
        }
        let facet_dir = select(up, normalize(facet_n), dot(facet_n, facet_n) > 1e-8);

        var chosen = v0;
        if (corner == 1u) {
            chosen = v1;
        } else if (corner == 2u) {
            chosen = v2;
        }

        // Smooth organic vertex normal: 65% continuous outward ellipsoid/dome normal
        // blended with 35% subtle rock-facet normal for weathered natural stones.
        let vert_y = dot(chosen.xyz, up);
        let vert_h = chosen.xyz - up * vert_y;
        let inv_r2 = 1.0 / max(radius_m * radius_m, 1e-4);
        let dome_h = max(h_m * 0.76, 0.01);
        let inv_h2 = 1.0 / (dome_h * dome_h);
        let smooth_up_term = max(vert_y + h_m * 0.34, 0.04 * h_m) * inv_h2;
        let raw_smooth = vert_h * inv_r2 + up * smooth_up_term;
        let smooth_n = select(up, normalize(raw_smooth), dot(raw_smooth, raw_smooth) > 1e-8);
        let n = normalize(smooth_n * 0.65 + facet_dir * 0.35);

        // Smooth distance sink embeds boulders seamlessly into the ground at outer range.
        let sink = (1.0 - scale_fade) * inst.origin_height.w * 0.45;
        let world_pos = root - up * sink + chosen.xyz;
        let facet_rnd = fract(rnd * 13.7 + f32(tri_idx) * 0.371);

        out.clip = g.view_proj * vec4<f32>(world_pos, 1.0);
        out.world_pos = world_pos;
        out.normal = n;
        out.color = inst.color_yaw.rgb;
        out.blade_info = vec4<f32>(chosen.w, facet_rnd, inst.params.z, kind);
        out.extra = vec2<f32>(0.0, rnd);
        return out;
    }

    if (scale_fade <= 0.005) {
        var out: CoverVsOut;
        out.clip = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.world_pos = root - up * 2.0;
        out.normal = up;
        out.color = inst.color_yaw.rgb;
        out.blade_info = vec4<f32>(0.0, 0.0, inst.params.z, kind);
        out.extra = vec2<f32>(0.0, rnd);
        return out;
    }

    let blade_idx = vid / 15u;
    let local_v = vid % 15u;
    // Fan 5 blades/boughs around 72-degree headings + organic per-blade jitter.
    let bf = f32(blade_idx);
    let b_rnd_a = fract(rnd * (3.73 + bf * 1.91) + bf * 0.27);
    let b_rnd_b = fract(rnd * (6.17 + bf * 2.43) + bf * 0.41);
    let blade_rnd = fract(rnd * 17.31 + bf * 0.61803399 + b_rnd_b * 0.37);
    // ~15% of freshwater marsh/riverbank reed blades carry a plump dark-brown cattail
    // seed head at t = 0.76..0.94 with zero extra vertices; never on pale sandy coastal grass.
    let has_cattail = is_reed && blade_rnd > 0.85 && inst.color_yaw.b < 0.055;
    let t_upper = select(0.72, 0.76, has_cattail);
    let w_base = select(select(select(0.88, 0.54, is_wheat), 0.38, is_shrub), 0.56, has_cattail);
    let w_mid = select(select(select(0.66, 0.50, is_wheat), 0.96, is_shrub), 0.48, has_cattail);
    let w_upper = select(select(select(0.32, 1.36, is_wheat), 0.74, is_shrub), 1.95, has_cattail);

    var across = 0.0;
    var t = 0.0;
    var width_frac = 1.0;
    switch local_v {
        // Seg 0: BL0(-1, 0), BR0(+1, 0), MR1(+1, 0.36), BL0, MR1, ML1(-1, 0.36)
        case 0u, 3u: {
            across = -1.0; t = 0.0; width_frac = w_base;
        }
        case 1u: {
            across = 1.0; t = 0.0; width_frac = w_base;
        }
        case 2u, 4u: {
            across = 1.0; t = 0.36; width_frac = w_mid;
        }
        case 5u: {
            across = -1.0; t = 0.36; width_frac = w_mid;
        }
        // Seg 1: ML1(-1, 0.36), MR1(+1, 0.36), UR2(+1, t_upper), ML1, UR2, UL2(-1, t_upper)
        case 6u, 9u: {
            across = -1.0; t = 0.36; width_frac = w_mid;
        }
        case 7u: {
            across = 1.0; t = 0.36; width_frac = w_mid;
        }
        case 8u, 10u: {
            across = 1.0; t = t_upper; width_frac = w_upper;
        }
        case 11u: {
            across = -1.0; t = t_upper; width_frac = w_upper;
        }
        // Seg 2: UL2(-1, t_upper), UR2(+1, t_upper), TIP(0, 1.00)
        case 12u: {
            across = -1.0; t = t_upper; width_frac = w_upper;
        }
        case 13u: {
            across = 1.0; t = t_upper; width_frac = w_upper;
        }
        default: { across = 0.0; t = 1.0; width_frac = 0.0; }
    }

    // Pixel-floor widening keeps slender 2-4 cm blades anti-aliased without shimmer,
    // while shrinking cleanly to 0 across the jittered radial fade band.
    let raw_width = select(inst.up_width.w, inst.up_width.w * 0.16, is_shrub);
    let base_half_w = raw_width * scale_fade;
    let half_w = max(base_half_w, cam_dist * 0.0014 * scale_fade);

    let angle = inst.color_yaw.w + bf * (TAU * 0.2) + (b_rnd_a - 0.5) * 0.56;
    let ca = cos(angle);
    let sa = sin(angle);
    let out_dir = east * ca + north * sa;
    let side_dir = -east * sa + north * ca;

    // Archetype silhouette shaping:
    // 0 = MeadowGrass (slender outward arch)
    // 1 = ShadeFern (wider graceful splay)
    // 2 = StandingWheat (upright golden stalk with nodding ear at t = 0.72..1.0)
    // 3 = ShorelineReed (tall upright reed)
    // 4 = UnderstoryShrub (organic arching leafy bracken/bush cluster)
    let base_droop = select(
        select(
            select(0.50, 0.66, kind > 0.5 && kind < 1.5),
            select(0.26, 0.18, kind > 2.5),
            kind > 1.5,
        ),
        0.72,
        is_shrub,
    );
    let droop = base_droop * select(0.86 + 0.28 * b_rnd_a, 0.74 + 0.48 * b_rnd_a, is_shrub);
    let blade_h = h_m * select(0.76 + 0.44 * b_rnd_b, 0.68 + 0.48 * b_rnd_b, is_shrub);
    let clump_radius = select(
        select(0.13, 0.11, is_wheat),
        inst.up_width.w * 0.15,
        is_shrub,
    ) * (0.45 + 0.55 * b_rnd_a) * scale_fade;

    // Standing wheat nods slightly forward at the heavy golden ear (t > 0.68).
    let ear_nod = select(0.0, max(t - 0.65, 0.0) * max(t - 0.65, 0.0) * 1.65 * blade_h, is_wheat);
    let bend = t * t * blade_h * droop + ear_nod;
    let vertical = (t - t * t * droop * select(0.22, 0.34, is_shrub)
        - select(0.0, ear_nod * 0.32 / max(blade_h, 0.01), is_wheat)) * blade_h;

    // Wind sway along g.wind.xy proportional to t^2 (woody shrubs sway far less).
    let wind_speed = length(g.wind.xy) + g.wind.w * 0.35;
    let wind_dir = select(
        east,
        normalize(east * g.wind.x + north * g.wind.y),
        length(g.wind.xy) > 0.05,
    );
    let sway_mul = select(1.0, 0.28, is_shrub);
    let gust = sin(g.temporal.w * 2.1 + dot(root.xz, vec2<f32>(0.16, 0.13)) + rnd * TAU + bf * 0.45)
        * min(wind_speed * 0.032, 0.24) * sway_mul * (t * t) * blade_h;

    // Sink root slightly below terrain (deepening gently as scale_fade -> 0 so tufts
    // recede invisibly into the ground surface).
    let sink = select(0.032, 0.075, is_shrub) + (1.0 - scale_fade) * select(0.068, 0.16, is_shrub);
    let world_pos = root - up * sink
        + out_dir * (clump_radius + bend)
        + side_dir * (across * half_w * width_frac)
        + up * vertical
        + wind_dir * gust;

    // Soft upward-biased blade normal for volumetric grazing light.
    let n = normalize(mix(up, out_dir * 0.58 + up * 0.81, 0.38 + 0.32 * t));

    var out: CoverVsOut;
    out.clip = g.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = n;
    out.color = inst.color_yaw.rgb;
    out.blade_info = vec4<f32>(t, across, inst.params.z, kind);
    out.extra = vec2<f32>(blade_rnd, rnd);
    return out;
}

@vertex
fn vs_ground_cover(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> CoverVsOut {
    return build_ground_cover_vs(vid, tufts[iid]);
}

@vertex
fn vs_ground_cover_indirect(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> CoverVsOut {
    let vref = visible_cover_refs[iid];
    let rec = cover_arena[vref.record_idx];
    let cell = active_cover_cells[vref.cell_idx];
    let root = cell.cell_center_rel_fade.xyz + rec.local_pos_height.xyz;
    let dist = length(root);
    let t_fade = clamp(
        (GROUND_COVER_OUTER_M - dist) / (GROUND_COVER_OUTER_M - GROUND_COVER_INNER_M),
        0.0,
        1.0,
    );
    let scale_fade = t_fade * t_fade * (3.0 - 2.0 * t_fade);

    var inst: GroundCoverInstance;
    inst.origin_height = vec4<f32>(root, rec.local_pos_height.w);
    inst.up_width = rec.up_width;
    inst.color_yaw = rec.color_yaw;
    inst.params = vec4<f32>(
        rec.rnd_kind_pad.x,
        scale_fade,
        cell.cell_center_rel_fade.w,
        rec.rnd_kind_pad.y,
    );
    return build_ground_cover_vs(vid, inst);
}

// Pure-FMA vectorized 4-corner 2D value noise (zero integer hash chains or sin/cos SFU ops).
fn fast_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let px = fract(vec4<f32>(i.x, i.x + 1.0, i.x, i.x + 1.0) * 0.1031 + 0.13);
    let py = fract(vec4<f32>(i.y, i.y, i.y + 1.0, i.y + 1.0) * 0.11369 + 0.27);
    let pz = fract(vec4<f32>(i.x, i.x + 1.0, i.x, i.x + 1.0) * 0.13787 + 0.41);
    let d = px * (py + 33.33) + py * (pz + 33.33) + pz * (px + 33.33);
    let h = fract((px + py + d * 2.0) * (pz + d));
    let nx = mix(h.xz, h.yw, u.x);
    return mix(nx.x, nx.y, u.y);
}

fn fast_noise_xy(p: vec3<f32>) -> f32 {
    return fast_noise2(p.xy + p.z * vec2<f32>(0.731, -0.527));
}

fn fast_noise_yz(p: vec3<f32>) -> f32 {
    return fast_noise2(p.yz + p.x * vec2<f32>(-0.433, 0.603));
}

fn fast_noise_zx(p: vec3<f32>) -> f32 {
    return fast_noise2(p.zx + p.y * vec2<f32>(0.483, -0.655));
}

fn cascade_sun_visibility(
    world_pos: vec3<f32>,
    bias_dir: vec3<f32>,
    ndl: f32,
    cascade: u32,
) -> f32 {
    var light_view_proj = sun_shadow.light_view_proj_0;
    if (cascade == 1u) {
        light_view_proj = sun_shadow.light_view_proj_1;
    }
    let texel_m = select(sun_shadow.normal_bias.x, sun_shadow.normal_bias.y, cascade == 1u);
    let inv_depth = select(sun_shadow.normal_bias.z, sun_shadow.normal_bias.w, cascade == 1u);
    let sin_slope = sqrt(max(1.0 - ndl * ndl, 0.0));
    let receiver_pos = world_pos + bias_dir * max(texel_m * (0.85 + 2.0 * sin_slope), 0.25);
    let projected = light_view_proj * vec4<f32>(receiver_pos, 1.0);
    let uv = projected.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (projected.z <= 0.0 || projected.z >= 1.0
        || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return 1.0;
    }
    let depth_bias = select(
        sun_shadow.tuning.z + sun_shadow.tuning.w * (1.0 - ndl),
        (0.30 + 0.50 * (1.0 - ndl)) * inv_depth,
        inv_depth > 0.0,
    );
    let reference = projected.z - depth_bias;
    let visibility = textureSampleCompareLevel(
        sun_shadow_tex, sun_shadow_samp, uv, i32(cascade), reference,
    );
    return mix(1.0, visibility, sun_shadow.tuning.y);
}

fn sun_visibility(world_pos: vec3<f32>, bias_dir: vec3<f32>, ndl: f32, pixel: vec2<u32>) -> f32 {
    if (sun_shadow.tuning.y <= 0.0 || ndl <= 0.0) {
        return 1.0;
    }
    let distance_m = length(world_pos);
    if (distance_m >= sun_shadow.splits.y) {
        return 1.0;
    }
    // Single-cascade stochastic IGN handoff matching shader.wgsl.
    var cascade = 1u;
    if (distance_m < sun_shadow.splits.z) {
        cascade = 0u;
    } else if (distance_m < sun_shadow.splits.x) {
        let cascade_blend = smoothstep(sun_shadow.splits.z, sun_shadow.splits.x, distance_m);
        let cascade_ign = fract(
            52.9829189 * fract(dot(vec2<f32>(pixel) + vec2<f32>(17.0, 31.0), vec2<f32>(0.06711056, 0.00583715))),
        );
        cascade = select(0u, 1u, cascade_ign < cascade_blend);
    }
    let visibility = cascade_sun_visibility(world_pos, bias_dir, ndl, cascade);
    if (distance_m >= sun_shadow.splits.w) {
        let fade = smoothstep(sun_shadow.splits.w, sun_shadow.splits.y, distance_m);
        return mix(visibility, 1.0, fade);
    }
    return visibility;
}

@fragment
fn fs_ground_cover(in: CoverVsOut) -> @location(0) vec4<f32> {
    let t = clamp(in.blade_info.x, 0.0, 1.0);
    let kind = in.blade_info.w;
    let is_boulder = kind > 4.5;
    let is_shrub = kind > 3.5 && kind < 4.5;
    let is_reed = kind > 2.5 && kind < 3.5;
    let is_wheat = kind > 1.5 && kind < 2.5;
    let up = normalize(in.world_pos - g.planet_center.xyz);
    let cam_dist = length(in.world_pos);
    // `in.world_pos` is camera-relative (root - cam_pos), so `to_cam` points upward
    // toward the camera when looking down at the ground.
    let ray_dir = normalize(in.world_pos);
    let to_cam = -ray_dir;

    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let solar_alt = dot(up, sun_dir);
    let daylight = smoothstep(-0.03, 0.12, solar_alt);
    let lunar_alt = dot(up, moon_dir);
    let moon_visibility = smoothstep(-0.01, 0.025, lunar_alt) * g.moon_dir.w;

    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w);
    let cloud_transmission = max(
        cloud_sunlight(in.world_pos, 1.0, mix(1.0, 0.38, local_overcast)),
        0.38,
    );
    let direct_color = ld.sun_color_intensity.rgb * cloud_transmission;
    // Camera-independent world-space coordinates (modulo 8192 m) for stable 3D detail.
    let p_world = in.world_pos + g.material_origin.xyz;
    let pixel = vec2<u32>(floor(in.clip.xy));
    let dry = clamp(g.weather4.x, 0.0, 1.0);
    let raw_snow = clamp(g.weather1.y, 0.0, 1.0);
    var snow_patch = 0.0;
    if (raw_snow > 0.05) {
        let drift_coarse = fast_noise_xy(p_world * 0.09);
        let drift_fine = fast_noise_yz(p_world * 0.42 + vec3<f32>(13.7, 5.3, 19.1));
        let snow_drift = drift_coarse * 0.68 + drift_fine * 0.32;
        let snow_threshold = 0.82 - raw_snow * 0.92;
        snow_patch = smoothstep(snow_threshold, snow_threshold + 0.28, snow_drift)
            * smoothstep(0.05, 0.35, raw_snow);
    }

    if (is_boulder) {
        // Half-buried weathered natural boulder: smooth-faceted stone normals,
        // 3D world-space mineral grain, dark hairline crevices, warm quartz/limestone
        // speckle, lush moss/lichen top capping, and soft ground-contact darkening.
        let n = normalize(in.normal);
        let hemi = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
        let sky_fill = mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, hemi)
            + vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;
        let warm_bounce = ld.bounce_color.rgb * 0.55 * (1.0 - hemi * 0.5) * daylight;
        let ambient = sky_fill + warm_bounce;

        let detail_fade = 1.0 - smoothstep(28.0, 75.0, cam_dist);
        // Orthogonal skewed 2D pure-FMA noise octaves preserve 3D continuity across
        // every globe orientation at a fraction of 8-corner 3D lattice hash ALU cost.
        let n_broad = fast_noise_xy(p_world * 1.65);
        let n_mid = fast_noise_yz(p_world * 4.0 + vec3<f32>(7.1, 11.3, 3.7));
        var grain_hi = 0.5;
        var crevice = 0.0;
        var speck = 0.0;
        if (detail_fade > 0.005) {
            let warp_v = vec3<f32>(n_broad, n_mid, fract(n_broad * 3.17 + n_mid * 1.73));
            let ridge = abs(fast_noise_zx(p_world * 2.9 + warp_v * 0.65) * 2.0 - 1.0);
            crevice = (1.0 - smoothstep(0.0, 0.14, ridge)) * detail_fade;

            let n_fine = fast_noise_xy(p_world * 14.5 + vec3<f32>(3.1, 6.7, 1.9));
            grain_hi = n_fine;
            speck = smoothstep(0.74, 0.93, n_fine) * detail_fade;
        }
        let mineral_grain = n_mid * 0.62 + grain_hi * 0.38;

        // Subtle mineral warmth/coolness variation + gentle facet tone.
        let facet_var = 0.94 + 0.12 * in.blade_info.y;
        let warm_cool = mix(vec3<f32>(0.94, 0.96, 1.02), vec3<f32>(1.06, 1.01, 0.94), n_mid);
        var rock_albedo = in.color * facet_var * mix(
            vec3<f32>(1.0),
            warm_cool * (0.82 + 0.34 * mineral_grain),
            detail_fade,
        );
        rock_albedo *= 1.0 - crevice * 0.38;
        rock_albedo = mix(rock_albedo, vec3<f32>(0.42, 0.39, 0.34), speck * 0.34);

        // Lush organic moss & weathered alpine lichen capping on upward-facing tops.
        let moss_noise = n_broad * 0.65 + n_mid * 0.35;
        let top_up = smoothstep(0.44, 0.80, dot(n, up)) * smoothstep(0.24, 0.78, t);
        let moss_mask = top_up * smoothstep(0.32, 0.66, moss_noise) * (1.0 - dry * 0.65);
        let moss_col = mix(
            vec3<f32>(0.052, 0.092, 0.030),
            vec3<f32>(0.118, 0.148, 0.048),
            grain_hi,
        );
        let lichen_noise = clamp(n_mid * 0.72 + (1.0 - n_broad) * 0.28, 0.0, 1.0);
        let lichen_mask = smoothstep(0.36, 0.74, dot(n, up)) * smoothstep(0.18, 0.65, t)
            * smoothstep(0.58, 0.84, lichen_noise) * (1.0 - moss_mask * 0.75);
        let lichen_col = vec3<f32>(0.175, 0.185, 0.120);
        rock_albedo = mix(rock_albedo, lichen_col, lichen_mask * 0.50);
        rock_albedo = mix(rock_albedo, moss_col, moss_mask * 0.72);

        // Subtle earthy soil-contact collar right where the half-buried stone meets turf.
        let soil_collar = smoothstep(0.20, 0.0, t);
        rock_albedo = mix(rock_albedo, rock_albedo * vec3<f32>(0.76, 0.74, 0.66), soil_collar * 0.45);

        // Rich soft ground-contact darkening right at the soil line (`t = 0`).
        let base_ao = mix(0.46, 1.0, smoothstep(0.0, 0.42, t));
        let ndl = max(dot(n, sun_dir), 0.0);
        let key_visibility = sun_visibility(in.world_pos, n, ndl, pixel);
        let base_sun = direct_color * ndl * daylight * key_visibility;
        let base_moon = vec3<f32>(0.04, 0.065, 0.13) * max(dot(n, moon_dir), 0.0) * moon_visibility;

        // Restrained matte granite specular with micro-quartz sparkle, damped under moss & crevices.
        let half_v = normalize(sun_dir + to_cam);
        let spec_mask = (1.0 - moss_mask * 0.85) * (1.0 - crevice * 0.70);
        let rock_spec = pow(max(dot(n, half_v), 0.0), 20.0) * (0.036 + 0.045 * speck)
            * spec_mask * direct_color * daylight * key_visibility;
        var lit = rock_albedo * (ambient + base_sun + base_moon) * base_ao + rock_spec;

        // Drift-modulated snow cap on upward-facing boulder tops in winter weather.
        let boulder_snow = snow_patch * smoothstep(0.46, 0.78, dot(n, up)) * smoothstep(0.18, 0.65, t);
        lit = mix(lit, vec3<f32>(0.78, 0.83, 0.90) * (ambient + base_sun * 0.82), boulder_snow * 0.86);
        return vec4<f32>(apply_aerial_perspective(lit, in.world_pos, 0.0), 1.0);
    }

    // 5-Part Seamless Terrain Melt: kills every visible distance or steep-angle ring.
    let dist_melt = smoothstep(32.0, 145.0, cam_dist);
    let look_down_melt = smoothstep(0.14, 0.48, max(dot(to_cam, up), 0.0))
        * smoothstep(18.0, 52.0, cam_dist);
    let melt = clamp(max(dist_melt, look_down_melt * 0.85), 0.0, 1.0);

    // Part 1: Melt normal smoothly to terrain `up`.
    let n = normalize(mix(normalize(in.normal), up, melt));

    let hemi = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
    let sky_fill = mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, hemi)
        + vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;
    let warm_bounce = ld.bounce_color.rgb * 0.65 * (1.0 - hemi * 0.5) * daylight;
    let ambient = sky_fill + warm_bounce;

    // Part 2: Terrain-anchored botanical gradient (muted filmic warmth, zero neon tips).
    let terrain_rgb = in.color;
    var tip_tint = vec3<f32>(1.14, 1.10, 0.82); // MeadowGrass
    if (is_shrub) {
        // UnderstoryShrub: soft sunlit olive-emerald leaf crown.
        tip_tint = vec3<f32>(1.00, 1.10, 0.74);
    } else if (kind > 2.5) {
        // ShorelineReed / Everglades sawgrass: warm sunlit golden-straw tips.
        tip_tint = vec3<f32>(1.36, 1.24, 0.72);
    } else if (is_wheat) {
        // StandingWheat: golden honey-wheat stalk & warm nodding ear.
        tip_tint = vec3<f32>(1.22, 1.06, 0.72);
    } else if (kind > 0.5) {
        // ShadeFern: deep mossy forest undergrowth.
        tip_tint = vec3<f32>(1.04, 1.06, 0.78);
    }

    // Softened natural grounding: Root 0.64x (0.54x shrub interior) -> Mid 0.98x -> Tip tint
    // so meadow bases sit harmoniously in sunlit green turf instead of muddy grey-brown.
    let root_mul = select(0.64, 0.54, is_shrub);
    let mid_mul = select(0.98, 0.92, is_shrub);
    let low_band = mix(terrain_rgb * root_mul, terrain_rgb * mid_mul, smoothstep(0.0, 0.50, t));
    var blade_albedo = mix(low_band, terrain_rgb * tip_tint, smoothstep(0.44, 1.0, t));
    var cattail_head = 0.0;
    if (is_reed) {
        // Deep emerald-olive marsh base transitioning into sunlit golden-straw sawgrass tips.
        let sawgrass_base = mix(terrain_rgb * vec3<f32>(0.58, 0.72, 0.48), vec3<f32>(0.028, 0.056, 0.018), 0.35);
        let sawgrass_tip = mix(terrain_rgb * tip_tint, vec3<f32>(0.32, 0.34, 0.11), 0.52);
        let reed_grad = mix(
            mix(sawgrass_base, blade_albedo, smoothstep(0.0, 0.42, t)),
            sawgrass_tip,
            smoothstep(0.42, 1.0, t),
        );
        blade_albedo = reed_grad;
    }
    if (is_wheat) {
        // Subtle sunlit golden warmth on the plump nodding ear (t = 0.72..1.0).
        let ear_w = smoothstep(0.68, 0.88, t);
        blade_albedo = mix(blade_albedo, blade_albedo * vec3<f32>(1.08, 1.02, 0.86), ear_w * 0.65);
    } else if (is_reed && in.extra.x > 0.85 && in.color.b < 0.055) {
        // Plump dark velvety chocolate-brown cattail/reed head on ~15% of freshwater reeds (t = 0.76..0.94).
        cattail_head = smoothstep(0.74, 0.78, t) * (1.0 - smoothstep(0.92, 0.96, t));
        let cyl_shade = 0.62 + 0.38 * sqrt(max(1.0 - in.blade_info.y * in.blade_info.y, 0.0));
        let cattail_col = vec3<f32>(0.092, 0.042, 0.017) * cyl_shade;
        blade_albedo = mix(blade_albedo, cattail_col, cattail_head * 0.94);
    }

    // Subtle seasonal dryness / autumn straw shift (also fades cleanly with melt).
    let phase = g.surface.x;
    let autumn = smoothstep(0.58, 0.74, phase) * (1.0 - smoothstep(0.86, 0.96, phase));

    // Sparse delicate natural alpine/meadow wildflower tips strictly on ~6% of lush
    // sunlit summer MeadowGrass tips at close range, fading cleanly with `melt`.
    if (kind < 0.5 && in.extra.x > 0.94) {
        let lush_meadow = smoothstep(0.010, 0.040, terrain_rgb.g - terrain_rgb.b)
            * smoothstep(0.0, 0.016, terrain_rgb.g - terrain_rgb.r * 0.82);
        let summer_gate = (1.0 - autumn) * (1.0 - smoothstep(0.35, 0.75, dry))
            * (1.0 - smoothstep(0.28, 0.62, raw_snow)) * (1.0 - snow_patch);
        let close_gate = (1.0 - melt) * (1.0 - smoothstep(14.0, 42.0, cam_dist));
        let tip_petal = smoothstep(0.76, 0.94, t);
        let flower_w = lush_meadow * summer_gate * close_gate * tip_petal;
        if (flower_w > 0.001) {
            let species = fract((in.extra.x - 0.94) * 16.6667);
            var flower_col = vec3<f32>(0.58, 0.44, 0.08); // soft warm buttercup-gold
            if (species > 0.80) {
                flower_col = vec3<f32>(0.18, 0.24, 0.52); // subtle alpine blue-violet
            } else if (species > 0.45) {
                flower_col = vec3<f32>(0.64, 0.62, 0.54); // pale clover-white
            }
            blade_albedo = mix(blade_albedo, flower_col, flower_w * 0.82);
        }
    }

    // Part 3: Melt albedo directly into exact underlying `terrain_rgb`.
    var albedo = mix(blade_albedo, terrain_rgb, melt * 0.95);
    albedo = mix(
        albedo,
        vec3<f32>(0.22, 0.16, 0.062),
        clamp(autumn * 0.24 + dry * 0.24, 0.0, 0.42) * t * (1.0 - melt * 0.85),
    );

    // Part 4: Softened root AO melting smoothly to 1.0 in mid-field.
    let close_root_ao = mix(select(0.68, 0.58, is_shrub), 1.04, smoothstep(0.0, 0.84, t));
    let root_ao = mix(close_root_ao, 1.0, melt);

    let ndl = max(dot(n, sun_dir), 0.0);
    let key_visibility = sun_visibility(in.world_pos, up, ndl, pixel);
    let base_sun = direct_color * (ndl * 0.82 + 0.18 * daylight) * daylight * key_visibility;
    let base_moon = vec3<f32>(0.04, 0.065, 0.13) * max(dot(n, moon_dir), 0.0) * moon_visibility;
    var lit = albedo * (ambient + base_sun + base_moon) * root_ao;

    // Part 5: Sunlit golden-green backlit grass SSS, melting cleanly to 0 in mid/far field.
    let thin_weight = (1.0 - melt * 0.92) * select(1.0, 0.62, is_shrub) * (1.0 - cattail_head * 0.85);
    let through = pow(max(dot(ray_dir, sun_dir), 0.0), 2.6) * daylight;
    let side_sss = pow(1.0 - abs(dot(n, to_cam)), 1.6) * max(dot(up, sun_dir), 0.0) * daylight;
    let back_wrap = clamp(-0.65 * dot(n, sun_dir) + 0.35, 0.0, 1.0) * daylight;
    let sss_tint = mix(vec3<f32>(1.28, 1.32, 0.42), vec3<f32>(1.42, 1.24, 0.40), t);
    let transmit = albedo * sss_tint * (0.24 + 0.76 * t) * 0.38 * thin_weight;
    lit += direct_color * transmit * (through * 1.15 + back_wrap * 0.28 + side_sss * 0.22)
        * key_visibility;

    // Drift-modulated winter snow dusting so light snow (weather1.y ~ 0.20) collects
    // in natural wind-blown patches instead of turning all grass blades uniformly grey-white.
    let snow = snow_patch * smoothstep(0.32, 0.84, t);
    lit = mix(lit, vec3<f32>(0.78, 0.83, 0.90) * (ambient + base_sun * 0.78), snow * 0.78);

    return vec4<f32>(apply_aerial_perspective(lit, in.world_pos, 0.0), 1.0);
}

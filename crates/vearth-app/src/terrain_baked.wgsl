// Ultra-slim terrain shader consuming GPU-baked `64x64` tiles from the
// resident virtual terrain material atlas (`terrain_atlas.rs`).
//
// Assembled with `lookdev_uniform.wgsl`, `sky_environment_common.wgsl`,
// `sky_environment_sample.wgsl`, `aerial_perspective.wgsl`,
// `aerial_lut_sample.wgsl`, `cloud_shadow_common.wgsl`, and
// `cloud_shadow_sample.wgsl` — zero `terrain_material.wgsl` ALU.
//
// Uses the exact same pipeline layout as `common_surfaces`:
// `@group(0)` globals, `@group(1)` chunks, `@group(2)` atlas (+ bindings 8..9),
// `@group(3)` sun shadows.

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

struct TerrainU {
    model: mat4x4<f32>,
    bx: vec4<f32>,
    by: vec4<f32>, // w = baked atlas slot index (0..4095) as f32
    bz: vec4<f32>,
    fade: vec4<f32>, // z = signed Y cofactor magnitude, w = sample_pitch_m
};

struct SunShadow {
    light_view_proj_0: mat4x4<f32>,
    light_view_proj_1: mat4x4<f32>,
    splits: vec4<f32>,
    tuning: vec4<f32>,
    normal_bias: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> chunks: array<TerrainU>;
@group(2) @binding(3) var landscape_noise_tex: texture_2d<f32>;
@group(2) @binding(6) var landscape_slope_tex: texture_2d<f32>;
@group(2) @binding(7) var smooth_samp: sampler;
@group(2) @binding(8) var terrain_bake_albedo_tex: texture_2d_array<f32>;
@group(2) @binding(9) var terrain_bake_normal_tex: texture_2d_array<f32>;
@group(3) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(3) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(3) @binding(2) var<uniform> sun_shadow: SunShadow;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) face_ao: u32,
    @location(2) rgba: vec4<u32>,
};

struct PackedVsIn {
    @location(0) pos_xy: u32,
    @location(1) pos_z_face: u32,
    @location(2) rgba: vec4<u32>,
};

struct BakedVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) base_normal: vec3<f32>,
    @location(2) vertex_color: vec3<f32>,
    @location(3) local_uv: vec2<f32>,
    @location(4) params: vec3<f32>, // x = ao, y = sample_pitch_m, z = snow_weight
    @location(5) @interpolate(flat) slot: u32,
};

const TERRAIN_SLOPE_LEVELS: array<f32, 8> = array<f32, 8>(
    0.0, 0.125, 0.25, 0.4, 0.6, 0.9, 1.3, 2.0,
);

fn srgb_ch_to_linear(u: u32) -> f32 {
    let s = f32(u) * (1.0 / 255.0);
    return select(pow((s + 0.055) * (1.0 / 1.055), 2.4), s * (1.0 / 12.92), s <= 0.04045);
}

fn srgb_to_linear_u8(c: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(srgb_ch_to_linear(c.r), srgb_ch_to_linear(c.g), srgb_ch_to_linear(c.b));
}

fn terrain_slope_component(nibble: u32) -> f32 {
    let signed = i32(nibble) - 7;
    let magnitude = TERRAIN_SLOPE_LEVELS[u32(abs(signed))];
    return select(magnitude, -magnitude, signed < 0);
}

fn terrain_lighting_normal(encoded: u32, model: mat4x4<f32>, geometric: vec3<f32>) -> vec3<f32> {
    if (encoded == 255u) {
        return geometric;
    }
    let slope_x = terrain_slope_component(encoded & 15u);
    let slope_z = terrain_slope_component((encoded >> 4u) & 15u);
    let tangent_x = model[0].xyz + model[1].xyz * slope_x;
    let tangent_z = model[2].xyz + model[1].xyz * slope_z;
    return normalize(cross(tangent_z, tangent_x));
}

fn world_surface_normal(
    payload: u32,
    bx: vec4<f32>,
    by: vec4<f32>,
    bz: vec4<f32>,
    y_weight: f32,
    fallback: vec3<f32>,
) -> vec3<f32> {
    if ((payload & 0x80000000u) == 0u) {
        return fallback;
    }
    let p = vec2<f32>(f32((payload >> 16u) & 127u), f32((payload >> 23u) & 127u))
        * (2.0 / 127.0) - vec2<f32>(1.0);
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(bx.xyz * (n.x * bx.w) + by.xyz * (n.y * y_weight) + bz.xyz * (n.z * bz.w));
}

fn unpack_fixed_i16(value: u32) -> f32 {
    return f32(bitcast<i32>(value << 16u) >> 16) * (1.0 / 256.0);
}

fn packed_surface_normal(in: PackedVsIn) -> bool {
    return (in.pos_z_face & 0x80000000u) != 0u;
}

fn unpack_fixed_i14(value: u32) -> f32 {
    return f32(bitcast<i32>(value << 18u) >> 18) * (1.0 / 64.0);
}

fn unpack_packed_position(in: PackedVsIn) -> vec3<f32> {
    if (packed_surface_normal(in)) {
        return vec3<f32>(
            unpack_fixed_i14(in.pos_xy),
            unpack_fixed_i14(in.pos_xy >> 14u),
            unpack_fixed_i14(in.pos_z_face),
        );
    }
    return vec3<f32>(
        unpack_fixed_i16(in.pos_xy),
        unpack_fixed_i16(in.pos_xy >> 16u),
        unpack_fixed_i16(in.pos_z_face),
    );
}

fn unpack_packed_face(in: PackedVsIn) -> u32 {
    if (packed_surface_normal(in)) {
        let normal = (in.pos_xy >> 28u)
            | (((in.pos_z_face >> 27u) & 15u) << 4u)
            | ((in.rgba.a & 63u) << 8u);
        return ((in.pos_z_face >> 14u) & 0x1fffu) | ((in.rgba.a >> 6u) << 13u)
            | (normal << 16u) | 0x80000000u;
    }
    return in.pos_z_face >> 16u;
}

fn unpack_packed_rgba(in: PackedVsIn) -> vec4<u32> {
    return vec4<u32>(in.rgba.rgb, select(in.rgba.a, 255u, packed_surface_normal(in)));
}

fn terrain_baked_vertex(
    pos: vec3<f32>,
    face_ao: u32,
    rgba: vec4<u32>,
    chunk_index: u32,
) -> BakedVsOut {
    var out: BakedVsOut;
    let c = chunks[chunk_index];
    let world = c.model * vec4<f32>(pos, 1.0);
    out.clip = g.view_proj * world;
    out.world_pos = world.xyz;

    let face = face_ao & 7u;
    var n: vec3<f32>;
    switch face {
        case 0u: { n = c.bx.xyz; }
        case 1u: { n = -c.bx.xyz; }
        case 2u: { n = c.by.xyz; }
        case 3u: { n = -c.by.xyz; }
        case 4u: { n = c.bz.xyz; }
        default: { n = -c.bz.xyz; }
    }
    n = world_surface_normal(face_ao, c.bx, c.by, c.bz, c.fade.z, n);
    if ((face_ao & 0x80000000u) == 0u) {
        n = terrain_lighting_normal(rgba.a, c.model, n);
    }
    out.base_normal = n;

    let is_blend = (face_ao & 0x80000007u) == 0x80000006u;
    let ao = select(f32((face_ao >> 3u) & 3u) / 3.0, 1.0, is_blend);
    let mat_id = (face_ao >> 5u) & 255u;
    let snow_w = select(
        select(0.0, 1.0, mat_id == 5u || mat_id == 68u),
        select(0.0, 1.0, ((face_ao >> 3u) & 3u) == 3u),
        is_blend,
    );
    out.vertex_color = srgb_to_linear_u8(rgba.rgb);
    out.local_uv = pos.xz * (1.0 / 32.0);
    out.params = vec3<f32>(ao, c.fade.w, snow_w);
    out.slot = u32(round(max(c.by.w, 0.0)));
    return out;
}

@vertex
fn vs_terrain_baked(in: VsIn, @builtin(instance_index) chunk_index: u32) -> BakedVsOut {
    return terrain_baked_vertex(in.pos, in.face_ao, in.rgba, chunk_index);
}

@vertex
fn vs_terrain_baked_packed(in: PackedVsIn, @builtin(instance_index) chunk_index: u32) -> BakedVsOut {
    return terrain_baked_vertex(
        unpack_packed_position(in),
        unpack_packed_face(in),
        unpack_packed_rgba(in),
        chunk_index,
    );
}

fn cascade_sun_visibility(
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    ndl: f32,
    cascade: u32,
    taps: u32,
    pixel: vec2<u32>,
) -> f32 {
    var light_view_proj = sun_shadow.light_view_proj_0;
    if (cascade == 1u) {
        light_view_proj = sun_shadow.light_view_proj_1;
    }
    let texel_m = select(sun_shadow.normal_bias.x, sun_shadow.normal_bias.y, cascade == 1u);
    let inv_depth = select(sun_shadow.normal_bias.z, sun_shadow.normal_bias.w, cascade == 1u);
    let sin_slope = sqrt(max(1.0 - ndl * ndl, 0.0));
    let normal_offset = min(
        texel_m * (0.55 + 1.25 * sin_slope),
        select(2.2, 5.5, cascade == 1u),
    );
    let receiver_pos = world_pos + geom_n * normal_offset;
    let projected = light_view_proj * vec4<f32>(receiver_pos, 1.0);
    let uv = projected.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (projected.z <= 0.0 || projected.z >= 1.0
        || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return 1.0;
    }
    let bias_scale = select(1.0, 1.35, cascade == 1u);
    let depth_bias = select(
        (sun_shadow.tuning.z + sun_shadow.tuning.w * (1.0 - ndl)) * bias_scale,
        (0.30 + 0.50 * (1.0 - ndl)) * inv_depth,
        inv_depth > 0.0,
    );
    let reference = projected.z - depth_bias;
    var visibility: f32;
    if (taps <= 1u) {
        visibility = textureSampleCompareLevel(
            sun_shadow_tex, sun_shadow_samp, uv, i32(cascade), reference,
        );
    } else {
        let ign = fract(52.9829189 * fract(dot(vec2<f32>(pixel), vec2<f32>(0.06711056, 0.00583715))));
        let angle = ign * 6.28318530718;
        let radius = sun_shadow.tuning.x * select(1.95, 2.85, cascade == 1u);
        let rot = vec2<f32>(0.55 * cos(angle), 0.55 * sin(angle)) * radius;
        let s0 = textureSampleCompareLevel(
            sun_shadow_tex, sun_shadow_samp, clamp(uv + rot, vec2<f32>(0.001), vec2<f32>(0.999)),
            i32(cascade), reference,
        );
        let s1 = textureSampleCompareLevel(
            sun_shadow_tex, sun_shadow_samp, clamp(uv - rot, vec2<f32>(0.001), vec2<f32>(0.999)),
            i32(cascade), reference,
        );
        visibility = (s0 + s1) * 0.5;
    }
    return mix(1.0, visibility, sun_shadow.tuning.y);
}

fn sun_visibility(world_pos: vec3<f32>, geom_n: vec3<f32>, ndl: f32, pixel: vec2<u32>) -> f32 {
    if (sun_shadow.tuning.y <= 0.0 || ndl <= 0.0) {
        return 1.0;
    }
    let distance_m = length(world_pos);
    if (distance_m >= sun_shadow.splits.y) {
        return 1.0;
    }
    let taps = select(1u, 2u, distance_m < 1800.0);
    var visibility: f32;
    if (distance_m < sun_shadow.splits.z) {
        visibility = cascade_sun_visibility(world_pos, geom_n, ndl, 0u, taps, pixel);
    } else if (distance_m < sun_shadow.splits.x) {
        let cascade_blend = smoothstep(sun_shadow.splits.z, sun_shadow.splits.x, distance_m);
        let v0 = cascade_sun_visibility(world_pos, geom_n, ndl, 0u, taps, pixel);
        let v1 = cascade_sun_visibility(world_pos, geom_n, ndl, 1u, taps, pixel);
        visibility = mix(v0, v1, cascade_blend);
    } else {
        visibility = cascade_sun_visibility(world_pos, geom_n, ndl, 1u, taps, pixel);
    }
    if (distance_m >= sun_shadow.splits.w) {
        return mix(visibility, 1.0, smoothstep(sun_shadow.splits.w, sun_shadow.splits.y, distance_m));
    }
    return visibility;
}

@fragment
fn fs_terrain_baked(in: BakedVsOut) -> @location(0) vec4<f32> {
    let layer = in.slot >> 8u;
    let tile_in_layer = in.slot & 255u;
    let tx = f32(tile_in_layer & 15u);
    let ty = f32(tile_in_layer >> 4u);
    let inner_uv = clamp(in.local_uv, vec2<f32>(0.5 / 64.0), vec2<f32>(63.5 / 64.0));
    let atlas_uv = (vec2<f32>(tx, ty) + inner_uv) * (1.0 / 16.0);

    let ar = textureSampleLevel(terrain_bake_albedo_tex, smooth_samp, atlas_uv, i32(layer), 0.0);
    let nm = textureSampleLevel(terrain_bake_normal_tex, smooth_samp, atlas_uv, i32(layer), 0.0);

    let valid = nm.a > 0.05;
    var albedo = select(in.vertex_color, ar.rgb * ar.rgb, valid);
    var roughness = select(0.93, clamp(ar.a, 0.04, 1.0), valid);
    let dn = select(vec2<f32>(0.0), nm.rg * 2.0 - vec2<f32>(1.0), valid);
    var spec_scale = select(0.06, nm.b, valid);
    let baked_ao = select(1.0, clamp(nm.a, 0.25, 1.0), valid);

    let pc = g.planet_center.xyz;
    let up = normalize(in.world_pos - pc);
    let base_normal = normalize(in.base_normal);
    let pole_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
    let east = normalize(cross(pole_ref, up));
    let north = cross(up, east);
    var n = normalize(base_normal + east * dn.x + north * dn.y);

    let sample_pitch_m = in.params.y;
    let material_detail = 1.0 - smoothstep(48.0, 512.0, sample_pitch_m);
    let local_weather_detail = material_detail;
    let cam_dist_sq = dot(in.world_pos, in.world_pos);
    let cam_dist = sqrt(cam_dist_sq);
    let material_position = in.world_pos + g.material_origin.xyz;
    let px_m = max(cam_dist * g.viewport.z * 2.0 / max(g.viewport.y, 1.0), 0.01);
    let up_dot = clamp(dot(base_normal, up), 0.0, 1.0);

    // Close-range micro-detail (< 220 m): 1 cheap isotropic noise tap keeps
    // nearby ground crisp without re-running multi-octave terrain synthesis.
    // Sheer-cliff chunks bypass the top-down XZ atlas entirely and shade via
    // live triplanar terrain_only, avoiding planar projection stretch or seams.
    if (cam_dist < 220.0 && material_detail > 0.001) {
        let close_w = (1.0 - smoothstep(120.0, 220.0, cam_dist)) * material_detail;
        let p_en = vec2<f32>(dot(material_position, east), dot(material_position, north));
        let close_lod = max(0.0, log2(px_m * (1024.0 / 3.5)));
        let micro = textureSampleLevel(landscape_noise_tex, smooth_samp, p_en * (1.0 / 3.5), close_lod);
        albedo *= 1.0 + (micro.b - 0.5) * (0.12 * close_w);
        roughness = clamp(roughness + (micro.g - 0.5) * (0.08 * close_w), 0.04, 1.0);
    }

    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let solar_alt = dot(up, sun_dir);
    let horizon = smoothstep(-0.015, 0.025, solar_alt);
    let ndl = max(dot(n, sun_dir), 0.0) * horizon;
    let base_ndl = max(dot(base_normal, sun_dir), 0.0) * horizon;
    let lunar_alt = dot(up, moon_dir);
    let moon_visibility = smoothstep(-0.01, 0.025, lunar_alt) * g.moon_dir.w;
    let ao = mix(0.62, 1.0, in.params.x) * baked_ao;

    // Unified LookDev sun irradiance + broken-cumulus cloud shadows (matches `shader.wgsl`).
    let sun_height = max(solar_alt, 0.0);
    let daylight = smoothstep(0.035, 0.32, sun_height);
    let orbital_sun = mix(vec3<f32>(2.15, 1.02, 0.42), vec3<f32>(2.26, 2.08, 1.72), daylight)
        * mix(0.68, 1.0, smoothstep(0.0, 0.20, sun_height));
    var direct_color = mix(orbital_sun, ld.sun_color_intensity.rgb, local_weather_detail);

    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w) * local_weather_detail;
    let cloud_floor = mix(0.24, 0.35, local_overcast);
    let raw_cloud = cloud_sunlight(in.world_pos, local_weather_detail, 1.0 - local_overcast);
    let broken_cloud = smoothstep(0.08, 0.94, raw_cloud);
    let shaped_cloud = mix(
        broken_cloud * pow(max(broken_cloud, 1e-5), 0.35),
        raw_cloud,
        local_overcast,
    );
    let cloud_transmission = mix(cloud_floor, 1.0, shaped_cloud);
    let cloud_cool_tint = mix(
        vec3<f32>(0.76, 0.89, 1.12),
        vec3<f32>(1.0),
        smoothstep(0.24, 0.88, cloud_transmission),
    );
    direct_color *= cloud_transmission * cloud_cool_tint;

    // Hemisphere sky ambient + warm terrain bounce (matches `shader.wgsl`).
    let day_fill = smoothstep(-0.10, 0.16, solar_alt);
    let twilight = smoothstep(-0.22, -0.015, solar_alt)
        * (1.0 - smoothstep(0.06, 0.28, solar_alt));
    let orbital_ambient = mix(vec3<f32>(0.020, 0.028, 0.058), g.ambient.rgb, day_fill)
        + twilight * vec3<f32>(0.022, 0.012, 0.044);
    let sky_up = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
    let lookdev_hemi = mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, sky_up);
    var ambient = mix(orbital_ambient, lookdev_hemi, local_weather_detail);
    ambient += vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;
    let bf = clamp(dot(n, -sun_dir) * 0.5 + 0.5, 0.0, 1.0);
    let warm_bounce = ld.bounce_color.rgb * (0.65 + 0.55 * (bf * bf))
        * (1.0 - sky_up * 0.45) * horizon
        * (1.0 - smoothstep(220.0, 1400.0, sample_pitch_m));
    ambient += warm_bounce;

    let raw_gn = cross(dpdx(in.world_pos), dpdy(in.world_pos));
    let gn_len2 = dot(raw_gn, raw_gn);
    var geom_n = base_normal;
    if (gn_len2 > 1e-10) {
        geom_n = raw_gn * inverseSqrt(gn_len2);
        if (dot(geom_n, base_normal) < 0.0) {
            geom_n = -geom_n;
        }
    }
    let shadow_ndl = max(dot(geom_n, sun_dir), 0.0) * horizon;
    let key_visibility = sun_visibility(in.world_pos, geom_n, shadow_ndl, vec2<u32>(in.clip.xy));
    let base_sun = direct_color * ndl * key_visibility;
    let base_moon = vec3<f32>(0.070, 0.100, 0.180)
        * max(dot(base_normal, moon_dir), 0.0) * moon_visibility;

    // Dynamic runtime snow cover (matches `shader.wgsl` drifted snow patches).
    let weather_coverage = clamp(1.0 - in.params.z, 0.0, 1.0);
    var runtime_snow = 0.0;
    var snow_n = n;
    if (g.weather1.y > 0.001 && local_weather_detail > 0.001) {
        let snow_normal_up = dot(n, up) * 0.62 + up_dot * 0.38;
        let snow_slope = smoothstep(0.62, 0.86, snow_normal_up);
        let drift_budget = g.weather1.y * local_weather_detail * weather_coverage * snow_slope;
        if (drift_budget > 0.001) {
            let snow_p = vec2<f32>(dot(material_position, east), dot(material_position, north));
            let snow_rot = vec2<f32>(
                snow_p.x * 0.8 + snow_p.y * 0.6,
                -snow_p.x * 0.6 + snow_p.y * 0.8,
            );
            let snow_base_lod = log2(max(px_m, 0.05)) + 10.0;
            let sn_macro = textureSampleLevel(
                landscape_noise_tex, smooth_samp, snow_p * (1.0 / 380.0),
                max(0.0, snow_base_lod - 8.569856),
            );
            let sn_meso = textureSampleLevel(
                landscape_noise_tex, smooth_samp,
                snow_rot * (1.0 / 72.0) + (sn_macro.rg - vec2<f32>(0.5)) * 0.14,
                max(0.0, snow_base_lod - 6.169925),
            );
            let hollow_bias = (0.90 - baked_ao) * 0.25;
            let drift_field = clamp(
                0.5 + (sn_macro.r - 0.5) * 1.45 + (sn_meso.r - 0.5) * 0.90 + hollow_bias,
                0.0, 1.0,
            );
            let drift_center = mix(0.98, -0.10, pow(clamp(drift_budget, 0.0, 1.0), 1.08));
            let drift_half_w = mix(0.11, 0.16, drift_budget);
            let drift_patch = smoothstep(drift_center - drift_half_w, drift_center + drift_half_w, drift_field);
            let snow_presence = smoothstep(0.0, 0.10, drift_budget);
            let drift_intensity = mix(0.84, 1.0, smoothstep(0.35, 0.85, drift_budget));
            runtime_snow = clamp(drift_patch * drift_intensity * snow_presence, 0.0, 1.0);
            if (runtime_snow > 0.001) {
                let sw_vis = 1.0 - smoothstep(4.0, 32.0, px_m);
                if (sw_vis > 0.005) {
                    let w_len = length(g.wind.xy);
                    let w_dir2 = select(vec2<f32>(0.78, 0.62), g.wind.xy / w_len, w_len > 0.05);
                    let sw_axis = east * w_dir2.x + north * w_dir2.y;
                    let sc_axis = east * (-w_dir2.y) + north * w_dir2.x;
                    let p_sw = vec2<f32>(
                        dot(snow_p, w_dir2),
                        dot(snow_p, vec2<f32>(-w_dir2.y, w_dir2.x)),
                    );
                    let s_drift = textureSampleLevel(
                        landscape_slope_tex, smooth_samp,
                        p_sw * vec2<f32>(1.0 / 34.0, 1.0 / 11.0) + (sn_macro.rg - vec2<f32>(0.5)) * 0.16,
                        max(0.0, snow_base_lod - 3.858),
                    );
                    let d_sw = (s_drift.ba - vec2<f32>(0.5)) * 2.0;
                    let d_fl = (s_drift.rg - vec2<f32>(0.5)) * 2.0;
                    let drift_grad = (sw_axis * (d_sw.x * 0.16 + d_fl.x * 0.12)
                        + sc_axis * (d_sw.y * 0.34 + d_fl.y * 0.24)) * sw_vis;
                    let t_sd = drift_grad - base_normal * dot(base_normal, drift_grad);
                    snow_n = normalize(mix(n, normalize(base_normal - t_sd), runtime_snow * 0.80));
                }
            }
        }
    }

    // Dynamic runtime wetness darkening & roughness smoothing (matches `shader.wgsl`).
    let wet_amount = g.weather1.x * local_weather_detail * weather_coverage;
    if (wet_amount > 0.001) {
        let porosity = 0.86;
        let wet_darken = mix(1.0, 1.0 - 0.44 * porosity, wet_amount);
        let wet_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let sat_albedo = mix(vec3<f32>(wet_luma), albedo, 1.0 + 0.22 * porosity * wet_amount);
        albedo = max(sat_albedo, vec3<f32>(0.0)) * wet_darken;
        let wet_up_film = smoothstep(0.15, 0.75, up_dot);
        let target_rough = mix(0.42, 0.18, wet_up_film);
        let rough_blend = wet_amount * mix(0.40, 0.78, porosity);
        roughness = mix(roughness, min(roughness, target_rough), rough_blend);
        spec_scale = mix(spec_scale, max(spec_scale, mix(0.24, 0.48, wet_up_film)), wet_amount * 0.75);
    }

    // Jimenez multi-bounce colored AO + diffuse sun/moon lighting.
    let ao_colored = min(
        vec3<f32>(ao) / max(vec3<f32>(1.0) - (1.0 - ao) * albedo * 0.85, vec3<f32>(0.25)),
        vec3<f32>(1.0),
    );
    let direct_ao = mix(1.0, ao, 0.25);
    var lit = albedo * (ambient * ao_colored + (base_sun + base_moon) * direct_ao);

    // Specular lobe with normal-variance filtering & multiply-only Schlick Fresnel.
    let view = -in.world_pos / max(cam_dist, 1e-4);
    let half_dir = normalize(view + sun_dir);
    let normal_dx = dpdx(n);
    let normal_dy = dpdy(n);
    let normal_variance = min(0.25, max(dot(normal_dx, normal_dx), dot(normal_dy, normal_dy)));
    let r = clamp(roughness, 0.08, 1.0);
    let r2 = r * r;
    let r4 = r2 * r2;
    let spec_pow = clamp(2.0 / (r4 + normal_variance) - 2.0, 2.0, 192.0);
    let f1 = 1.0 - max(dot(view, half_dir), 0.0);
    let f2 = f1 * f1;
    let fresnel = 0.035 + 0.965 * (f2 * f2 * f1);
    let specular = pow(max(dot(n, half_dir), 0.0), spec_pow)
        * ((spec_pow + 2.0) * 0.125) * fresnel
        * ndl * key_visibility * material_detail;
    lit += direct_color * spec_scale * specular;

    // Sky-environment IBL Fresnel on glossy surfaces (ice/brine/wetland) and rain wetness.
    let nat_mirror = smoothstep(0.32, 0.76, spec_scale);
    if ((nat_mirror > 0.005 || wet_amount > 0.001) && material_detail > 0.0) {
        let r_env = reflect(-view, n);
        let env_raw = sample_reflected_environment(r_env);
        let env_luma = dot(env_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
        let env_sky = env_raw * min(1.0, 0.88 / (0.24 + env_luma));
        let fv1 = 1.0 - max(dot(n, view), 0.0);
        let fv2 = fv1 * fv1;
        let fv5 = fv2 * fv2 * fv1;
        let env_sky_w = smoothstep(-0.15, 0.22, dot(r_env, up));
        if (nat_mirror > 0.005) {
            let f_nat = 0.03 + 0.97 * fv5;
            let smooth_refl = clamp(1.15 - r * 0.90, 0.25, 1.0);
            lit += env_sky * (clamp(0.05 + 0.62 * f_nat, 0.0, 0.68)
                * nat_mirror * smooth_refl * env_sky_w * material_detail * ao);
        }
        if (wet_amount > 0.001) {
            let f_wet = 0.025 + 0.975 * fv5;
            let smooth_factor = clamp((1.0 - r) * (1.0 - r), 0.05, 1.0);
            let wet_refl_strength = clamp(f_wet * smooth_factor * 0.72, 0.0, 0.65)
                * wet_amount * env_sky_w * material_detail * ao;
            lit += env_sky * wet_refl_strength;
        }
    }

    // Subsurface runtime snow shading (matches `shader.wgsl`).
    if (runtime_snow > 0.001) {
        let snow_ndl = max(dot(snow_n, sun_dir), 0.0) * horizon;
        let snow_wrap = clamp((dot(snow_n, sun_dir) + 0.35) / 1.35, 0.0, 1.0) * horizon;
        let snow_sun = direct_color * (snow_ndl * key_visibility);
        let snow_sss_warm = direct_color * vec3<f32>(0.98, 0.90, 0.84)
            * (max(snow_wrap - snow_ndl * 0.65, 0.0) * 0.18 * key_visibility);
        let snow_sky_shadow = ambient * vec3<f32>(0.68, 0.81, 0.98)
            + ld.hemi_sky.rgb * vec3<f32>(0.08, 0.14, 0.24)
                * (1.0 - clamp(snow_ndl * key_visibility, 0.0, 1.0)) * horizon * local_weather_detail;
        let snow_lit = (vec3<f32>(0.92, 0.91, 0.89) * snow_sun + snow_sss_warm
            + vec3<f32>(0.84, 0.89, 0.96) * snow_sky_shadow
            + vec3<f32>(0.78, 0.83, 0.89) * base_moon)
            * mix(0.76, 1.0, ao);
        lit = mix(lit, snow_lit, runtime_snow);
    }

    // Localized storm lightning discharge (matches `shader.wgsl`).
    if (g.weather2.w > 0.002) {
        let strike_lat = g.weather4.z;
        let strike_lon = g.weather4.w;
        let strike_cos = cos(strike_lat);
        let strike_dir = vec3<f32>(
            strike_cos * cos(strike_lon),
            strike_cos * sin(strike_lon),
            sin(strike_lat),
        );
        let strike_ground = pc + strike_dir * g.planet_center.w;
        let electrical_source = strike_ground + strike_dir * mix(g.weather3.x, g.weather3.y, 0.42);
        let toward_source = electrical_source - in.world_pos;
        let source_dist = length(toward_source);
        let facing = max(dot(n, toward_source / max(source_dist, 1.0)), 0.0);
        let range_falloff = exp(-source_dist / 24000.0);
        let electrical_light = (0.10 + facing * 0.52) * range_falloff * g.weather2.w;
        lit += albedo * vec3<f32>(0.46, 0.57, 0.88) * electrical_light;
    }

    // Clear-air 35 m dead-zone fast exit + froxel 3D aerial perspective LUT.
    let aerial_vis = clamp(g.weather0.z, 120.0, 250000.0);
    let aerial_dead_zone = 35.0 * smoothstep(3000.0, 18000.0, aerial_vis);
    if (cam_dist_sq <= aerial_dead_zone * aerial_dead_zone) {
        return vec4<f32>(lit, 1.0);
    }
    return vec4<f32>(
        apply_aerial_perspective_lut(lit, in.world_pos, in.clip.xy, sample_pitch_m),
        1.0,
    );
}

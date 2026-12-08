// Quarter-resolution (480x270 at 1080p) volumetric god-rays / crepuscular light
// shafts, depth-aware 3x3 bilateral blur, and additive HDR composite pass.
//
// Concatenated by `gfx.rs` with `lookdev_uniform.wgsl`, `cloud_shadow_common.wgsl`,
// and `cloud_shadow_sample.wgsl` so all atmosphere/mist densities, sun glow tint,
// and cloud shadows remain locked to the unified LookDev state.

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

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(1) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(1) @binding(2) var<uniform> sun_shadow: SunShadow;
@group(2) @binding(0) var scene_depth_tex: texture_depth_2d;
@group(2) @binding(1) var vol_dst_tex: texture_storage_2d<rgba16float, write>;
@group(2) @binding(2) var vol_src_tex: texture_2d<f32>;
@group(2) @binding(3) var vol_samp: sampler;

const VOL_PI: f32 = 3.14159265359;
const VOL_STEPS: u32 = 16u;

fn vol_ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn vol_reconstruct_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = g.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

fn vol_cascade_visibility(world_pos: vec3<f32>, cascade: u32) -> f32 {
    var light_view_proj = sun_shadow.light_view_proj_0;
    if (cascade == 1u) {
        light_view_proj = sun_shadow.light_view_proj_1;
    }
    let projected = light_view_proj * vec4<f32>(world_pos, 1.0);
    let uv = projected.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (projected.z <= 0.0 || projected.z >= 1.0
        || any(uv <= vec2<f32>(0.001)) || any(uv >= vec2<f32>(0.999))) {
        return 1.0;
    }
    let reference = projected.z - sun_shadow.tuning.z * 0.5;
    return textureSampleCompareLevel(
        sun_shadow_tex,
        sun_shadow_samp,
        uv,
        i32(cascade),
        reference,
    );
}

fn vol_sun_visibility(world_pos: vec3<f32>) -> f32 {
    if (sun_shadow.tuning.y <= 0.0) {
        return 1.0;
    }
    let distance_m = length(world_pos);
    if (distance_m >= sun_shadow.splits.y) {
        return 1.0;
    }
    if (distance_m < sun_shadow.splits.z) {
        return vol_cascade_visibility(world_pos, 0u);
    }
    if (distance_m < sun_shadow.splits.x) {
        let near_v = vol_cascade_visibility(world_pos, 0u);
        let far_v = vol_cascade_visibility(world_pos, 1u);
        let blend = smoothstep(sun_shadow.splits.z, sun_shadow.splits.x, distance_m);
        return mix(near_v, far_v, blend);
    }
    let far_v = vol_cascade_visibility(world_pos, 1u);
    let fade = smoothstep(sun_shadow.splits.w, sun_shadow.splits.y, distance_m);
    return mix(far_v, 1.0, fade);
}

fn vol_hg_phase(cos_theta: f32, g_aniso: f32) -> f32 {
    let g2 = g_aniso * g_aniso;
    let denom = max(1.0 + g2 - 2.0 * g_aniso * cos_theta, 0.001);
    return (1.0 - g2) / (4.0 * VOL_PI * denom * sqrt(denom));
}

@compute @workgroup_size(8, 8, 1)
fn cs_volumetric_rays(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_dims = textureDimensions(vol_dst_tex);
    if (id.x >= dst_dims.x || id.y >= dst_dims.y) {
        return;
    }

    let full_dims = textureDimensions(scene_depth_tex);
    let full_dims_f = vec2<f32>(full_dims);
    let max_px = vec2<i32>(full_dims) - vec2<i32>(1);
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(dst_dims);
    // 2x2 depth tap across the quarter-res block prevents single-pixel TAA
    // jitter along dense horizon skylines from flipping 4x4 blocks between
    // sky and building depth every frame.
    let base_px = clamp(vec2<i32>(uv * full_dims_f) - vec2<i32>(1), vec2<i32>(0), max_px);
    let d00 = textureLoad(scene_depth_tex, base_px, 0);
    let d10 = textureLoad(scene_depth_tex, min(base_px + vec2<i32>(2, 0), max_px), 0);
    let d01 = textureLoad(scene_depth_tex, min(base_px + vec2<i32>(0, 2), max_px), 0);
    let d11 = textureLoad(scene_depth_tex, min(base_px + vec2<i32>(2, 2), max_px), 0);
    // Reversed-Z: smaller positive depth = farther; 0.0 = sky. Prefer the
    // farthest non-zero depth if majority hit geometry, else sky.
    var hit_count = 0u;
    var far_hit = 1.0;
    if (d00 > 0.0) { hit_count += 1u; far_hit = min(far_hit, d00); }
    if (d10 > 0.0) { hit_count += 1u; far_hit = min(far_hit, d10); }
    if (d01 > 0.0) { hit_count += 1u; far_hit = min(far_hit, d01); }
    if (d11 > 0.0) { hit_count += 1u; far_hit = min(far_hit, d11); }
    let scene_d = select(0.0, far_hit, hit_count >= 2u);

    let rd = normalize(vol_reconstruct_pos(uv, 0.5));
    let observer_h = max(length(g.planet_center.xyz) - g.planet_center.w, 0.0);

    var world_dist = 60000.0;
    var max_d = 7500.0;
    var surface_h = max(observer_h - 180.0, 0.0);
    if (scene_d > 0.0) {
        let surf_pos = vol_reconstruct_pos(uv, scene_d);
        world_dist = length(surf_pos);
        max_d = min(world_dist, 8500.0);
        surface_h = max(length(surf_pos - g.planet_center.xyz) - g.planet_center.w, 0.0);
    }

    let stored_dist = min(world_dist, 60000.0);
    let sun_vis_global = ld.sun_color_intensity.w;
    let alt_gate = 1.0 - smoothstep(5000.0, 9500.0, observer_h);
    if (max_d <= 36.0 || sun_vis_global <= 0.05 || alt_gate <= 0.001) {
        textureStore(vol_dst_tex, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, stored_dist));
        return;
    }

    let sun_dir = normalize(g.sun_dir.xyz);
    let cos_theta = dot(rd, sun_dir);
    // Dual-lobe Henyey-Greenstein normalized against isotropic 1/(4*pi):
    // tight forward cone for sunward fans + broad diagonal Mie lobe so 30..75 deg
    // valley and cloud-gap shafts read vividly without blowing out direct sun views.
    let tight_norm = vol_hg_phase(cos_theta, 0.72) * (4.0 * VOL_PI);
    let tight_soft = tight_norm / (1.0 + tight_norm * 0.09);
    let broad_norm = vol_hg_phase(cos_theta, 0.44) * (4.0 * VOL_PI);
    let phase = (tight_soft * 0.42 + broad_norm * 0.58) * 0.34
        + 0.14 * smoothstep(-0.25, 0.65, cos_theta);

    let mist_vis_atten = 1.0 - smoothstep(20000.0, 65000.0, max(g.weather0.z, 120.0)) * 0.60;
    let mist_density = max(ld.fog_away.w, 0.0) * mist_vis_atten;
    let mist_scale_h = max(ld.hemi_sky.w, 60.0);
    let air_density = max(ld.fog_sun.w, 1.4e-5) * 0.55;
    let dh = observer_h - surface_h;
    let basin_h = max(0.5 * (observer_h + surface_h - sqrt(dh * dh + 160.0 * 160.0)), 0.0);

    // Inversion-gated urban smog and desert dust/haboob scattering density
    // evaluated inside the existing 16-step march (0 extra steps).
    let aerosol = clamp(g.surface.z, 0.0, 1.0);
    let dust_frac = clamp(g.weather6.x, 0.0, 1.0);
    let hum = clamp(g.weather0.y, 0.0, 1.0);
    let precip_wash = smoothstep(0.8, 8.0, max(g.weather0.w, 0.0)) * 0.72;
    let smog_load = smoothstep(0.14, 0.55, aerosol * (1.0 - dust_frac * 0.72))
        * (1.0 - precip_wash);
    let dust_load = smoothstep(0.10, 0.50, aerosol * dust_frac * (1.0 - hum * 0.60));
    let smog_ceil = basin_h + mix(520.0, 280.0, smog_load);
    let dust_ceil = basin_h + mix(
        750.0,
        1900.0,
        clamp(dust_load + length(g.wind.xy) / 22.0, 0.0, 1.0),
    );
    let smog_sigma = smog_load * exp(-basin_h / 2600.0) * 1.9e-4;
    let dust_sigma = dust_load * exp(-basin_h / 3800.0) * 2.6e-4;

    let d_min = 35.0;
    let ratio = max(max_d / d_min, 1.001);
    let jitter = vol_ign(vec2<f32>(id.xy));

    var scatter = 0.0;
    var transmittance = 1.0;

    let step_mult = pow(ratio, 1.0 / f32(VOL_STEPS));
    var d0 = d_min;

    // 16 jittered geometric march steps from 35 m to max_d (up to 8.5 km) so
    // crepuscular beams span full mountain passes and cloud gaps cleanly.
    for (var i = 0u; i < VOL_STEPS; i += 1u) {
        let d1 = d0 * step_mult;
        let ds = d1 - d0;
        let d = mix(d0, d1, jitter);
        let p = rd * d;

        let shadow_vis = vol_sun_visibility(p);
        let cloud_vis = cloud_sunlight(p, 1.0, 1.0);
        // Sculptural cloud-gap contrast separates sunlit shafts from cool
        // shadowed troughs beneath broken cumulus decks.
        let cloud_shaft = smoothstep(0.16, 0.88, cloud_vis);
        let vis = shadow_vis * cloud_shaft;

        let h = max(length(p - g.planet_center.xyz) - g.planet_center.w, 0.0);
        let valley_profile = exp(-max(h - basin_h, 0.0) / (mist_scale_h * 1.45));
        let mid_profile = exp(-h / 2400.0);
        let smog_slab = 1.0 / (1.0 + exp(clamp((h - smog_ceil) * (1.0 / 55.0), -20.0, 20.0)));
        let dust_slab = 1.0 / (1.0 + exp(clamp((h - dust_ceil) * (1.0 / 120.0), -20.0, 20.0)));
        let sigma_s = mist_density * valley_profile * 0.72
            + (air_density + mist_density * 0.12) * mid_profile
            + smog_sigma * smog_slab
            + dust_sigma * dust_slab;

        let step_od = sigma_s * ds;
        let step_trans = exp(-step_od);
        scatter += vis * (1.0 - step_trans) * transmittance;
        transmittance *= step_trans;
        d0 = d1;
    }

    let overcast = clamp(ld.sky_horizon_away.w, 0.0, 1.0);
    // Preserve full god-ray strength in scattered & broken cloud decks (0..68%)
    // and only attenuate as the sky seals into uniform overcast.
    let overcast_gate = 1.0 - smoothstep(0.68, 0.98, overcast) * 0.85;
    let solar_sin = ld.sky_glow.w;
    let golden_boost = 1.0 + 0.82 * (1.0 - smoothstep(0.08, 0.45, max(solar_sin, 0.0)));
    let sky_scale = mix(1.0, 0.52, smoothstep(3500.0, 14000.0, world_dist));
    var shaft_tint = mix(ld.sky_glow.rgb, ld.fog_sun.rgb, 0.22);
    let aerosol_shaft_w = clamp(smog_load * 0.78 + dust_load * 0.90, 0.0, 0.92);
    if (aerosol_shaft_w > 0.001) {
        let dust_share = dust_load / max(smog_load + dust_load, 0.001);
        let aerosol_hue = mix(vec3<f32>(1.28, 0.78, 0.36), vec3<f32>(1.38, 0.74, 0.30), dust_share);
        let tint_luma = max(dot(shaft_tint, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.15);
        shaft_tint = mix(shaft_tint, aerosol_hue * (tint_luma * 1.25), aerosol_shaft_w);
    }
    let raw_radiance = shaft_tint
        * (sun_vis_global * overcast_gate * golden_boost * alt_gate * sky_scale * scatter * phase * 0.82);

    // Smooth highlight shoulder keeps sunlit valley/cloud-gap shafts vivid
    // (~0.14..0.38 linear HDR) without clipping or milky glare.
    let peak = max(raw_radiance.r, max(raw_radiance.g, raw_radiance.b));
    let radiance = min(raw_radiance / (1.0 + peak * 1.45), vec3<f32>(0.42));

    textureStore(vol_dst_tex, vec2<i32>(id.xy), vec4<f32>(max(radiance, vec3<f32>(0.0)), stored_dist));
}

@compute @workgroup_size(8, 8, 1)
fn cs_volumetric_blur(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(vol_dst_tex);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let max_coord = vec2<i32>(dims) - vec2<i32>(1);
    let center = vec2<i32>(id.xy);
    let c = textureLoad(vol_src_tex, center, 0);
    let d0 = c.a;
    let center_is_sky = d0 >= 59000.0;
    let inv_sigma = 1.0 / max(d0 * 0.11, 10.0);

    var acc = c.rgb * 0.25;
    var w_sum = 0.25;
    // Depth- and sky-gated 3x3 Gaussian bilateral filter (precomputed weights
    // [0.25, 0.125, 0.0625]) removes quarter-res IGN stipple while preserving
    // crisp backlit mountain silhouettes.
    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let p = clamp(center + vec2<i32>(dx, dy), vec2<i32>(0), max_coord);
            let s = textureLoad(vol_src_tex, p, 0);
            let spatial = select(0.0625, 0.125, dx == 0 || dy == 0);
            let diff = abs(s.a - d0) * inv_sigma;
            let far_blend = smoothstep(3500.0, 12000.0, min(d0, s.a));
            let sky_match = mix(
                select(0.05, 1.0, (s.a >= 59000.0) == center_is_sky),
                1.0,
                far_blend,
            );
            let w = spatial * exp(-diff * diff) * sky_match;
            acc += s.rgb * w;
            w_sum += w;
        }
    }
    textureStore(vol_dst_tex, center, vec4<f32>(acc / max(w_sum, 1e-5), d0));
}

struct ApplyVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_volumetric_apply(@builtin(vertex_index) vi: u32) -> ApplyVsOut {
    var out: ApplyVsOut;
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    out.pos = vec4<f32>(x, y, 0.5, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_volumetric_apply(in: ApplyVsOut) -> @location(0) vec4<f32> {
    let s = textureSampleLevel(vol_src_tex, vol_samp, in.uv, 0.0);
    return vec4<f32>(max(s.rgb, vec3<f32>(0.0)), 1.0);
}

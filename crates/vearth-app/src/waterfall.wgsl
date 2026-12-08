// Animated 3D waterfall curtains, wind-blown spray veils, crest whitewater
// aprons, and soft-depth-faded plunge mist cards.
//
// Shader composition (prepended by gfx.rs):
//   1. `diagnostic(off, derivative_uniformity);`
//   2. `lookdev_uniform.wgsl`          (@group(0) @binding(7))
//   3. `aerial_perspective.wgsl`
//   4. `cloud_shadow_common.wgsl`
//   5. `cloud_shadow_sample.wgsl`      (@group(0) @binding(4..=6))
//   6. `waterfall.wgsl`                (this file)
//
// Bind groups (reused directly from existing pipelines, zero new layouts):
// - @group(0): `globals_bgl`
// - @group(1): `chunk_bgl`
// - @group(2): `water_scene_bgl` (FRAGMENT stage only)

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
    by: vec4<f32>,
    bz: vec4<f32>,
    fade: vec4<f32>,
};

struct WaterFrameUniform {
    planar_view_proj: mat4x4<f32>,
    plane_origin_enabled: vec4<f32>,
    plane_normal_pad: vec4<f32>,
    screen_params: vec4<f32>,
    hiz_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> chunks: array<TerrainU>;

@group(2) @binding(0) var<uniform> water_frame: WaterFrameUniform;
@group(2) @binding(2) var scene_depth_tex: texture_depth_2d;
@group(2) @binding(6) var water_ripples_tex: texture_2d<f32>;
@group(2) @binding(8) var linear_repeat_samp: sampler;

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

struct WaterfallVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) seed: f32,
    @location(4) @interpolate(flat) card_kind: u32,
    @location(5) sample_pitch_m: f32,
    @location(6) @interpolate(flat) fade: f32,
};

fn wf_unpack_i16(v: u32) -> f32 {
    return f32(bitcast<i32>(v << 16u) >> 16) * (1.0 / 256.0);
}

fn wf_unpack_i14(v: u32) -> f32 {
    return f32(bitcast<i32>(v << 18u) >> 18) * (1.0 / 64.0);
}

fn wf_packed_snorm(in: PackedVsIn) -> bool {
    return (in.pos_z_face & 0x80000000u) != 0u;
}

fn wf_decode_oct(packed: u32) -> vec3<f32> {
    let x = f32(packed & 127u) * (2.0 / 127.0) - 1.0;
    let y = f32((packed >> 7u) & 127u) * (2.0 / 127.0) - 1.0;
    var n = vec3<f32>(x, y, 1.0 - abs(x) - abs(y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

fn wf_surface_normal(face_ao: u32, model: mat4x4<f32>, fallback: vec3<f32>) -> vec3<f32> {
    if ((face_ao & 0x80000000u) == 0u) {
        return normalize(fallback);
    }
    let local_n = wf_decode_oct((face_ao >> 16u) & 0x3fffu);
    let world_n = (model * vec4<f32>(local_n, 0.0)).xyz;
    let len2 = dot(world_n, world_n);
    return select(normalize(fallback), world_n * inverseSqrt(len2), len2 > 1e-10);
}

fn build_waterfall_vertex(
    pos: vec3<f32>,
    face_ao: u32,
    rgba: vec4<u32>,
    chunk_index: u32,
) -> WaterfallVsOut {
    var out: WaterfallVsOut;
    let c = chunks[chunk_index];
    var world = (c.model * vec4<f32>(pos, 1.0)).xyz;

    let card_kind = (face_ao >> 3u) & 3u;
    let uv = vec2<f32>(f32(rgba.r), f32(rgba.g)) * (1.0 / 255.0);
    let seed = f32(rgba.b) * (1.0 / 255.0);
    let normal = wf_surface_normal(face_ao, c.model, c.by.xyz);

    // Local gravity-aligned ENU basis for physically oriented wind sway & mist lift.
    let up = normalize(world - g.planet_center.xyz);
    var east = vec3<f32>(-up.y, up.x, 0.0);
    if (dot(east, east) < 1e-8) {
        east = vec3<f32>(0.0, 1.0, 0.0);
    }
    east = normalize(east);
    let north = cross(up, east);

    let t = g.temporal.w;
    if (card_kind == 1u) {
        // Outer wind-blown spray veil sways smoothly with ambient wind and gusts,
        // increasing quadratically down the drop (<= 2.5 m sway at tall bases).
        let wind_en = vec2<f32>(g.wind.x, g.wind.y);
        let gust = 0.55 + 0.45 * sin(t * 1.15 + seed * 6.2831853 + uv.y * 2.4);
        let sway_en = clamp(wind_en * (0.14 * gust), vec2<f32>(-2.2), vec2<f32>(2.2));
        let flutter = sin(t * 2.1 + uv.x * 5.0 + uv.y * 3.8 + seed * 12.566) * 0.35;
        let v2 = uv.y * uv.y;
        world += (east * sway_en.x + north * sway_en.y + normal * flutter) * v2;
    } else if (card_kind == 2u) {
        // Plunge mist cards gently billow upward and expand with turbulence.
        let breathe = sin(t * 0.72 + seed * 6.2831853 + uv.x * 3.14159) * 0.55;
        let lift = (1.0 - uv.y) * (0.45 + 0.35 * sin(t * 0.55 + seed * 9.42));
        world += up * lift + normal * breathe;
    }

    out.clip = g.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    out.normal = normal;
    out.uv = uv;
    out.seed = seed;
    out.card_kind = card_kind;
    out.sample_pitch_m = c.fade.w;
    out.fade = c.fade.x;
    return out;
}

@vertex
fn vs_waterfall_full(in: VsIn, @builtin(instance_index) chunk_index: u32) -> WaterfallVsOut {
    return build_waterfall_vertex(in.pos, in.face_ao, in.rgba, chunk_index);
}

@vertex
fn vs_waterfall_packed(in: PackedVsIn, @builtin(instance_index) chunk_index: u32) -> WaterfallVsOut {
    var pos: vec3<f32>;
    var face_ao: u32;
    if (wf_packed_snorm(in)) {
        pos = vec3<f32>(
            wf_unpack_i14(in.pos_xy),
            wf_unpack_i14(in.pos_xy >> 14u),
            wf_unpack_i14(in.pos_z_face),
        );
        let normal = (in.pos_xy >> 28u)
            | (((in.pos_z_face >> 27u) & 15u) << 4u)
            | ((in.rgba.a & 63u) << 8u);
        face_ao = ((in.pos_z_face >> 14u) & 0x1fffu) | ((in.rgba.a >> 6u) << 13u)
            | (normal << 16u) | 0x80000000u;
    } else {
        pos = vec3<f32>(
            wf_unpack_i16(in.pos_xy),
            wf_unpack_i16(in.pos_xy >> 16u),
            wf_unpack_i16(in.pos_z_face),
        );
        face_ao = in.pos_z_face >> 16u;
    }
    let rgba = vec4<u32>(in.rgba.rgb, select(in.rgba.a, 255u, wf_packed_snorm(in)));
    return build_waterfall_vertex(pos, face_ao, rgba, chunk_index);
}

fn wf_hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(127.1, 311.7));
    let r = q + dot(q, q + vec2<f32>(34.53));
    return fract(r.x * r.y);
}

fn wf_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = wf_hash21(i);
    let b = wf_hash21(i + vec2<f32>(1.0, 0.0));
    let c = wf_hash21(i + vec2<f32>(0.0, 1.0));
    let d = wf_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn wf_fbm(p: vec2<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.54;
    var q = p;
    for (var i = 0u; i < 4u; i += 1u) {
        sum += amp * wf_noise(q);
        q = vec2<f32>(q.x * 1.82 - q.y * 1.12, q.x * 1.12 + q.y * 1.82) + vec2<f32>(11.3, 5.7);
        amp *= 0.48;
    }
    return sum;
}

fn wf_worley_streaks(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let local = fract(p);
    var d1 = 4.0;
    var d2 = 4.0;
    for (var j = -1; j <= 1; j += 1) {
        for (var i = -1; i <= 1; i += 1) {
            let off = vec2<f32>(f32(i), f32(j));
            let rnd = vec2<f32>(
                wf_hash21(cell + off),
                wf_hash21(cell + off + vec2<f32>(17.3, 29.1)),
            );
            let diff = off + 0.18 + rnd * 0.64 - local;
            let dist = dot(diff, diff);
            if (dist < d1) {
                d2 = d1;
                d1 = dist;
            } else if (dist < d2) {
                d2 = dist;
            }
        }
    }
    return 1.0 - smoothstep(0.05, 0.42, sqrt(d2) - sqrt(d1));
}

fn wf_reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = g.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

@fragment
fn fs_waterfall(in: WaterfallVsOut) -> @location(0) vec4<f32> {
    if (in.fade <= 0.01) {
        discard;
    }

    let full_dims = vec2<i32>(water_frame.screen_params.xy);
    let screen_uv = in.clip.xy * water_frame.screen_params.zw;
    let px = clamp(vec2<i32>(floor(in.clip.xy)), vec2<i32>(0), full_dims - vec2<i32>(1));
    let cam_dist = max(length(in.world_pos), 0.001);
    let view = -in.world_pos / cam_dist;

    // Soft depth fade against opaque cliff rock & water surface so cards never
    // produce hard polygon intersection lines.
    let scene_d = textureLoad(scene_depth_tex, px, 0);
    var soft_fade = 1.0;
    if (scene_d > 0.0) {
        let p_scene = wf_reconstruct_world(screen_uv, scene_d);
        let delta_z = length(p_scene) - cam_dist;
        let fade_range = select(1.8, 5.5, in.card_kind == 2u);
        soft_fade = smoothstep(0.0, fade_range, delta_z);
    }
    if (soft_fade <= 0.004) {
        discard;
    }

    let t = g.temporal.w;
    let uv = in.uv;
    let seed = in.seed;
    let horiz_env = sin(clamp(uv.x, 0.0, 1.0) * 3.14159265);

    var alpha = 0.0;
    var tint = vec3<f32>(0.90, 0.94, 0.98);

    if (in.card_kind == 0u || in.card_kind == 1u) {
        // Gravity-accelerated dual-speed downward scroll (faster toward plunge base).
        let accel = 1.0 + 0.45 * uv.y;
        let v1 = uv.y * 5.0 * accel - t * 1.45;
        let v2 = uv.y * 11.0 * accel - t * 2.45 + sin(uv.x * 9.0 + seed * 6.2831853) * 0.15;
        let rip1 = textureSampleLevel(
            water_ripples_tex,
            linear_repeat_samp,
            vec2<f32>(uv.x * 2.4 + seed * 1.7, v1 * 0.28),
            0.0,
        );
        let rip2 = textureSampleLevel(
            water_ripples_tex,
            linear_repeat_samp,
            vec2<f32>(uv.x * 5.2 - seed * 2.3, v2 * 0.24),
            0.0,
        );
        let streak_tex = clamp(0.5 + (rip1.x * 0.6 + rip2.x * 0.5) * 1.6, 0.0, 1.0);
        let worley = wf_worley_streaks(vec2<f32>(uv.x * 7.5 + seed * 5.3, v1 * 0.85));
        let fine_spray = wf_fbm(vec2<f32>(uv.x * 6.0 + seed * 3.7, v2 * 0.55));
        let filaments = clamp(streak_tex * 0.45 + worley * 0.35 + fine_spray * 0.35, 0.0, 1.0);

        let top_fade = smoothstep(0.0, 0.06, uv.y);
        let bottom_breakup = 1.0 - smoothstep(0.72, 1.0, uv.y) * 0.35;
        if (in.card_kind == 0u) {
            // Primary dense cascading water curtain with glacial blue-white aerated core.
            let core_edge = pow(max(horiz_env, 0.0), 0.58);
            let density = mix(0.68, 0.96, filaments) * core_edge * top_fade * bottom_breakup;
            alpha = clamp(density, 0.0, 0.93);
            let foam_whiteness = smoothstep(0.28, 0.80, filaments + uv.y * 0.22);
            tint = mix(vec3<f32>(0.68, 0.80, 0.88), vec3<f32>(0.96, 0.98, 1.0), foam_whiteness);
        } else {
            // Wind-blown outer gossamer spray veil, brightest toward mid/lower drop.
            let veil_edge = pow(max(horiz_env, 0.0), 1.15);
            let drop_spread = smoothstep(0.08, 0.42, uv.y) * (1.0 - smoothstep(0.84, 1.0, uv.y) * 0.45);
            alpha = clamp(filaments * veil_edge * drop_spread * 0.54, 0.0, 0.52);
            tint = vec3<f32>(0.93, 0.96, 0.99);
        }
    } else if (in.card_kind == 2u) {
        // Rising turbulent plunge-pool mist billboard cards.
        let radial = (uv - vec2<f32>(0.5, 0.52)) * vec2<f32>(2.0, 1.85);
        let gauss = exp(-dot(radial, radial) * 2.15);
        let rise_uv = vec2<f32>(uv.x * 3.4 + seed * 7.1, uv.y * 2.8 + t * 0.24);
        let cloud = wf_fbm(rise_uv) * 0.65 + wf_fbm(rise_uv * 2.1 - vec2<f32>(t * 0.08, -t * 0.16)) * 0.35;
        let mist_shape = smoothstep(0.24, 0.78, cloud) * gauss;
        let dist_fade = 1.0 - smoothstep(1800.0, 5200.0, cam_dist);
        alpha = clamp(mist_shape * 0.52 * dist_fade, 0.0, 0.48);
        tint = vec3<f32>(0.94, 0.96, 0.99);
    } else {
        // Crest lip whitewater apron accelerating over the brink.
        let lip_v = uv.y * 4.5 - t * 1.15;
        let foam = wf_fbm(vec2<f32>(uv.x * 5.0 + seed * 4.1, lip_v));
        let edge = pow(max(horiz_env, 0.0), 0.72) * smoothstep(0.0, 0.18, uv.y);
        alpha = clamp(mix(0.55, 0.90, foam) * edge, 0.0, 0.88);
        tint = mix(vec3<f32>(0.72, 0.83, 0.90), vec3<f32>(0.97, 0.99, 1.0), smoothstep(0.25, 0.75, foam));
    }

    alpha *= soft_fade * clamp(in.fade, 0.0, 1.0);
    if (alpha <= 0.004) {
        discard;
    }

    // Physical lighting: wrapped diffuse + sky ambient + forward Mie sunlit spray scattering.
    let up = normalize(in.world_pos - g.planet_center.xyz);
    let n = normalize(in.normal);
    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let local_detail = 1.0 - smoothstep(48.0, 512.0, in.sample_pitch_m);

    let solar_alt = dot(up, sun_dir);
    let horizon_sun = smoothstep(-0.015, 0.025, solar_alt);
    let sun_height = max(solar_alt, 0.0);
    let daylight = smoothstep(0.035, 0.32, sun_height);
    let orbital_sun = mix(vec3<f32>(2.15, 1.02, 0.42), vec3<f32>(2.26, 2.08, 1.72), daylight)
        * mix(0.68, 1.0, smoothstep(0.0, 0.20, sun_height))
        * horizon_sun;
    let lookdev_sun = ld.sun_color_intensity.rgb * ld.sun_color_intensity.w;
    let direct_color = mix(orbital_sun, lookdev_sun, local_detail);

    let day_fill = smoothstep(-0.10, 0.16, solar_alt);
    let twilight = smoothstep(-0.22, -0.015, solar_alt) * (1.0 - smoothstep(0.06, 0.28, solar_alt));
    let orbital_ambient = mix(vec3<f32>(0.020, 0.028, 0.058), g.ambient.rgb, day_fill)
        + twilight * vec3<f32>(0.022, 0.012, 0.044);
    var ambient = mix(orbital_ambient, ld.hemi_sky.rgb, local_detail);
    let moon_vis = smoothstep(-0.01, 0.025, dot(up, moon_dir)) * g.moon_dir.w;
    ambient += vec3<f32>(0.022, 0.035, 0.075) * moon_vis;

    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w) * local_detail;
    let cloud_t = max(
        cloud_sunlight(in.world_pos, local_detail, mix(1.0, 0.38, local_overcast)),
        0.38,
    );

    let wrapped_ndl = max(dot(n, sun_dir), 0.25) * horizon_sun;
    let forward_mie = pow(max(dot(view, -sun_dir), 0.0), 4.0) * 0.85 * horizon_sun;
    let lit = tint * (ambient * 0.95 + direct_color * cloud_t * (wrapped_ndl * 0.62 + forward_mie));
    let hazed = apply_aerial_perspective(max(lit, vec3<f32>(0.0)), in.world_pos, in.sample_pitch_m);

    // Premultiplied alpha output matching One / OneMinusSrcAlpha pipeline blend.
    return vec4<f32>(hazed * alpha, alpha);
}

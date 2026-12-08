// Dedicated physical water surface pass (rendered after opaque terrain, sky,
// and volumetric cloud integration, with opaque scene snapshots bound in group 2).
//
// Shader composition (prepended by gfx.rs, identical convention to shader.wgsl):
//   1. `diagnostic(off, derivative_uniformity);`
//   2. `lookdev_uniform.wgsl`          (@group(0) @binding(7))
//   3. `sky_environment_common.wgsl`
//   4. `sky_environment_sample.wgsl`   (@group(0) @binding(2..=3))
//   5. `aerial_perspective.wgsl`
//   6. `cloud_shadow_common.wgsl`
//   7. `cloud_shadow_sample.wgsl`      (@group(0) @binding(4..=6))
//   8. `water_surface.wgsl`            (this file; declares @group(0) @binding(8..=10) 3D aerial LUT)
//
// Bind group layouts:
// - @group(0): existing `globals_bgl` (Globals at 0, sky env at 2..3, cloud shadows at 4..6, LookDev at 7, aerial 3D LUT at 8..10)
// - @group(1): existing `chunk_bgl`   (read-only storage array<TerrainU> at 0)
// - @group(2): `water_scene_bgl`      (WaterFrameUniform at 0, scene/hiz/planar/cloud/ripples/foam at 1..9, prepass shore_sdf/water_ssr at 10..11)
// - @group(3): existing `sun_shadow_receiver_bgl` (sun_shadow_tex/samp/SunShadow at 0..2)

struct Globals {
    view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,         // ECEF, normalized
    moon_dir: vec4<f32>,        // xyz = ECEF, w = illuminated fraction
    ambient: vec4<f32>,         // rgb = sky ambient, w = exposure
    inv_view_proj: mat4x4<f32>,
    planet_center: vec4<f32>,   // xyz = center (camera-relative), w = ground R
    viewport: vec4<f32>,        // xy = pixels, z = tan(fov_y / 2), w = building lights
    sky: vec4<f32>,
    horizon_glow_0: vec4<f32>,
    horizon_glow_1: vec4<f32>,
    weather0: vec4<f32>,        // temperature, humidity, visibility, precipitation
    weather1: vec4<f32>,        // wetness, snow, cloud coverage, convection
    wind: vec4<f32>,            // east/north/up/gust m/s
    surface: vec4<f32>,         // vegetation phase, sea state, aerosol, quality
    weather2: vec4<f32>,        // time, seed phase, camera effects, lightning
    weather3: vec4<f32>,        // cloud base/top, sea ice, weather mode
    weather4: vec4<f32>,        // drought, turbulence, strike latitude/longitude
    weather5: vec4<f32>,        // low/mid/high cloud fraction, optical depth
    weather6: vec4<f32>,        // dust fraction, wet fraction, conditional rate, year phase
    wind_low: vec4<f32>,
    wind_mid: vec4<f32>,
    wind_upper: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_to_prev: vec4<f32>,
    temporal: vec4<f32>,        // w = simulation seconds since the hour mark
    material_origin: vec4<f32>, // camera ECEF modulo 8192 metres
    aerial_sunward: vec4<f32>,
    aerial_side: vec4<f32>,
    aerial_away: vec4<f32>,
    cloud_drift: vec4<f32>,     // xyz wrapped ECEF cloud advection, w history sample cap
};

struct TerrainU {
    model: mat4x4<f32>,         // cell-frame coordinates -> camera-relative ECEF
    bx: vec4<f32>,              // xyz: unit face normal; w: signed X cofactor magnitude
    by: vec4<f32>,              // xyz: unit face normal; w: construction height phase
    bz: vec4<f32>,              // xyz: unit face normal; w: signed Z cofactor magnitude
    fade: vec4<f32>,            // LOD fade, near-tree blend, signed Y cofactor magnitude, pitch
};

struct WaterFrameUniform {
    planar_view_proj: mat4x4<f32>,
    plane_origin_enabled: vec4<f32>, // xyz = camera-relative plane point P_w, w = enabled (0/1)
    plane_normal_pad: vec4<f32>,     // xyz = unit plane normal U_w, w = valley base offset m
    screen_params: vec4<f32>,        // [full_w, full_h, inv_full_w, inv_full_h]
    hiz_params: vec4<f32>,           // [hiz_w, hiz_h, hiz_mip_count, proj_scale_y]
};

struct SunShadow {
    light_view_proj_0: mat4x4<f32>,
    light_view_proj_1: mat4x4<f32>,
    splits: vec4<f32>,
    tuning: vec4<f32>,
    normal_bias: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(8) var aerial_trans_lut: texture_3d<f32>;
@group(0) @binding(9) var aerial_inscatter_lut: texture_3d<f32>;
@group(0) @binding(10) var aerial_lut_samp: sampler;
@group(1) @binding(0) var<storage, read> chunks: array<TerrainU>;

@group(2) @binding(0) var<uniform> water_frame: WaterFrameUniform;
@group(2) @binding(1) var scene_color_tex: texture_2d<f32>;
@group(2) @binding(2) var scene_depth_tex: texture_depth_2d;
@group(2) @binding(3) var scene_hiz_tex: texture_2d<f32>;
@group(2) @binding(4) var planar_refl_tex: texture_2d<f32>;
@group(2) @binding(5) var cloud_color_tex: texture_2d<f32>;
@group(2) @binding(6) var water_ripples_tex: texture_2d<f32>;
@group(2) @binding(7) var linear_clamp_samp: sampler;
@group(2) @binding(8) var linear_repeat_samp: sampler;
@group(2) @binding(9) var water_foam_tex: texture_2d<f32>;
@group(2) @binding(10) var shore_sdf_tex: texture_2d<f32>;
@group(2) @binding(11) var water_ssr_tex: texture_2d<f32>;

@group(3) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(3) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(3) @binding(2) var<uniform> sun_shadow: SunShadow;

// Set to false on opaque water pipelines so Metal compiles a 100% discard-free
// Early-Z/HSR fragment shader; kept true on LOD crossfade pipelines.
override WATER_ALLOW_DISCARD: bool = true;
// Set to true on deep open-ocean pipelines (non-freezing, negligible precipitation)
// so Metal dead-code-eliminates ice, river flow, shallow refraction/caustics,
// raindrop ripples, and coastal surf/shoreline probes to reduce VGPR pressure.
override OPEN_OCEAN_FAST: bool = false;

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

struct WaterVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) body_rgb: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) optical_depth_m: f32,
    @location(4) sample_pitch_m: f32,
    @location(5) @interpolate(flat) fade: f32,
    // bits 0..=1: water_kind (1=Ocean, 2=Lake, 3=River); bits 2..=3: optics_class (0..=3)
    @location(6) @interpolate(flat) water_flags: u32,
    // Vertex-rate aerial perspective for fine/mid water meshes (sample_pitch_m <= 64 m):
    // xyz = spectral transmittance, w = scalar glitter transmittance air_t.
    @location(7) aerial_trans_air: vec4<f32>,
    @location(8) aerial_inscatter: vec3<f32>,
};

struct WaterAerial {
    trans: vec3<f32>,
    inscatter: vec3<f32>,
    air_t: f32,
};

fn compute_water_aerial(
    world_pos: vec3<f32>,
    cam_dist: f32,
    sample_pitch_m: f32,
) -> WaterAerial {
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    let orbital_fade = 1.0 - smoothstep(250000.0, 420000.0, observer_height);
    let high_alt_pitch_guard = mix(
        1.0,
        clamp((4000.0 - sample_pitch_m) / 3000.0, 0.0, 1.0),
        smoothstep(25000.0, 60000.0, observer_height),
    );
    let aerial_coarse_fade = high_alt_pitch_guard * orbital_fade;
    let glitter_coarse_fade = clamp(1.0 - (sample_pitch_m - 1000.0) / 3000.0, 0.0, 1.0) * orbital_fade;
    var aerial_trans = vec3<f32>(1.0);
    var aerial_inscatter = vec3<f32>(0.0);
    var air_t = 1.0;
    if (cam_dist >= 0.001 && (aerial_coarse_fade > 0.0 || glitter_coarse_fade > 0.0)) {
        let observer_up = -g.planet_center.xyz / max(planet_r, 1.0);
        let aerial_depth = min(
            aerial_optical_depth_with(world_pos, cam_dist, observer_height, observer_up),
            40.0,
        );
        air_t = mix(1.0, exp(-aerial_depth), glitter_coarse_fade);
        if (aerial_coarse_fade > 0.0) {
            let visibility = clamp(g.weather0.z, 120.0, 250000.0);
            let spectral_w = smoothstep(3500.0, 14000.0, visibility) * ld.sun_color_intensity.w;
            let spectral_k = mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.84, 0.98, 1.24), spectral_w);
            aerial_trans = mix(vec3<f32>(1.0), exp(-spectral_k * aerial_depth), aerial_coarse_fade);
            let aerial_horizon = aerial_haze_color(
                world_pos / cam_dist,
                observer_up,
                normalize(g.sun_dir.xyz),
            );
            aerial_inscatter = aerial_horizon * (vec3<f32>(1.0) - aerial_trans);
        }
    }
    return WaterAerial(aerial_trans, aerial_inscatter, air_t);
}

const WATER_AERIAL_LUT_INV_DIST_SCALE: f32 = 1.0 / 40.0;
const WATER_AERIAL_LUT_INV_LOG_MAX: f32 = 1.0 / 8.7404966; // 1 / ln(1 + 250000 / 40)

// Hardware-trilinear 3D froxel aerial perspective LUT lookup on @group(0) @binding(8..=10).
// Replaces ~18 transcendentals/px on mid/far water meshes while falling back to
// analytic `compute_water_aerial` above 24.5 km altitude or when the LUT is unpopulated.
fn sample_water_aerial_lut(
    world_pos: vec3<f32>,
    cam_dist: f32,
    clip_xy: vec2<f32>,
    sample_pitch_m: f32,
) -> WaterAerial {
    if (cam_dist < 0.001 || (cam_dist < 35.0 && g.weather0.z >= 18000.0)) {
        return WaterAerial(vec3<f32>(1.0), vec3<f32>(0.0), 1.0);
    }
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    if (observer_height < 24500.0 && cam_dist <= 250000.0) {
        let uv = clamp(
            clip_xy / max(g.viewport.xy, vec2<f32>(1.0)),
            vec2<f32>(0.0),
            vec2<f32>(1.0),
        );
        let z = clamp(
            log(1.0 + cam_dist * WATER_AERIAL_LUT_INV_DIST_SCALE) * WATER_AERIAL_LUT_INV_LOG_MAX,
            0.0,
            1.0,
        );
        let dims = vec3<f32>(textureDimensions(aerial_trans_lut));
        let uvw = (vec3<f32>(uv, z) * (dims - vec3<f32>(1.0)) + vec3<f32>(0.5)) / dims;
        let trans = textureSampleLevel(aerial_trans_lut, aerial_lut_samp, uvw, 0.0);
        if (trans.a > 0.5) {
            let inscatter = textureSampleLevel(
                aerial_inscatter_lut,
                aerial_lut_samp,
                uvw,
                0.0,
            ).rgb;
            let glitter_coarse_fade = clamp(1.0 - (sample_pitch_m - 1000.0) / 3000.0, 0.0, 1.0);
            let air_t = mix(1.0, clamp(trans.g, 0.0, 1.0), glitter_coarse_fade);
            return WaterAerial(trans.rgb, inscatter, air_t);
        }
    }
    return compute_water_aerial(world_pos, cam_dist, sample_pitch_m);
}

// Exact IEC 61966-2-1 sRGB u8 -> linear float.
fn srgb_u8_to_linear_channel(c: u32) -> f32 {
    let v = f32(c) * (1.0 / 255.0);
    if (v <= 0.04045) {
        return v * (1.0 / 12.92);
    }
    return pow((v + 0.055) * (1.0 / 1.055), 2.4);
}

fn srgb_u8_to_linear(rgb: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_u8_to_linear_channel(rgb.r),
        srgb_u8_to_linear_channel(rgb.g),
        srgb_u8_to_linear_channel(rgb.b),
    );
}

// Inverse of water_color::encode_optical_depth_u8. Value 255 is reserved for
// legacy cached chunks and decodes to 40.0 m.
fn decode_optical_depth_m(encoded: u32) -> f32 {
    if (encoded >= 255u) {
        return 40.0;
    }
    let t = f32(encoded) * (1.0 / 254.0);
    return max((exp(t * 8.51739317) - 1.0) * 0.1, 0.0);
}

// Identical packed vertex decoders to shader.wgsl so packed_arena draws directly.
fn water_unpack_fixed_i16(value: u32) -> f32 {
    return f32(bitcast<i32>(value << 16u) >> 16) * (1.0 / 256.0);
}

fn water_packed_surface_normal(in: PackedVsIn) -> bool {
    return (in.pos_z_face & 0x80000000u) != 0u;
}

fn water_unpack_fixed_i14(value: u32) -> f32 {
    return f32(bitcast<i32>(value << 18u) >> 18) * (1.0 / 64.0);
}

fn water_unpack_packed_position(in: PackedVsIn) -> vec3<f32> {
    if (water_packed_surface_normal(in)) {
        return vec3<f32>(
            water_unpack_fixed_i14(in.pos_xy),
            water_unpack_fixed_i14(in.pos_xy >> 14u),
            water_unpack_fixed_i14(in.pos_z_face),
        );
    }
    return vec3<f32>(
        water_unpack_fixed_i16(in.pos_xy),
        water_unpack_fixed_i16(in.pos_xy >> 16u),
        water_unpack_fixed_i16(in.pos_z_face),
    );
}

fn water_unpack_packed_face(in: PackedVsIn) -> u32 {
    if (water_packed_surface_normal(in)) {
        let normal = (in.pos_xy >> 28u)
            | (((in.pos_z_face >> 27u) & 15u) << 4u)
            | ((in.rgba.a & 63u) << 8u);
        return ((in.pos_z_face >> 14u) & 0x1fffu) | ((in.rgba.a >> 6u) << 13u)
            | (normal << 16u) | 0x80000000u;
    }
    return in.pos_z_face >> 16u;
}

fn water_unpack_packed_rgba(in: PackedVsIn) -> vec4<u32> {
    return vec4<u32>(in.rgba.rgb, select(in.rgba.a, 255u, water_packed_surface_normal(in)));
}

fn build_water_vertex(
    pos: vec3<f32>,
    face_ao: u32,
    rgba: vec4<u32>,
    chunk_index: u32,
) -> WaterVsOut {
    var out: WaterVsOut;
    let c = chunks[chunk_index];
    let world = c.model * vec4<f32>(pos, 1.0);
    out.clip = g.view_proj * world;
    out.world_pos = world.xyz;
    out.sample_pitch_m = c.fade.w;
    out.fade = c.fade.x;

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
    out.normal = normalize(n);

    let water_kind = (face_ao >> 13u) & 3u;
    let optics_class = (face_ao >> 3u) & 3u;
    out.water_flags = water_kind | (optics_class << 2u);
    out.optical_depth_m = decode_optical_depth_m(rgba.a);
    out.body_rgb = srgb_u8_to_linear(rgba.rgb);
    if (out.sample_pitch_m <= 64.0) {
        let aerial = compute_water_aerial(world.xyz, length(world.xyz), out.sample_pitch_m);
        out.aerial_trans_air = vec4<f32>(aerial.trans, aerial.air_t);
        out.aerial_inscatter = aerial.inscatter;
    } else {
        out.aerial_trans_air = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        out.aerial_inscatter = vec3<f32>(0.0);
    }
    return out;
}

@vertex
fn vs_water_full(in: VsIn, @builtin(instance_index) chunk_index: u32) -> WaterVsOut {
    return build_water_vertex(in.pos, in.face_ao, in.rgba, chunk_index);
}

@vertex
fn vs_water_packed(in: PackedVsIn, @builtin(instance_index) chunk_index: u32) -> WaterVsOut {
    return build_water_vertex(
        water_unpack_packed_position(in),
        water_unpack_packed_face(in),
        water_unpack_packed_rgba(in),
        chunk_index,
    );
}

// ============================================================================
// Utilities: hashing, noise, Worley foam lace, projection, sun shadows
// ============================================================================

fn water_pixel_hash(pixel: vec2<u32>) -> f32 {
    var h = pixel.x * 1664525u + pixel.y * 1013904223u + 0x9e3779b9u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn water_ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Hardware-filtered tileable value-noise lookups backed by `water_foam_tex`:
//   B = 8x8 + 16x16 2-octave FBM (8 cells per UV tile, 32 texels per cell)
//   A = 10x10 + 20x20 decorrelated 2-octave FBM (10 cells per UV tile, 25.6 texels per cell)
// All helpers accept precomputed LODs derived from a single per-fragment `log2`.
fn sample_noise_b_lod(p_cells: vec2<f32>, lod: f32) -> f32 {
    return textureSampleLevel(water_foam_tex, linear_repeat_samp, p_cells * 0.125, lod).b;
}

fn sample_noise_a_lod(p_cells: vec2<f32>, lod: f32) -> f32 {
    return textureSampleLevel(water_foam_tex, linear_repeat_samp, p_cells * 0.1, lod).a;
}

fn sample_noise_ba_lod(p_cells: vec2<f32>, lod: f32) -> vec2<f32> {
    return textureSampleLevel(water_foam_tex, linear_repeat_samp, p_cells * 0.125, lod).ba;
}

// Single-tap organic coastal foam sampling backed by `water_foam_tex` (256x256, 9 mips):
//   .x = delicate open-gap gossamer bubble-lace filaments (from .r/.b)
//   .y = billowy aerated frothy breaking-wave crest clouds + spray tendrils (from .g/.r)
// Multi-scale rotated call sites provide cross-axis breakup without doubling taps per scale.
fn sample_foam_organic_lod(
    p_cells: vec2<f32>,
    lod: f32,
    phase: f32,
) -> vec2<f32> {
    let uv = p_cells * 0.125 + vec2<f32>(0.014, -0.011) * phase;
    let s = textureSampleLevel(water_foam_tex, linear_repeat_samp, uv, lod);
    // Thin open-gap foam filaments box-filter down toward ~0.15 at higher mips
    // under grazing horizon angles; gently preserve crest & lace energy as mip
    // rises while keeping close-up (`lod <= 0.8`) foam 1:1 unchanged.
    let mip_gain = 1.0 + clamp(lod - 0.8, 0.0, 3.0) * 0.30;
    let lacy_web = clamp((s.r * 1.08 - 0.06 * (1.0 - s.b)) * mip_gain, 0.0, 1.0);
    let frothy_crest = clamp((s.g * 0.80 + s.r * 0.32) * mip_gain, 0.0, 1.0);
    return vec2<f32>(lacy_web, frothy_crest);
}

fn sample_foam_lace_lod(
    p_cells: vec2<f32>,
    lod: f32,
    phase: f32,
) -> f32 {
    let f = sample_foam_organic_lod(p_cells, lod, phase);
    return clamp(f.x * 0.68 + f.y * 0.42, 0.0, 1.0);
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = g.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

fn project_clip_to_uvz(clip: vec4<f32>) -> vec4<f32> {
    let inv_w = 1.0 / max(abs(clip.w), 1e-6);
    let ndc = clip.xy * inv_w;
    return vec4<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, clip.z * inv_w, clip.w);
}

fn project_world(pos: vec3<f32>) -> vec4<f32> {
    return project_clip_to_uvz(g.view_proj * vec4<f32>(pos, 1.0));
}

fn project_planar(pos: vec3<f32>) -> vec4<f32> {
    return project_clip_to_uvz(water_frame.planar_view_proj * vec4<f32>(pos, 1.0));
}

fn water_cascade_sun_visibility(
    world_pos: vec3<f32>,
    cam_dist: f32,
    ndl: f32,
    cascade: u32,
    pixel: vec2<u32>,
) -> f32 {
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
    let inv_depth = select(sun_shadow.normal_bias.z, sun_shadow.normal_bias.w, cascade == 1u);
    let depth_bias = select(
        sun_shadow.tuning.z + sun_shadow.tuning.w * (1.0 - ndl),
        (0.35 + 0.75 * (1.0 - ndl)) * inv_depth,
        inv_depth > 0.0,
    );
    let reference = projected.z - depth_bias;
    if (cascade == 1u || cam_dist > 600.0) {
        let vis = textureSampleCompareLevel(
            sun_shadow_tex, sun_shadow_samp,
            clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999)),
            i32(cascade), reference,
        );
        return mix(1.0, vis, sun_shadow.tuning.y);
    }
    let angle = water_pixel_hash(pixel) * 6.28318530718;
    let rot = vec2<f32>(cos(angle), sin(angle)) * (sun_shadow.tuning.x * 1.55 * 0.55);
    let s0 = textureSampleCompareLevel(
        sun_shadow_tex, sun_shadow_samp,
        clamp(uv + rot, vec2<f32>(0.001), vec2<f32>(0.999)),
        0, reference,
    );
    let s1 = textureSampleCompareLevel(
        sun_shadow_tex, sun_shadow_samp,
        clamp(uv - rot, vec2<f32>(0.001), vec2<f32>(0.999)),
        0, reference,
    );
    return mix(1.0, (s0 + s1) * 0.5, sun_shadow.tuning.y);
}

fn water_sun_visibility(world_pos: vec3<f32>, cam_dist: f32, ndl: f32, pixel: vec2<u32>) -> f32 {
    if (sun_shadow.tuning.y <= 0.0 || ndl <= 0.0 || cam_dist >= sun_shadow.splits.y) {
        return 1.0;
    }
    var visibility: f32;
    if (cam_dist < sun_shadow.splits.z) {
        visibility = water_cascade_sun_visibility(world_pos, cam_dist, ndl, 0u, pixel);
    } else if (cam_dist < sun_shadow.splits.x) {
        let cascade_blend = smoothstep(sun_shadow.splits.z, sun_shadow.splits.x, cam_dist);
        let v0 = water_cascade_sun_visibility(world_pos, cam_dist, ndl, 0u, pixel);
        let v1 = water_cascade_sun_visibility(world_pos, cam_dist, ndl, 1u, pixel);
        visibility = mix(v0, v1, cascade_blend);
    } else {
        visibility = water_cascade_sun_visibility(world_pos, cam_dist, ndl, 1u, pixel);
    }
    if (cam_dist >= sun_shadow.splits.w) {
        let fade = smoothstep(sun_shadow.splits.w, sun_shadow.splits.y, cam_dist);
        return mix(visibility, 1.0, fade);
    }
    return visibility;
}

// ============================================================================
// LEAN wave spectrum sampling & river two-phase flow advection
// ============================================================================

struct LeanWaveResult {
    slope_en: vec2<f32>,
    lost_var: f32,
    crest: f32,
};

// Rotates a 2D vector by orthonormal (dir, perp) basis: [dot(v, dir), dot(v, perp)].
fn to_basis(v: vec2<f32>, dir: vec2<f32>, perp: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(dot(v, dir), dot(v, perp));
}

fn from_basis(uv: vec2<f32>, dir: vec2<f32>, perp: vec2<f32>) -> vec2<f32> {
    return dir * uv.x + perp * uv.y;
}

const WAVE_LOG2_SCALE_0: f32 = 2.0703893; // log2(4.2)
const WAVE_LOG2_SCALE_1: f32 = 3.7548875; // log2(13.5)
const WAVE_LOG2_SCALE_2: f32 = 5.4594316; // log2(44.0)
const WAVE_LOG2_SCALE_3: f32 = 6.6865005; // log2(103.0)

// Two-phase constant-variance flow advection (period = 6.5 s) for rivers.
// Uses explicit isotropic `textureSampleLevel` to bypass 4x anisotropic expansion.
fn sample_lean_flow_layer(
    en: vec2<f32>,
    dir: vec2<f32>,
    perp: vec2<f32>,
    inv_scale: f32,
    lod: f32,
    flow_speed_mps: f32,
    t_anim: f32,
    phase_seed: vec2<f32>,
) -> vec4<f32> {
    let uv_base = to_basis(en, dir, perp) * inv_scale + phase_seed;

    let period = 6.5;
    let p0 = fract(t_anim / period);
    let p1 = fract(t_anim / period + 0.5);
    let w = abs(2.0 * p0 - 1.0);
    // Constant-variance normalization prevents periodic flat-out pulsing at w = 0.5.
    let inv_norm = inverseSqrt((1.0 - w) * (1.0 - w) + w * w);

    let adv0 = vec2<f32>((p0 - 0.5) * flow_speed_mps * period * inv_scale, 0.0);
    let adv1 = vec2<f32>((p1 - 0.5) * flow_speed_mps * period * inv_scale, 0.0);
    let s0 = textureSampleLevel(water_ripples_tex, linear_repeat_samp, uv_base - adv0, lod);
    let s1 = textureSampleLevel(
        water_ripples_tex,
        linear_repeat_samp,
        uv_base - adv1 + vec2<f32>(0.37, 0.61),
        lod,
    );

    let mean_slope = mix(s0.xy, s1.xy, w) * inv_norm;
    let second_mom = mix(s0.zw, s1.zw, w);
    return vec4<f32>(mean_slope, max(second_mom, mean_slope * mean_slope));
}

fn evaluate_lean_waves(
    en: vec2<f32>,
    w_dir: vec2<f32>,
    w_perp: vec2<f32>,
    breeze_lane: f32,
    wind_energy: f32,
    sea_energy: f32,
    water_shelter: f32,
    marine_mask: f32,
    is_river: bool,
    cam_dist: f32,
    base_wave_lod: f32,
    base_foam_lod: f32,
    t_anim: f32,
) -> LeanWaveResult {
    // Non-orthogonal layer axes rotated from orthonormal (w_dir, w_perp) using
    // exact compile-time unit sin/cos pairs (zero per-fragment `normalize()`).
    let d0 = w_dir;
    let p0 = w_perp;
    // +28.7 deg rotation
    let d1 = w_dir * 0.8771462 + w_perp * 0.4802235;
    let p1 = vec2<f32>(-d1.y, d1.x);
    // -37.3 deg rotation
    let d2 = w_dir * 0.7954735 - w_perp * 0.6059884;
    let p2 = vec2<f32>(-d2.y, d2.x);
    // +14.5 deg rotation for macro open-ocean rolling swell
    let d3 = w_dir * 0.9681476 + w_perp * 0.2503800;
    let p3 = vec2<f32>(-d3.y, d3.x);

    // Layer amplitudes (RMS slope) modulated by cat's-paw breeze lanes, wind,
    // sea state, and continuous marine fetch so oceans/fjords/bays carry smooth
    // rolling swells while sheltered alpine lakes stay serene and reflective.
    let calm_scale = mix(0.24, 1.0, breeze_lane);
    let open_swell_boost = 1.0 + marine_mask * (0.14 + 0.20 * max(sea_energy, wind_energy));
    let base_energy = (0.042 + 0.070 * wind_energy + 0.056 * sea_energy * water_shelter)
        * calm_scale
        * open_swell_boost;
    let a0 = base_energy * 0.56;
    let a1 = base_energy * 0.74 * (0.45 + 0.55 * water_shelter);
    let a2 = base_energy * 0.94 * water_shelter * water_shelter;
    let a3 = base_energy * 0.34 * marine_mask * water_shelter * water_shelter;

    // Exact 1x1 top-mip LEAN limit (E[s]=0, E[su^2+sv^2]=1.0) so mip-collapsed
    // layers contribute identical Cox-Munk slope variance without texture fetches.
    let lean_collapsed = vec4<f32>(0.0, 0.0, 0.5, 0.5);
    var m0 = lean_collapsed;
    var m1 = lean_collapsed;
    var m2 = lean_collapsed;
    var m3 = lean_collapsed;

    let lod0 = clamp(base_wave_lod - WAVE_LOG2_SCALE_0, 0.0, 8.0);
    let lod1 = clamp(base_wave_lod - WAVE_LOG2_SCALE_1, 0.0, 8.0);
    if (!OPEN_OCEAN_FAST && is_river) {
        if (cam_dist < 280.0 && lod0 < 7.5) {
            // Gentle meandering current axis derived from low-frequency river turbulence.
            let eddy_ang = (sample_noise_b_lod(en * (1.0 / 96.0), max(base_foam_lod - 6.5849625, 0.0)) - 0.5) * 1.1;
            let ce = cos(eddy_ang);
            let se = sin(eddy_ang);
            let r_dir = vec2<f32>(w_dir.x * ce - w_dir.y * se, w_dir.x * se + w_dir.y * ce);
            let r_perp = vec2<f32>(-r_dir.y, r_dir.x);
            let s0 = sample_lean_flow_layer(en, r_dir, r_perp, 1.0 / 4.2, lod0, 0.85, t_anim, vec2<f32>(0.0));
            m0 = mix(s0, lean_collapsed, smoothstep(180.0, 280.0, cam_dist));
        }
        if (cam_dist < 1100.0 && lod1 < 7.5) {
            let s1 = sample_lean_flow_layer(en, d1, p1, 1.0 / 13.5, lod1, 0.55, t_anim, vec2<f32>(0.29, 0.47));
            m1 = mix(s1, lean_collapsed, smoothstep(750.0, 1100.0, cam_dist));
        }
    } else {
        // Layer 0: 4.2 m capillary/chop (smoothly collapses into LEAN variance by 280 m)
        if (cam_dist < 280.0 && lod0 < 7.5) {
            let uv0 = to_basis(en, d0, p0) * (1.0 / 4.2) - vec2<f32>(0.092, 0.018) * t_anim;
            let s0 = textureSampleLevel(water_ripples_tex, linear_repeat_samp, uv0, lod0);
            m0 = mix(s0, lean_collapsed, smoothstep(180.0, 280.0, cam_dist));
        }
        // Layer 1: 13.5 m wind wavelets (smoothly collapses into LEAN variance by 1100 m)
        if (cam_dist < 1100.0 && lod1 < 7.5) {
            let uv1 = to_basis(en, d1, p1) * (1.0 / 13.5) - vec2<f32>(0.061, -0.011) * t_anim + vec2<f32>(0.31, 0.17);
            let s1 = textureSampleLevel(water_ripples_tex, linear_repeat_samp, uv1, lod1);
            m1 = mix(s1, lean_collapsed, smoothstep(750.0, 1100.0, cam_dist));
        }
        // Layer 2: 44.0 m primary gravity swell
        let lod2 = clamp(base_wave_lod - WAVE_LOG2_SCALE_2, 0.0, 8.0);
        if (lod2 < 7.5) {
            let uv2 = to_basis(en, d2, p2) * (1.0 / 44.0) - vec2<f32>(0.037, 0.009) * t_anim + vec2<f32>(0.59, 0.73);
            m2 = textureSampleLevel(water_ripples_tex, linear_repeat_samp, uv2, lod2);
        }
        // Layer 3: 103.0 m subtle macro open-ocean rolling swell (coprime scale)
        let lod3 = clamp(base_wave_lod - WAVE_LOG2_SCALE_3, 0.0, 8.0);
        if (marine_mask > 0.005 && lod3 < 7.5) {
            let uv3 = to_basis(en, d3, p3) * (1.0 / 103.0) - vec2<f32>(0.022, -0.005) * t_anim + vec2<f32>(0.13, 0.41);
            m3 = textureSampleLevel(water_ripples_tex, linear_repeat_samp, uv3, lod3);
        }
    }

    let s0_en = from_basis(m0.xy * a0, d0, p0);
    let s1_en = from_basis(m1.xy * a1, d1, p1);
    let s2_en = from_basis(m2.xy * a2, d2, p2);
    let s3_en = from_basis(m3.xy * a3, d3, p3);
    let slope_en = s0_en + s1_en + s2_en + s3_en;

    // Exact LEAN lost variance: hardware trilinear mip averages E[s] and E[s^2]
    // identically, so Var_lost = E[s^2] - E[s]^2 absorbs 100% of filtered energy.
    let v0 = a0 * a0 * 0.5 * (max(m0.z - m0.x * m0.x, 0.0) + max(m0.w - m0.y * m0.y, 0.0));
    let v1 = a1 * a1 * 0.5 * (max(m1.z - m1.x * m1.x, 0.0) + max(m1.w - m1.y * m1.y, 0.0));
    let v2 = a2 * a2 * 0.5 * (max(m2.z - m2.x * m2.x, 0.0) + max(m2.w - m2.y * m2.y, 0.0));
    let v3 = a3 * a3 * 0.5 * (max(m3.z - m3.x * m3.x, 0.0) + max(m3.w - m3.y * m3.y, 0.0));

    let crest_drive = dot(slope_en, w_dir) * 2.5
        + (m1.x * 0.22 + m2.x * 0.30 + m3.x * 0.14 * marine_mask) * (0.65 + 0.35 * marine_mask);
    let crest = clamp(0.46 + crest_drive, 0.0, 1.0);
    return LeanWaveResult(slope_en, v0 + v1 + v2 + v3, crest);
}

// ============================================================================
// 5-regime Beer-Lambert optical extinction & subsurface scattering
// ============================================================================

struct WaterOptics {
    sigma_rgb: vec3<f32>,       // spectral extinction in m^-1
    crest_tint: vec3<f32>,      // backlit wave-crest subsurface scatter tint
    f0: f32,                    // dielectric Fresnel reflectance at normal incidence
    caustics_gain: f32,         // shallow underwater caustic strength
};

fn resolve_water_optics(
    optics_class: u32,
    marine_mask: f32,
    is_river: bool,
    body_rgb: vec3<f32>,
) -> WaterOptics {
    if (OPEN_OCEAN_FAST) {
        return WaterOptics(
            vec3<f32>(0.40, 0.105, 0.072),
            mix(vec3<f32>(0.028, 0.30, 0.27), body_rgb * 1.75, 0.38),
            0.0204,
            0.0,
        );
    }
    // 1 = Tropical / Coral Lagoon (Bora Bora, Caribbean, Maldives)
    if (optics_class == 1u) {
        return WaterOptics(
            vec3<f32>(0.29, 0.034, 0.020),
            mix(vec3<f32>(0.07, 0.54, 0.56), body_rgb * 2.35, 0.35),
            0.0204,
            0.58,
        );
    }
    // 2 = Glacial Rock-Flour Alpine Lake (Lake Louise, Banff, turquoise tarns)
    if (optics_class == 2u) {
        return WaterOptics(
            vec3<f32>(0.52, 0.145, 0.175),
            mix(vec3<f32>(0.06, 0.32, 0.34), body_rgb * 1.6, 0.45),
            0.0220,
            0.22,
        );
    }
    // 0 = Sediment / Turbid / Tannin (Serengeti, Amazon, muddy lowland rivers)
    if (optics_class == 0u) {
        return WaterOptics(
            vec3<f32>(0.85, 0.92, 1.45),
            mix(vec3<f32>(0.10, 0.11, 0.05), body_rgb * 1.15, 0.55),
            0.0285,
            0.0,
        );
    }
    // 3 = Temperate mountain/inland rivers: clear translucent mineral-olive optics.
    if (is_river) {
        return WaterOptics(
            vec3<f32>(0.42, 0.165, 0.185),
            mix(vec3<f32>(0.038, 0.145, 0.125), body_rgb * 1.25, 0.32),
            0.0204,
            0.36,
        );
    }
    // 3 = Temperate: smoothly blend inland lake optics with open marine
    // ocean/harbor/fjord optics via `marine_mask` so sea-level bay/dock/ocean
    // OSM polygons never create an optical seam.
    let inland_sigma = vec3<f32>(0.48, 0.185, 0.155);
    let marine_sigma = vec3<f32>(0.40, 0.105, 0.072);
    let inland_crest = mix(vec3<f32>(0.025, 0.16, 0.13), body_rgb * 1.5, 0.45);
    let marine_crest = mix(vec3<f32>(0.028, 0.30, 0.27), body_rgb * 1.75, 0.38);
    return WaterOptics(
        mix(inland_sigma, marine_sigma, marine_mask),
        mix(inland_crest, marine_crest, marine_mask),
        0.0204,
        mix(0.28, 0.36, marine_mask),
    );
}

// 3D-validated shoreline proximity probe in metres for rocky sea cliffs,
// headlands, beaches, coral motus, offshore sea stacks, and calving glacier
// walls. Only accepts dry terrain strictly above water level within
// `max_reach_m` horizontally, so flat carved seabeds, downward chunk skirts,
// distant occluding foreground cliffs, and high bridge decks are rejected.
struct ShoreTapHit {
    dist_m: f32,
    uv: vec2<f32>,
    hit: bool,
    land_up: f32,
    enclosure: f32,
};

fn test_shore_tap(
    world_pos: vec3<f32>,
    c_center: vec4<f32>,
    c_east: vec4<f32>,
    c_north: vec4<f32>,
    up: vec3<f32>,
    clip_w: f32,
    near_z: f32,
    offset_en: vec2<f32>,
    max_rel_h: f32,
    min_land_up: f32,
    max_cliff_up: f32,
    full_dims_f: vec2<f32>,
    full_max_i: vec2<i32>,
) -> ShoreTapHit {
    let miss = ShoreTapHit(1000.0, vec2<f32>(0.0), false, 0.0, 0.0);
    let c_tap = c_center + c_east * offset_en.x + c_north * offset_en.y;
    if (c_tap.w <= 0.05) {
        return miss;
    }
    let uv = project_clip_to_uvz(c_tap).xy;
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998) {
        return miss;
    }
    // Sample full-resolution scene_depth_tex at exact texel center rather than
    // max-pooled Hi-Z mips: at grazing viewing angles over flat water, Hi-Z
    // max-depth pulls closer foreground rows onto higher screen rays and creates
    // horizontal scanline false-shoreline artifacts across open bays/fjords.
    let tap_px = clamp(vec2<i32>(floor(uv * full_dims_f)), vec2<i32>(0), full_max_i);
    let tap_d = textureLoad(scene_depth_tex, tap_px, 0);
    if (tap_d <= 1e-6) {
        return miss;
    }
    // Fast linear-Z rejection before inv_view_proj: any valid shore point
    // within max_rel_h horizontally and max_cliff_up vertically satisfies
    // |view_z(p_tap) - view_z(world_pos)| <= max_rel_h + max_cliff_up.
    let tap_scene_z = near_z / tap_d;
    if (abs(tap_scene_z - clip_w) > max_rel_h + max_cliff_up + 12.0) {
        return miss;
    }
    let tap_uv = (vec2<f32>(tap_px) + vec2<f32>(0.5)) * water_frame.screen_params.zw;
    let p_tap = reconstruct_world_pos(tap_uv, tap_d);
    let rel = p_tap - world_pos;
    let rel_up = dot(rel, up);
    if (rel_up > min_land_up && rel_up < max_cliff_up) {
        let rel_h = length(rel - up * rel_up);
        if (rel_h < max_rel_h) {
            return ShoreTapHit(rel_h, tap_uv, true, rel_up, 0.0);
        }
    }
    return miss;
}

fn probe_shore_fallback_4tap(
    world_pos: vec3<f32>,
    clip_pos: vec4<f32>,
    screen_uv: vec2<f32>,
    east: vec3<f32>,
    north: vec3<f32>,
    up: vec3<f32>,
    cam_dist: f32,
    footprint_m: f32,
    max_reach_m: f32,
    max_cliff_up: f32,
) -> ShoreTapHit {
    let clip_w = 1.0 / max(clip_pos.w, 1e-6);
    let near_z = max(clip_pos.z * clip_w, 1e-4);
    let c_center = vec4<f32>(
        (screen_uv.x * 2.0 - 1.0) * clip_w,
        (1.0 - screen_uv.y * 2.0) * clip_w,
        clip_pos.z * clip_w,
        clip_w,
    );
    let c_east = g.view_proj * vec4<f32>(east, 0.0);
    let c_north = g.view_proj * vec4<f32>(north, 0.0);
    let full_dims_f = max(water_frame.screen_params.xy, vec2<f32>(1.0));
    let full_max_i = max(vec2<i32>(full_dims_f) - vec2<i32>(1), vec2<i32>(0));
    let min_land_up = max(0.20, cam_dist * 0.00050);

    let r0 = clamp(max(8.0, footprint_m * 2.5), 8.0, max_reach_m * 0.55);
    let dirs = array<vec2<f32>, 4>(
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(-1.0, 0.0),
        vec2<f32>(0.0, -1.0),
    );
    var found = false;
    var best_dist = 1000.0;
    var best_uv = vec2<f32>(0.0);
    var best_land_up = 0.0;
    var hit_count = 0u;
    var dir_sum = vec2<f32>(0.0);
    for (var i = 0u; i < 4u; i += 1u) {
        let tap = test_shore_tap(
            world_pos, c_center, c_east, c_north, up, clip_w, near_z,
            dirs[i] * r0, max_reach_m + 12.0, min_land_up, max_cliff_up, full_dims_f, full_max_i,
        );
        if (tap.hit) {
            found = true;
            hit_count += 1u;
            dir_sum += dirs[i];
            best_land_up = max(best_land_up, tap.land_up);
            if (tap.dist_m < best_dist) {
                best_dist = tap.dist_m;
                best_uv = tap.uv;
            }
        }
    }
    if (!found) {
        return ShoreTapHit(1000.0, vec2<f32>(0.0), false, 0.0, 0.0);
    }
    var enclosure = 0.0;
    if (hit_count >= 2u) {
        let coherence = length(dir_sum) / f32(hit_count);
        enclosure = 1.0 - smoothstep(0.32, 0.76, coherence);
        if (hit_count >= 4u) {
            enclosure = max(enclosure, 0.85);
        }
    }
    return ShoreTapHit(min(best_dist, max_reach_m), best_uv, true, best_land_up, enclosure);
}

fn probe_shore_dist_m(
    world_pos: vec3<f32>,
    clip_pos: vec4<f32>,
    screen_uv: vec2<f32>,
    east: vec3<f32>,
    north: vec3<f32>,
    up: vec3<f32>,
    cam_dist: f32,
    footprint_m: f32,
    max_reach_m: f32,
    max_cliff_up: f32,
) -> ShoreTapHit {
    // Primary path: single bilinear lookup into the quarter-res Jump-Flood
    // shoreline SDF prepass (`shore_sdf_tex`), gated on valid SDF texels and
    // water lying on the dominant prepass plane so secondary-elevation mountain
    // lakes or terraced rivers cleanly fall back to local 3D depth probing.
    let sdf = textureSampleLevel(shore_sdf_tex, linear_clamp_samp, screen_uv, 0.0);
    var on_prepass_plane = true;
    if (water_frame.plane_origin_enabled.w > 0.5) {
        let d_plane = world_pos - water_frame.plane_origin_enabled.xyz;
        let r_earth = max(g.planet_center.w, 1000.0);
        let plane_dist = abs(
            dot(d_plane, water_frame.plane_normal_pad.xyz)
                + dot(d_plane, d_plane) / (2.0 * r_earth),
        );
        on_prepass_plane = plane_dist < 2.5;
    }
    if (sdf.a > 0.85 && on_prepass_plane) {
        if (sdf.r < max_reach_m) {
            return ShoreTapHit(
                sdf.r,
                screen_uv,
                true,
                min(sdf.b, max_cliff_up),
                clamp(sdf.g, 0.0, 1.0),
            );
        }
        return ShoreTapHit(1000.0, vec2<f32>(0.0), false, 0.0, 0.0);
    }
    // Fallback when prepass is disabled, on secondary-elevation water, or at
    // invalid bilinear boundaries.
    return probe_shore_fallback_4tap(
        world_pos, clip_pos, screen_uv, east, north, up,
        cam_dist, footprint_m, max_reach_m, max_cliff_up,
    );
}

// ============================================================================
// LOD-stable discrete world glitter facets (octave-crossfaded, zero popping)
// ============================================================================

fn evaluate_discrete_facets(
    en: vec2<f32>,
    s_h: vec2<f32>,
    breeze_lane: f32,
    t_anim: f32,
    cell_m: f32,
) -> f32 {
    let grid = en / cell_m;
    let id = floor(grid);
    let local = fract(grid);
    let rnd = hash22(id);
    // Jittered facet center inside cell + soft circular aperture.
    let center = vec2<f32>(0.22) + rnd * 0.56;
    let d = length(local - center);
    let mask = 1.0 - smoothstep(0.08, 0.34, d);
    if (mask <= 0.0) {
        return 0.0;
    }
    let phase = t_anim * (2.6 + 2.4 * rnd.x) + rnd.y * 6.2831853;
    let facet_slope = vec2<f32>(cos(phase), sin(phase * 1.13 + rnd.x * 3.14))
        * (0.045 + 0.145 * breeze_lane) * (0.55 + 0.75 * rnd.y);
    let diff = s_h - facet_slope;
    let sharp = exp(-dot(diff, diff) * 190.0);
    return sharp * mask;
}

// ============================================================================
// Procedural raindrop impact ripples & sea/lake/glacial ice evaluation
// ============================================================================

// 2-layer expanding concentric raindrop ring normal perturbation (~15 ALU, 0 extra textures).
fn raindrop_ripple_layer(p: vec2<f32>, t_anim: f32) -> vec2<f32> {
    let cell = floor(p);
    let local = fract(p);
    let rnd = hash22(cell);
    let period = 0.62 + 0.48 * rnd.x;
    let age = fract(t_anim / period + rnd.y);
    let center = vec2<f32>(0.24) + vec2<f32>(rnd.y, fract(rnd.x * 7.13)) * 0.52;
    let d_vec = local - center;
    let dist = length(d_vec);
    let dr = dist - age * 0.46;
    let env = exp(-dr * dr * 115.0) * (1.0 - age) * (1.0 - age) * smoothstep(0.0, 0.05, age);
    let slope_mag = sin(dr * 38.0) * env;
    return (d_vec / max(dist, 0.002)) * slope_mag;
}

fn evaluate_raindrop_ripples(en: vec2<f32>, t_anim: f32) -> vec2<f32> {
    let r0 = raindrop_ripple_layer(en * 1.82, t_anim);
    let en_rot = vec2<f32>(en.x * 0.8 - en.y * 0.6, en.x * 0.6 + en.y * 0.8);
    let r1 = raindrop_ripple_layer(en_rot * 2.78 + vec2<f32>(3.7, 5.1), t_anim * 1.17 + 0.37);
    return r0 * 0.60 + r1 * 0.48;
}

struct WaterIceResult {
    ice_mask: f32,
    snow_crust: f32,
    albedo: vec3<f32>,
    roughness: f32,
    submerged_glow: vec3<f32>,
    submerged_mask: f32,
    lead_calm: f32,
};

// Reuses `water_foam_tex` (.r/.g cellular Worley ridges, .b/.a smooth FBM) for
// marine pack-ice floes & leads, frozen lake clear black ice with thermal cracks
// & wind-swept snow drifts, and cold glacial rock-flour brash ice.
fn evaluate_water_ice(
    en: vec2<f32>,
    w_dir: vec2<f32>,
    w_perp: vec2<f32>,
    base_wave_lod: f32,
    cam_dist: f32,
    marine_mask: f32,
    is_lake: bool,
    sea_ice_budget: f32,
    inland_lake_ice: f32,
    glacial_brash_budget: f32,
) -> WaterIceResult {
    let marine_w = smoothstep(0.05, 0.25, marine_mask);
    let macro_scale = mix(256.0, 512.0, marine_w);
    let lod_macro = max(base_wave_lod - mix(8.0, 9.0, marine_w), 0.0);
    let s_macro = textureSampleLevel(
        water_foam_tex, linear_repeat_samp, en / macro_scale, lod_macro,
    );

    let en_rot = vec2<f32>(en.x * 0.8 - en.y * 0.6, en.x * 0.6 + en.y * 0.8);
    let med_scale = mix(72.0, 144.0, marine_w);
    let lod_med = max(base_wave_lod - mix(6.1699250, 7.1699250, marine_w), 0.0);
    let s_med = textureSampleLevel(
        water_foam_tex, linear_repeat_samp, en_rot / med_scale + vec2<f32>(0.31, 0.57), lod_med,
    );

    let drift_uv = vec2<f32>(
        dot(en, w_dir) * (1.0 / 220.0),
        dot(en, w_perp) * (1.0 / 75.0),
    ) + vec2<f32>(0.19, 0.43);
    let lod_drift = max(base_wave_lod - 6.2288187, 0.0);
    let s_drift = textureSampleLevel(
        water_foam_tex, linear_repeat_samp, drift_uv, lod_drift,
    ).ba;
    let drift_n = s_drift.x * 0.60 + s_drift.y * 0.40;

    var ice_mask = 0.0;
    var snow_crust = 0.0;
    var albedo = vec3<f32>(0.80, 0.88, 0.94);
    var roughness = 0.65;
    var submerged_glow = vec3<f32>(0.24, 0.64, 0.72);
    var submerged_mask = 0.0;
    var lead_calm = 0.0;

    // 1. Marine pack-ice floes separated by mirror-calm dark open-water leads,
    //    pale-turquoise submerged floe edges & upturned white pressure brash.
    if (sea_ice_budget > 0.01 && marine_mask > 0.05) {
        let lead_macro = max(s_macro.r, s_macro.g * 0.72);
        let lead_med = s_med.r * 0.72 + s_med.g * 0.28;
        let pack_patch = s_macro.b * 0.58 + s_med.a * 0.42;
        let floe_core = (1.0 - lead_macro * mix(1.0, 0.52, sea_ice_budget))
            * (0.72 + 0.28 * (1.0 - lead_med));
        let conc = clamp(
            floe_core * (0.58 + 0.42 * pack_patch) + (sea_ice_budget - 0.5) * 1.18,
            0.0,
            1.0,
        );
        let pack_gate = smoothstep(0.01, 0.12, sea_ice_budget) * marine_w;
        let pack_mask = smoothstep(0.46, 0.58, conc) * pack_gate;
        let floe_sub = smoothstep(0.35, 0.50, conc) * (1.0 - pack_mask) * pack_gate;
        let brash_rim = smoothstep(0.45, 0.54, conc) * (1.0 - smoothstep(0.57, 0.72, conc));
        let pressure_ridge = smoothstep(0.55, 0.88, lead_med)
            * smoothstep(0.55, 0.92, sea_ice_budget);
        let pressure_brash = clamp(max(brash_rim, pressure_ridge * 0.85), 0.0, 1.0);
        let floe_snow = clamp(
            0.50 + 0.42 * drift_n + clamp(g.weather1.y, 0.0, 1.0) * 0.28 + pressure_brash * 0.32,
            0.0,
            1.0,
        );
        let pack_base = mix(
            vec3<f32>(0.58, 0.74, 0.84),
            vec3<f32>(0.85, 0.90, 0.95),
            floe_snow,
        );
        albedo = mix(pack_base, vec3<f32>(0.94, 0.97, 0.99), pressure_brash * 0.85);
        ice_mask = pack_mask;
        snow_crust = floe_snow;
        roughness = mix(0.48, 0.84, floe_snow);
        submerged_glow = vec3<f32>(0.24, 0.64, 0.72);
        submerged_mask = floe_sub * 0.75;
        lead_calm = smoothstep(0.12, 0.65, sea_ice_budget) * 0.72 * marine_w;
    }

    // 2. Solid frozen inland lakes: glossy black/navy clear ice (roughness ~ 0.14),
    //    crisp bright white thermal pressure-fracture cracks, and wind-swept
    //    matte bright snow-crust drift patches.
    if (inland_lake_ice > 0.01 && is_lake && marine_mask < 0.05) {
        let edge_mod = (s_macro.b * 0.60 + s_med.b * 0.40 - 0.5) * 0.30;
        let lake_mask = smoothstep(0.08, 0.26, inland_lake_ice + edge_mod)
            * smoothstep(0.01, 0.12, inland_lake_ice);
        let crack_fade = 1.0 - smoothstep(260.0, 1600.0, cam_dist) * 0.65;
        let crack_major = smoothstep(0.66, 0.93, s_macro.r);
        let crack_minor = smoothstep(0.72, 0.96, s_med.g) * 0.75;
        let crack_cross = smoothstep(0.76, 0.96, s_macro.g) * 0.55;
        let crack_mask = clamp(max(crack_major, max(crack_minor, crack_cross)), 0.0, 1.0)
            * crack_fade;

        let snow_supply = clamp(
            g.weather1.y * 1.15 + smoothstep(-4.0, -14.0, g.weather0.x) * 0.30,
            0.0,
            1.0,
        );
        let drift_thresh = mix(0.84, 0.22, snow_supply);
        let lake_snow = smoothstep(drift_thresh, drift_thresh + 0.20, drift_n)
            * smoothstep(0.05, 0.25, snow_supply);

        let clear_ice = mix(
            vec3<f32>(0.014, 0.032, 0.058),
            vec3<f32>(0.030, 0.064, 0.102),
            s_med.b * 0.55 + 0.25,
        );
        var lake_albedo = mix(clear_ice, vec3<f32>(0.84, 0.91, 0.97), crack_mask * 0.88);
        lake_albedo = mix(lake_albedo, vec3<f32>(0.88, 0.92, 0.96), lake_snow * 0.92);
        let lake_rough = mix(mix(0.14, 0.46, crack_mask), 0.85, lake_snow);
        let lake_sub = smoothstep(-0.04, 0.10, inland_lake_ice + edge_mod)
            * (1.0 - lake_mask)
            * smoothstep(0.01, 0.15, inland_lake_ice)
            * 0.52;

        if (lake_mask > ice_mask) {
            ice_mask = lake_mask;
            snow_crust = lake_snow;
            albedo = lake_albedo;
            roughness = lake_rough;
        }
        if (lake_sub > submerged_mask) {
            submerged_mask = lake_sub;
            submerged_glow = vec3<f32>(0.22, 0.50, 0.62);
        }
    }

    // 3. Cold glacial rock-flour lakes: sparse floating glacial brash ice & mini icebergs.
    if (glacial_brash_budget > 0.01 && ice_mask < 0.95) {
        let brash_cell = (1.0 - s_med.r) * (1.0 - s_med.g * 0.55);
        let brash_cluster = smoothstep(0.42, 0.78, s_macro.b * 0.60 + s_med.a * 0.40);
        let brash_field = brash_cell * (0.45 + 0.55 * brash_cluster);
        let brash_thresh = mix(0.84, 0.62, glacial_brash_budget);
        let brash_mask = smoothstep(brash_thresh, brash_thresh + 0.07, brash_field)
            * (1.0 - ice_mask);
        let brash_sub = smoothstep(brash_thresh - 0.11, brash_thresh + 0.02, brash_field)
            * (1.0 - brash_mask)
            * (1.0 - ice_mask);
        if (brash_mask > 0.005) {
            let brash_albedo = mix(
                vec3<f32>(0.68, 0.88, 0.96),
                vec3<f32>(0.93, 0.97, 0.99),
                smoothstep(0.0, 0.65, brash_mask),
            );
            let w = brash_mask / max(ice_mask + brash_mask, 1e-4);
            albedo = mix(albedo, brash_albedo, w);
            snow_crust = mix(snow_crust, 0.72, w);
            roughness = mix(roughness, 0.58, w);
            ice_mask = clamp(ice_mask + brash_mask, 0.0, 1.0);
        }
        if (brash_sub * 0.70 > submerged_mask) {
            submerged_mask = brash_sub * 0.70;
            submerged_glow = vec3<f32>(0.32, 0.78, 0.88);
        }
    }

    return WaterIceResult(
        ice_mask, snow_crust, albedo, roughness, submerged_glow, submerged_mask, lead_calm,
    );
}

// ============================================================================
// Main Fragment Entry Point
// ============================================================================

@fragment
fn fs_water(in: WaterVsOut) -> @location(0) vec4<f32> {
    // Unconditional screen derivatives for LEAN mip gradients and footprint.
    let world_dx = dpdx(in.world_pos);
    let world_dy = dpdy(in.world_pos);

    let pixel_u = vec2<u32>(floor(in.clip.xy));
    if (WATER_ALLOW_DISCARD) {
        let a = in.fade;
        if (a < 1.0) {
            let pixel_noise = water_pixel_hash(pixel_u);
            let keep = select(pixel_noise >= 1.0 + a, pixel_noise < a, 0.0 <= a);
            if (!keep) {
                discard;
            }
        }
    }

    let water_kind = select(in.water_flags & 3u, 1u, OPEN_OCEAN_FAST);
    let optics_class = select((in.water_flags >> 2u) & 3u, 3u, OPEN_OCEAN_FAST);
    let is_ocean = OPEN_OCEAN_FAST || (water_kind <= 1u);
    let is_lake = !OPEN_OCEAN_FAST && (water_kind == 2u);
    let is_river = !OPEN_OCEAN_FAST && (water_kind == 3u);

    // Local gravity-aligned ENU basis on WGS84 ellipsoid (reuses radial length for elevation).
    let radial = in.world_pos - g.planet_center.xyz;
    let radial_len = max(length(radial), 1.0);
    let up = radial / radial_len;
    let water_elev_m = radial_len - g.planet_center.w;
    var east = vec3<f32>(-up.y, up.x, 0.0);
    if (dot(east, east) < 1e-8) {
        east = vec3<f32>(0.0, 1.0, 0.0);
    }
    east = normalize(east);
    let north = cross(up, east);

    let cam_dist = max(length(in.world_pos), 0.001);
    let view = -in.world_pos / cam_dist;
    let v_up = max(dot(view, up), 0.001);

    let full_dims = vec2<i32>(water_frame.screen_params.xy);
    let screen_uv = in.clip.xy * water_frame.screen_params.zw;
    let px = clamp(vec2<i32>(floor(in.clip.xy)), vec2<i32>(0), full_dims - vec2<i32>(1));

    // World-anchored coordinates (immune to 8192 m camera-origin wraps).
    // Precompute ONE `log2()` for all wave, breeze-lane, noise, caustic, and foam LODs.
    let mp = in.world_pos + g.material_origin.xyz;
    let en = vec2<f32>(dot(mp, east), dot(mp, north));
    let en_dx = vec2<f32>(dot(world_dx, east), dot(world_dx, north));
    let en_dy = vec2<f32>(dot(world_dy, east), dot(world_dy, north));
    let grad_x_sq = max(dot(en_dx, en_dx), 1e-12);
    let grad_y_sq = max(dot(en_dy, en_dy), 1e-12);
    let max_grad_sq = max(grad_x_sq, grad_y_sq);
    let min_grad_sq = min(grad_x_sq, grad_y_sq);
    // Cap major-axis foreshortening to 4x anisotropy so grazing horizon angles
    // preserve crisp water ripples and frothy coastal surf instead of collapsing
    // 2-3 mips early.
    let aniso_grad_sq = min(max_grad_sq, min_grad_sq * 4.0);
    let log2_foot = 0.5 * log2(aniso_grad_sq);
    let base_wave_lod = log2_foot + 8.0; // log2(256.0)
    let base_foam_lod = log2_foot + 5.0; // log2(32.0) for 8-cell B channel
    let base_foam_a_lod = log2_foot + 4.6780719; // log2(25.6) for 10-cell A channel
    let footprint_m = sqrt(aniso_grad_sq);
    let t_anim = fract(g.weather2.x / 65536.0) * 65536.0;

    // ------------------------------------------------------------------------
    // Stage 0: True scene_depth_tex contact & column depth fusion
    // ------------------------------------------------------------------------
    let depth_trust = select(1.0 - smoothstep(750.0, 1180.0, cam_dist), 0.0, OPEN_OCEAN_FAST);
    // Keep scene depth active out to 1200 m so aerial coastal beaches preserve
    // sloping seabed visibility, soft waterline feathering, and depth-based swash.
    let need_scene_depth = !OPEN_OCEAN_FAST && cam_dist < 1200.0;

    var z_geom = in.optical_depth_m;
    var slant_m = in.optical_depth_m / max(v_up, 0.25);
    var has_scene_bed = false;
    var p_bed_world = in.world_pos - up * in.optical_depth_m;

    if (!OPEN_OCEAN_FAST && need_scene_depth) {
        let scene_d = textureLoad(scene_depth_tex, px, 0);
        if (scene_d > 0.0 && scene_d < in.clip.z) {
            p_bed_world = reconstruct_world_pos(screen_uv, scene_d);
            z_geom = max(dot(in.world_pos - p_bed_world, up), 0.0);
            slant_m = max(length(p_bed_world) - cam_dist, 0.0);
            has_scene_bed = true;
        }
    }

    let bed_max_dist = select(650.0, 900.0, optics_class == 1u);
    let need_scene_color = !OPEN_OCEAN_FAST
        && has_scene_bed
        && cam_dist < max(bed_max_dist, 680.0)
        && (z_geom < 14.0 || in.optical_depth_m < 10.0);
    var scene_color_orig = vec3<f32>(0.0);
    if (!OPEN_OCEAN_FAST && need_scene_color) {
        scene_color_orig = max(textureLoad(scene_color_tex, px, 0).rgb, vec3<f32>(0.0));
    }

    // Only suppress genuine deep-water mis-carved flat beds far from shore
    // (optical_depth_m > 4.5 m with z_geom < 0.08 m); never suppress real
    // shallow sloping beaches (0.0..4.5 m).
    let synthetic_flat_bed =
        smoothstep(4.5, 6.5, in.optical_depth_m) * (1.0 - smoothstep(0.04, 0.08, z_geom));
    let bed_dist_fade = select(
        1.0 - smoothstep(350.0, 650.0, cam_dist),
        1.0 - smoothstep(500.0, 900.0, cam_dist),
        optics_class == 1u,
    );
    // Smoothly taper refracted seabed trust before the scene_color load depth
    // cutoff so deep water (> 14 m geom & > 10 m optical) transitions cleanly.
    let bed_load_fade = max(
        1.0 - smoothstep(10.5, 13.9, z_geom),
        1.0 - smoothstep(7.5, 9.9, in.optical_depth_m),
    );
    let effective_depth_trust = depth_trust * (1.0 - synthetic_flat_bed) * bed_dist_fade;
    let bed_color_trust = effective_depth_trust * bed_load_fade;
    let shore_feather_w = depth_trust
        * (1.0 - synthetic_flat_bed)
        * (1.0 - smoothstep(320.0, 680.0, cam_dist));

    let z_contact_scene = min(z_geom, slant_m * max(v_up, 0.25));
    let z_contact = select(
        in.optical_depth_m,
        mix(in.optical_depth_m, z_contact_scene, effective_depth_trust),
        has_scene_bed,
    );
    // Track true sloping seabed depth across shallow beaches (0..3.6 m); fuse
    // smoothly with vertex optical_depth_m offshore so deep lakes/fjords/oceans
    // achieve full Beer-Lambert optical extinction.
    let offshore = max(
        smoothstep(1.2, 3.6, z_contact),
        smoothstep(2.8, 6.5, in.optical_depth_m) * smoothstep(0.25, 1.2, z_contact),
    );
    let z_column_near = mix(z_contact, max(z_geom, in.optical_depth_m), offshore);
    let z_column = select(
        in.optical_depth_m,
        mix(in.optical_depth_m, z_column_near, effective_depth_trust),
        has_scene_bed,
    );

    // ------------------------------------------------------------------------
    // Stage 1: Meandering breeze lanes ("cat's-paws") & shore-lee calming
    // ------------------------------------------------------------------------
    let wind_2d = vec2<f32>(g.wind.x, g.wind.y);
    let wind_len = length(wind_2d);
    let w_dir = select(vec2<f32>(0.8211127, 0.5707661), wind_2d / max(wind_len, 1e-4), wind_len > 0.25);
    let w_perp = vec2<f32>(-w_dir.y, w_dir.x);
    let wind_energy = clamp((wind_len + g.wind.w * 0.25) / 16.0, 0.0, 1.0);
    let sea_energy = clamp(g.surface.y, 0.0, 1.0);

    // 1024 m low-frequency wander field bends wind lanes close-up (0 taps beyond 500 m).
    var en_bent = en;
    if (cam_dist < 500.0) {
        let wander_w = 1.0 - smoothstep(320.0, 500.0, cam_dist);
        let wander_lod = max(base_foam_lod - 10.0, 0.0);
        let wander = (sample_noise_ba_lod(en * (1.0 / 1024.0) + vec2<f32>(3.1, 7.4), wander_lod) - vec2<f32>(0.5))
            * (140.0 * wander_w);
        en_bent = en + wander;
    }
    // Single-tap 4:1 wind-elongated drifting lanes using decorrelated 2-octave FBM in .b/.a.
    let lane_uv = vec2<f32>(
        dot(en_bent, w_dir) * (1.0 / 360.0),
        dot(en_bent, w_perp) * (1.0 / 90.0),
    ) - vec2<f32>(0.0020, 0.0003) * t_anim;
    let lane_lod = max(base_foam_lod - 6.4918531, 0.0);
    let lane_ba = sample_noise_ba_lod(lane_uv, lane_lod);
    let breeze_shaped = smoothstep(0.24, 0.78, lane_ba.x * 0.64 + lane_ba.y * 0.30);
    let lee_depth = max(z_contact, 0.75 * (1.0 - effective_depth_trust));
    let shore_lee = smoothstep(0.15, 2.8, lee_depth);
    let breeze_lane = mix(0.16, 1.0, breeze_shaped) * mix(0.30, 1.0, shore_lee);

    let abs_lat = abs(up.z);
    // Hypersaline pink/coral/amber brine lagoons (e.g. Hutt Lagoon, Lake Hillier,
    // Laguna Colorada, Lake Natron) can sit at or below sea level; exclude them
    // from marine ocean coupling so they keep calm mirror brine optics with zero
    // ocean breaking surf or turquoise coastal shelf contamination.
    let is_saline_brine = !is_ocean
        && in.body_rgb.r > max(in.body_rgb.g, in.body_rgb.b) * 1.08;
    // Strictly sea-level non-saline bays/harbors/docks (<= 10 m) unify with
    // adjacent Ocean; inland, saline, and glacial mountain lakes stay sheltered.
    let coastal_level = select(
        1.0 - smoothstep(2.0, 10.0, max(water_elev_m, 0.0)),
        0.0,
        is_saline_brine,
    );
    let marine_mask = select(select(0.0, coastal_level, is_lake), 1.0, is_ocean);

    // Sheltered marsh/bog calmness: slightly dampen wave chop on dark humic/tannin
    // inland shallow ponds for realistic mirror-calm marsh reflections.
    let is_marsh_pond = optics_class == 0u && is_lake && marine_mask < 0.05;
    let breeze_eff = breeze_lane * select(1.0, 0.58, is_marsh_pond);
    let open_shelter = select(mix(0.50, 1.0, marine_mask), 0.38, is_river);
    let water_shelter = open_shelter * mix(0.45, 1.0, shore_lee) * select(1.0, 0.45, is_marsh_pond);

    // ------------------------------------------------------------------------
    // Stage 1B: Sea ice, frozen lakes & glacial brash (0 extra taps when warm)
    // ------------------------------------------------------------------------
    var ice = WaterIceResult(
        0.0, 0.0, vec3<f32>(0.80, 0.88, 0.94), 0.14, vec3<f32>(0.24, 0.64, 0.72), 0.0, 0.0,
    );
    if (!OPEN_OCEAN_FAST) {
        let sea_ice_budget = select(0.0, clamp(g.weather3.z, 0.0, 1.0), marine_mask > 0.05);
        let lake_freeze = select(
            0.0,
            smoothstep(-0.5, -6.5, g.weather0.x)
                * smoothstep(0.10, 0.45, g.weather1.y + smoothstep(-2.0, -10.0, g.weather0.x)),
            is_lake && marine_mask < 0.05,
        );
        let shore_ice_shelf = select(
            0.0,
            (1.0 - smoothstep(0.4, 3.0, z_contact)) * smoothstep(-0.5, -3.5, g.weather0.x),
            is_lake && marine_mask < 0.05 && z_contact < 3.0,
        );
        let inland_lake_ice = clamp(max(lake_freeze, shore_ice_shelf * 0.95), 0.0, 1.0);
        let glacial_brash_budget = select(
            0.0,
            smoothstep(4.0, -1.5, g.weather0.x) * 0.65,
            optics_class == 2u && g.weather0.x < 4.0,
        );
        let ice_budget = max(max(sea_ice_budget, inland_lake_ice), glacial_brash_budget);
        if (ice_budget > 0.01) {
            ice = evaluate_water_ice(
                en, w_dir, w_perp, base_wave_lod, cam_dist,
                marine_mask, is_lake, sea_ice_budget, inland_lake_ice, glacial_brash_budget,
            );
        }
    }
    let ice_mask = select(ice.ice_mask, 0.0, OPEN_OCEAN_FAST);
    let open_water_w = select(1.0 - ice_mask, 1.0, OPEN_OCEAN_FAST);
    let wave_damp = select(open_water_w * (1.0 - ice.lead_calm), 1.0, OPEN_OCEAN_FAST);

    // ------------------------------------------------------------------------
    // Stage 2: Quad-scale rotated LEAN wave spectrum, raindrop ripples & variance
    // ------------------------------------------------------------------------
    var waves = LeanWaveResult(vec2<f32>(0.0), 0.0, 0.46);
    if (OPEN_OCEAN_FAST || ice_mask < 0.995) {
        waves = evaluate_lean_waves(
            en, w_dir, w_perp,
            breeze_eff, wind_energy, sea_energy, water_shelter,
            marine_mask, is_river, cam_dist, base_wave_lod, base_foam_lod, t_anim,
        );
    }
    var wave_slope_en = waves.slope_en * wave_damp;
    let wave_lost_var = waves.lost_var * wave_damp * wave_damp;

    // Animated raindrop impact ripples on liquid water within 45 m (~15 ALU, 0 textures).
    if (!OPEN_OCEAN_FAST
        && g.weather0.w > 0.1
        && floor(g.weather2.z + 0.01) != 2.0
        && cam_dist < 45.0
        && ice_mask < 0.95) {
        let rain_fade = smoothstep(0.1, 1.5, g.weather0.w)
            * (1.0 - smoothstep(25.0, 45.0, cam_dist))
            * open_water_w;
        wave_slope_en += evaluate_raindrop_ripples(en, t_anim) * (0.075 * rain_fade);
    }

    let micro_sigma = (mix(0.014, 0.044, breeze_eff)
        + (0.024 * wind_energy + 0.014 * sea_energy * marine_mask) * water_shelter)
        * open_water_w;
    let ice_sigma = ice.roughness * ice.roughness * 0.65;
    let water_sigma2 = clamp(wave_lost_var + micro_sigma * micro_sigma, 0.00018, 0.44);
    let sigma2 = select(
        mix(water_sigma2, clamp(ice_sigma * ice_sigma, 0.00025, 0.44), ice_mask),
        water_sigma2,
        OPEN_OCEAN_FAST,
    );
    let sigma = sqrt(sigma2);

    let n_w = normalize(up - east * wave_slope_en.x - north * wave_slope_en.y);
    let ndv = max(dot(n_w, view), 0.0);

    // ------------------------------------------------------------------------
    // Lighting setup (aligned 100% with Checkpoint B Look-Dev uniform `ld`)
    // ------------------------------------------------------------------------
    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let local_weather_detail = 1.0 - smoothstep(48.0, 512.0, in.sample_pitch_m);

    let solar_alt = dot(up, sun_dir);
    let horizon_sun = smoothstep(-0.015, 0.025, solar_alt);
    let sun_height = max(solar_alt, 0.0);
    let daylight = smoothstep(0.035, 0.32, sun_height);
    let low_sun_col = vec3<f32>(2.15, 1.02, 0.42);
    let orbital_sun = mix(low_sun_col, vec3<f32>(2.26, 2.08, 1.72), daylight)
        * mix(0.68, 1.0, smoothstep(0.0, 0.20, sun_height))
        * horizon_sun;
    let lookdev_sun = ld.sun_color_intensity.rgb * ld.sun_color_intensity.w;
    let direct_color = mix(orbital_sun, lookdev_sun, local_weather_detail);
    let sun_vis_gate = mix(horizon_sun, ld.sun_color_intensity.w, local_weather_detail);

    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w) * local_weather_detail;
    let cloud_floor = mix(0.20, 0.34, local_overcast);
    let raw_cloud = cloud_sunlight(
        in.world_pos,
        local_weather_detail,
        mix(1.0, 0.36, local_overcast),
    );
    let cloud_shadow = max(
        mix(smoothstep(0.12, 0.92, raw_cloud), raw_cloud, local_overcast),
        cloud_floor,
    );
    var sun_vis = 1.0;
    if (cam_dist < sun_shadow.splits.y && sun_shadow.tuning.y > 0.0 && horizon_sun > 0.0) {
        sun_vis = water_sun_visibility(in.world_pos, cam_dist, sun_height * horizon_sun, pixel_u);
    }

    let day_fill = smoothstep(-0.10, 0.16, solar_alt);
    let twilight = smoothstep(-0.22, -0.015, solar_alt) * (1.0 - smoothstep(0.06, 0.28, solar_alt));
    let orbital_ambient = mix(vec3<f32>(0.020, 0.028, 0.058), g.ambient.rgb, day_fill)
        + twilight * vec3<f32>(0.022, 0.012, 0.044);
    var ambient = mix(orbital_ambient, ld.hemi_sky.rgb, local_weather_detail);
    let lunar_alt = dot(up, moon_dir);
    let moon_visibility = smoothstep(-0.01, 0.025, lunar_alt) * g.moon_dir.w;
    ambient += vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;

    // ------------------------------------------------------------------------
    // Stage 3: Refracted seabed + caustics + 5-regime RGB Beer-Lambert
    // ------------------------------------------------------------------------
    var water_body_rgb = in.body_rgb;
    var lagoon_reef_patch = 0.0;
    var lagoon_deepen = 0.0;
    var is_inland_clear_lake = false;
    var glacial_lake_w = 0.0;
    var glacial_plume_n = 0.5;
    if (!OPEN_OCEAN_FAST) {
        // Cold sub-polar / alpine glacial meltwater lake classification (e.g. Lago
        // Argentino at Perito Moreno, Lake Louise, Lake Pukaki, Patagonian/Alaskan
        // calving lakes). Warm temperate lakes (`temp >= 13.5 C` or low latitude),
        // rivers, pink saline lagoons, and muddy wetlands stay untouched.
        is_inland_clear_lake = is_lake && marine_mask < 0.05 && optics_class != 0u && !is_saline_brine;
        let glacial_cold_w = 1.0 - smoothstep(4.5, 13.5, g.weather0.x);
        let glacial_lat_w = smoothstep(0.71, 0.78, abs_lat);
        let glacial_snow_w = smoothstep(0.05, 0.35, g.weather1.y);
        let cold_glacial_prior = select(
            0.0,
            clamp(
                glacial_lat_w
                    * max(glacial_cold_w, glacial_snow_w * 0.85)
                    * smoothstep(40.0, 140.0, max(water_elev_m, 0.0)),
                0.0,
                1.0,
            ),
            is_inland_clear_lake && optics_class == 3u,
        );
        glacial_lake_w = select(
            cold_glacial_prior,
            1.0,
            is_inland_clear_lake && optics_class == 2u,
        );
        if (optics_class == 3u && is_river) {
            // Blend electric map-blue river tints toward natural clear mountain-river
            // olive-teal-mineral clarity with subtle organic channel variation.
            let channel_var = sample_noise_b_lod(en * (1.0 / 34.0) + vec2<f32>(6.4, 14.2), max(base_foam_lod - 5.0874628, 0.0)) * 0.62
                + sample_noise_a_lod(en * (1.0 / 11.0) + vec2<f32>(2.1, 8.7), max(base_foam_a_lod - 3.4594316, 0.0)) * 0.38;
            let river_mineral = mix(
                vec3<f32>(0.026, 0.082, 0.078),
                vec3<f32>(0.040, 0.110, 0.092),
                channel_var,
            );
            let river_in = vec3<f32>(
                in.body_rgb.r,
                in.body_rgb.g,
                min(in.body_rgb.b, max(in.body_rgb.g * 1.35, 0.09)),
            );
            water_body_rgb = mix(river_in, river_mineral, 0.72);
        } else if (optics_class == 1u) {
            // Organic coral-reef head / sand-channel depth variation (28 m + 92 m)
            // and natural azure-teal optical deepening across 1.5..14.0 m shelves.
            let reef_lod_92 = max(base_foam_lod - 6.5235620, 0.0);
            let reef_warp = (sample_noise_ba_lod(en * (1.0 / 92.0) + vec2<f32>(4.2, 9.1), reef_lod_92) - vec2<f32>(0.5)) * 18.0;
            let reef_en = en + reef_warp;
            let reef_macro = sample_noise_b_lod(reef_en * (1.0 / 92.0) + vec2<f32>(11.4, 6.8), reef_lod_92);
            let reef_detail = sample_noise_a_lod(reef_en * (1.0 / 28.0) + vec2<f32>(17.3, 3.7), max(base_foam_a_lod - 4.8073549, 0.0));
            lagoon_reef_patch = smoothstep(0.30, 0.78, reef_macro * 0.58 + reef_detail * 0.42);
            lagoon_deepen = smoothstep(1.5, 14.0, z_column);
            let shelf_zone = 1.0 - smoothstep(14.0, 28.0, z_column);
            let azure_teal_body = mix(
                vec3<f32>(0.014, 0.255, 0.310),
                vec3<f32>(0.008, 0.145, 0.275),
                lagoon_deepen,
            );
            let lagoon_mod = clamp(0.28 + lagoon_deepen * 0.48 + lagoon_reef_patch * 0.30, 0.0, 0.84) * shelf_zone;
            water_body_rgb = mix(in.body_rgb, azure_teal_body, lagoon_mod);
        } else if (optics_class == 3u && marine_mask > 0.005) {
            // Subtropical shallow bays & estuaries (e.g., Florida Bay adjacent to coastal
            // marshes) can carry bright tropical-clear vertex tints without true coral
            // reefs: gently tame excess neon cyan into natural jade-emerald shoals.
            let neon_cyan = smoothstep(0.16, 0.44, max(in.body_rgb.g, in.body_rgb.b))
                * smoothstep(2.4, 7.5, in.body_rgb.b / max(in.body_rgb.r, 0.004));
            if (neon_cyan > 0.005) {
                let shoal_var = sample_noise_b_lod(en * (1.0 / 64.0) + vec2<f32>(7.2, 13.5), max(base_foam_lod - 6.0, 0.0));
                let bay_deepen = smoothstep(1.2, 14.0, z_column);
                let subtrop_bay = mix(
                    mix(vec3<f32>(0.020, 0.118, 0.112), vec3<f32>(0.032, 0.155, 0.132), shoal_var),
                    vec3<f32>(0.010, 0.072, 0.125),
                    bay_deepen,
                );
                water_body_rgb = mix(in.body_rgb, subtrop_bay, neon_cyan * 0.82);
            }
        } else if (glacial_lake_w > 0.005) {
            // Suspended glacial rock-flour ("leche glaciar") cerulean-turquoise
            // scatter with broad organic meltwater silt plumes (1 tap).
            let plume_ba = sample_noise_ba_lod(en * (1.0 / 96.0) + vec2<f32>(8.3, 15.7), max(base_foam_lod - 6.5849625, 0.0));
            glacial_plume_n = plume_ba.x * 0.62 + plume_ba.y * 0.38;
            let glacial_flour = mix(
                vec3<f32>(0.028, 0.128, 0.162),
                vec3<f32>(0.064, 0.198, 0.220),
                glacial_plume_n,
            );
            if (optics_class == 2u) {
                // Preserve curated alpine catalog colors; add gentle organic silt variation.
                water_body_rgb = mix(in.body_rgb, glacial_flour, 0.18 * (0.4 + 0.6 * glacial_plume_n));
            } else {
                water_body_rgb = mix(in.body_rgb, glacial_flour, cold_glacial_prior * 0.78);
            }
        }
    }

    let optics = resolve_water_optics(optics_class, marine_mask, is_river, water_body_rgb);

    // Depth-validated seabed refraction (never bleeds foreground rocks/trees).
    // No arbitrary pre-darkening multiplier: physical Beer-Lambert extinction
    // and Fresnel reflectance naturally attenuate the real refracted seabed.
    var bed_rgb = scene_color_orig;
    if (!OPEN_OCEAN_FAST && need_scene_color && effective_depth_trust > 0.01 && cam_dist < 480.0) {
        let refr_scale = clamp(min(z_contact, 3.5) * 0.012 / max(cam_dist * 0.03 + 1.0, 1.0), 0.0, 0.025);
        let refr_uv = clamp(screen_uv + wave_slope_en * refr_scale, vec2<f32>(0.001), vec2<f32>(0.999));
        let refr_px = clamp(vec2<i32>(refr_uv * water_frame.screen_params.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
        let refr_d = textureLoad(scene_depth_tex, refr_px, 0);
        if (refr_d > 0.0 && refr_d < in.clip.z) {
            let p_refr = reconstruct_world_pos(refr_uv, refr_d);
            if (dot(in.world_pos - p_refr, up) > -0.05) {
                bed_rgb = max(
                    textureSampleLevel(scene_color_tex, linear_clamp_samp, refr_uv, 0.0).rgb,
                    vec3<f32>(0.0),
                );
            }
        }
    }

    // Subtle sunlit shallow underwater caustics across sunlit sandy beds (0.15..4.0 m).
    if (!OPEN_OCEAN_FAST
        && need_scene_color
        && bed_color_trust > 0.01
        && optics.caustics_gain > 0.0
        && z_contact < 4.5
        && cam_dist < 380.0
        && sun_height > 0.05) {
        let c_depth_w = smoothstep(0.08, 0.32, z_contact) * (1.0 - smoothstep(2.2, 4.4, z_contact));
        let c_dist_w = 1.0 - smoothstep(110.0, 360.0, cam_dist);
        let c_sun_w = smoothstep(0.05, 0.35, sun_height);
        let bed_mp = p_bed_world + g.material_origin.xyz;
        let bed_en = vec2<f32>(dot(bed_mp, east), dot(bed_mp, north));
        let c1_uv = (bed_en * 0.58 + vec2<f32>(t_anim * 0.13, -t_anim * 0.09)) * 0.125;
        let c2_uv = (bed_en * 0.84 - vec2<f32>(t_anim * 0.10, t_anim * 0.14)) * (1.0 / 12.0) + vec2<f32>(0.29, 0.43);
        let lod_c1 = max(log2_foot + 4.2141248, 0.0);
        let lod_c2 = max(log2_foot + 4.1634987, 0.0);
        let c1 = textureSampleLevel(water_foam_tex, linear_repeat_samp, c1_uv, lod_c1).r;
        let c2 = textureSampleLevel(water_foam_tex, linear_repeat_samp, c2_uv, lod_c2).g;
        let c_raw = clamp(c1 * c2 * 2.5, 0.0, 1.0);
        let caustic = c_raw * mix(1.0, c_raw, 0.45);
        // Physically multiplicative caustics: focused sunlight reflects off the
        // seabed's own albedo so bright white/golden sand shimmers naturally
        // while dark volcanic basalt and rocky beds stay authentically dark.
        let caustic_boost = caustic * optics.caustics_gain * bed_color_trust * c_depth_w * c_dist_w * c_sun_w
            * sun_vis * cloud_shadow * 0.65;
        bed_rgb *= vec3<f32>(1.0) + caustic_boost * vec3<f32>(0.92, 1.0, 0.96);
    }

    let body_sun = direct_color * (0.24 + 0.54 * sun_height) * sun_vis * cloud_shadow;
    let body_lit = water_body_rgb * (ambient * 1.15 + body_sun)
        + water_body_rgb * vec3<f32>(0.04, 0.06, 0.11) * moon_visibility;

    // Single 3D-validated shoreline proximity probe shared between ocean
    // shallow turquoise shelves, multi-band breaking surf, and cold glacial
    // calving margins. Gated below deep open-ocean bathymetry (< 39.5 m,
    // excluding legacy 40 m sentinel chunks) so open ocean pays 0 extra taps.
    let surf_dist_fade = 1.0 - smoothstep(1300.0, 2500.0, cam_dist);
    let shelf_dist_fade = 1.0 - smoothstep(1700.0, 3100.0, cam_dist);
    let coastal_probe_depth_cap = select(
        10.5,
        select(39.5, 22.0, optics_class == 1u),
        is_ocean,
    );
    let probe_depth_fade = select(
        1.0 - smoothstep(7.5, 10.5, in.optical_depth_m),
        select(
            1.0 - smoothstep(33.5, 39.5, in.optical_depth_m),
            1.0 - smoothstep(16.0, 22.0, in.optical_depth_m),
            optics_class == 1u,
        ),
        is_ocean,
    );
    let surf_active = !OPEN_OCEAN_FAST
        && marine_mask > 0.01
        && !is_saline_brine
        && optics_class != 0u
        && shelf_dist_fade > 0.005
        && in.optical_depth_m < coastal_probe_depth_cap;
    let glacial_dist_fade = 1.0 - smoothstep(1800.0, 4200.0, cam_dist);
    let glacial_probe_active = !OPEN_OCEAN_FAST
        && !surf_active
        && is_inland_clear_lake
        && glacial_dist_fade > 0.005
        && (optics_class == 2u || (abs_lat > 0.70 && g.weather0.x < 16.5));

    var coastal_shore_dist_m = 1000.0;
    var coastal_land_up = 0.0;
    var coastal_enclosure = 0.0;
    var glacial_shore_dist_m = 1000.0;
    var glacial_ice_wall_cue = 0.0;
    if (!OPEN_OCEAN_FAST && surf_active) {
        let coast_reach = select(24.0, 108.0, is_ocean);
        let coast_cliff_up = select(22.0, 58.0, is_ocean);
        let probe = probe_shore_dist_m(
            in.world_pos, in.clip, screen_uv, east, north, up,
            cam_dist, footprint_m, coast_reach, coast_cliff_up,
        );
        coastal_shore_dist_m = probe.dist_m;
        coastal_land_up = probe.land_up;
        coastal_enclosure = probe.enclosure;
    } else if (!OPEN_OCEAN_FAST && glacial_probe_active) {
        let probe = probe_shore_dist_m(
            in.world_pos, in.clip, screen_uv, east, north, up,
            cam_dist, footprint_m, 72.0, 88.0,
        );
        glacial_shore_dist_m = probe.dist_m;
        if (probe.hit) {
            // Locate exact calving-wall UV when the SDF prepass supplied distance.
            var wall_uv = probe.uv;
            if (all(wall_uv == screen_uv)) {
                let wall_probe = probe_shore_fallback_4tap(
                    in.world_pos, in.clip, screen_uv, east, north, up,
                    cam_dist, footprint_m, 72.0, 88.0,
                );
                if (wall_probe.hit) {
                    wall_uv = wall_probe.uv;
                }
            }
            // Single scene_color_tex tap on the hit shoreline distinguishes a
            // bright white/ice-blue calving glacier wall from dark rock/forest.
            let shore_col = max(
                textureSampleLevel(scene_color_tex, linear_clamp_samp, wall_uv, 0.0).rgb,
                vec3<f32>(0.0),
            );
            let shore_min_c = min(shore_col.r, min(shore_col.g, shore_col.b));
            let shore_cool = smoothstep(0.82, 1.02, shore_col.b / max(shore_col.r, 0.05));
            glacial_ice_wall_cue = smoothstep(0.24, 0.68, shore_min_c) * shore_cool;
        }
    }

    // Shared organic coastal warp & wave-set field (1 tap using decorrelated .ba channels,
    // reused by both the shallow-water turquoise shelf and Stage 7 breaking surf bands).
    var coast_swirl_a = 0.5;
    var coast_swirl_b = 0.5;
    let shallow_sandbar_swirl = surf_active
        && has_scene_bed
        && effective_depth_trust > 0.2
        && z_geom < 0.35
        && in.optical_depth_m < 2.2;
    let need_coast_swirl = !OPEN_OCEAN_FAST
        && ((surf_active && (coastal_shore_dist_m < 108.0 || shallow_sandbar_swirl))
            || (glacial_probe_active && glacial_shore_dist_m < 72.0));
    if (!OPEN_OCEAN_FAST && need_coast_swirl) {
        let swirl_ba = sample_noise_ba_lod(
            en * (1.0 / 36.0) + vec2<f32>(3.7, 9.2) - w_dir * (t_anim * 0.008),
            max(base_foam_lod - 5.1699250, 0.0),
        );
        coast_swirl_a = swirl_ba.y;
        coast_swirl_b = swirl_ba.x;
    }

    // Translucent shallow-water turquoise/emerald coastal shelf scatter: when
    // real refracted submerged sand is visible (`real_bed_trust` high), keep
    // volume scatter restrained so physical Beer-Lambert optics over the true
    // beach sand govern the gradient, smoothly rising as a gentle distant
    // fallback beyond `bed_dist_fade` for zero zoom-out pop.
    let real_bed_trust = select(0.0, bed_color_trust, need_scene_color);
    var coastal_shelf_scatter = vec3<f32>(0.0);
    if (!OPEN_OCEAN_FAST && surf_active && optics_class == 3u && coastal_shore_dist_m < 106.0) {
        let coast_warmth = smoothstep(1.0, 17.0, g.weather0.x);
        let shelf_reach_m = select(21.0, mix(58.0, 98.0, coast_warmth), is_ocean);
        let shelf_warp = select(
            (coast_swirl_a - 0.5) * 4.0,
            (coast_swirl_a - 0.5) * 6.5 + (coast_swirl_b - 0.5) * 12.0,
            is_ocean,
        );
        let shelf_dist = max(coastal_shore_dist_m + shelf_warp, 0.0);
        let u_shelf = clamp(shelf_dist / shelf_reach_m, 0.0, 1.0);
        // Gate shelf scatter by true 3D optical depth so elevated timber piers
        // extending into deep water (e.g. Santa Monica Pier) never produce
        // screen-space dilated cyan halo squares.
        let shelf_opt_gate = 1.0 - smoothstep(2.8, 8.5, in.optical_depth_m);
        let shallow_base = 1.0 - smoothstep(0.03, 0.98, u_shelf);
        let shallow_band = (shallow_base * mix(1.0, shallow_base, 0.18))
            * marine_mask
            * shelf_dist_fade
            * probe_depth_fade
            * shelf_opt_gate;
        if (shallow_band > 0.005) {
            let shoal_var = coast_swirl_a * 0.54 + coast_swirl_b * 0.46;
            let warm_inner = mix(vec3<f32>(0.020, 0.220, 0.232), vec3<f32>(0.036, 0.275, 0.268), shoal_var);
            let warm_outer = vec3<f32>(0.009, 0.112, 0.190);
            let cold_inner = mix(vec3<f32>(0.015, 0.120, 0.135), vec3<f32>(0.025, 0.156, 0.165), shoal_var);
            let cold_outer = vec3<f32>(0.008, 0.066, 0.122);
            let inner_teal = mix(cold_inner, warm_inner, coast_warmth);
            let outer_azure = mix(cold_outer, warm_outer, coast_warmth);
            var shelf_albedo = mix(inner_teal, outer_azure, smoothstep(0.14, 0.76, u_shelf));
            if (is_ocean) {
                // Distant-only sandy-aqua swash tint (suppressed whenever real
                // submerged beach sand is visible so white/golden/black sand
                // colors are never overwritten by synthetic paint).
                let swash_sand = (1.0 - smoothstep(0.02, 0.18, u_shelf))
                    * (0.45 + 0.55 * coast_warmth)
                    * (1.0 - real_bed_trust * 0.94);
                let sandy_swash_albedo = mix(
                    vec3<f32>(0.115, 0.215, 0.215),
                    vec3<f32>(0.195, 0.340, 0.312),
                    coast_warmth,
                );
                shelf_albedo = mix(shelf_albedo, sandy_swash_albedo, swash_sand * 0.65);
            }
            let shelf_irradiance = ambient * 1.08
                + direct_color * (0.24 + 0.76 * sun_height) * sun_vis * cloud_shadow;
            let view_clarity = 0.68 + 0.32 * v_up;
            let shelf_lit = shelf_albedo * shelf_irradiance * view_clarity
                + shelf_albedo * vec3<f32>(0.03, 0.05, 0.09) * moon_visibility;
            let distant_strength = select(0.24, mix(0.42, 0.60, coast_warmth), is_ocean);
            let near_strength = select(0.12, mix(0.16, 0.24, coast_warmth), is_ocean);
            let shelf_strength = mix(distant_strength, near_strength, real_bed_trust)
                * (1.0 - coastal_enclosure * 0.55);
            coastal_shelf_scatter = (shelf_lit - body_lit) * (shallow_band * shelf_strength);
        }
    }

    // Milky glacial rock-flour turquoise/cerulean scatter near calving glacier
    // walls and cold glacial lake shorelines.
    var glacial_margin_scatter = vec3<f32>(0.0);
    let glacial_margin_drive = select(
        clamp(glacial_lake_w * 0.72 + glacial_ice_wall_cue * 0.78, 0.0, 1.0),
        0.0,
        OPEN_OCEAN_FAST,
    );
    if (!OPEN_OCEAN_FAST && glacial_probe_active && glacial_shore_dist_m < 68.0 && glacial_margin_drive > 0.02) {
        let g_warp = (coast_swirl_a - 0.5) * 6.0 + (coast_swirl_b - 0.5) * 11.0;
        let g_dist = max(glacial_shore_dist_m + g_warp, 0.0);
        let g_margin = (1.0 - smoothstep(1.5, 58.0, g_dist)) * glacial_dist_fade * glacial_margin_drive;
        if (g_margin > 0.005) {
            let flour_albedo = mix(
                vec3<f32>(0.058, 0.195, 0.222),
                vec3<f32>(0.118, 0.285, 0.305),
                clamp(glacial_plume_n * 0.50 + glacial_ice_wall_cue * 0.50, 0.0, 1.0),
            );
            let g_irradiance = ambient * 1.10
                + direct_color * (0.22 + 0.78 * sun_height) * sun_vis * cloud_shadow;
            let g_lit = flour_albedo * g_irradiance * (0.72 + 0.28 * v_up)
                + flour_albedo * vec3<f32>(0.03, 0.05, 0.08) * moon_visibility;
            let g_blend = select(0.68, 0.36, optics_class == 2u);
            glacial_margin_scatter = (g_lit - body_lit) * (g_margin * g_blend);
        }
    }

    // Subtle warm sun-dappled pebble/gravel shallow banks on clear mountain rivers.
    var river_shallow_scatter = vec3<f32>(0.0);
    if (!OPEN_OCEAN_FAST && optics_class == 3u && is_river && has_scene_bed && z_contact < 1.35) {
        let river_shallow_fade = 1.0 - smoothstep(260.0, 900.0, cam_dist);
        let bank_shallow = (1.0 - smoothstep(0.16, 1.35, z_contact)) * river_shallow_fade;
        if (bank_shallow > 0.005) {
            let gravel_bar = sample_noise_b_lod(en * (1.0 / 9.5) + vec2<f32>(4.7, 11.3), max(base_foam_lod - 3.2479275, 0.0));
            let pebble_tex = sample_noise_a_lod(en * (1.0 / 1.45) + vec2<f32>(15.2, 6.8), max(base_foam_a_lod - 0.5360529, 0.0)) * 0.55
                + sample_noise_b_lod(en * (1.0 / 3.6) + vec2<f32>(8.1, 21.4), max(base_foam_lod - 1.8479969, 0.0)) * 0.45;
            let sun_dapple = smoothstep(
                0.28,
                0.82,
                sample_noise_a_lod(en * (1.0 / 6.2) - w_dir * (t_anim * 0.03) + vec2<f32>(12.9, 3.4), max(base_foam_a_lod - 2.6322682, 0.0)),
            );
            let pebble_albedo = mix(
                vec3<f32>(0.155, 0.145, 0.105),
                vec3<f32>(0.275, 0.245, 0.175),
                clamp(pebble_tex * 0.65 + gravel_bar * 0.35, 0.0, 1.0),
            );
            let river_bed_trans = exp(
                -optics.sigma_rgb * (z_contact * (1.0 + 1.0 / max(v_up, 0.35))),
            );
            let bank_irradiance = ambient * 1.05
                + direct_color * (0.28 + 0.72 * sun_height) * sun_vis * cloud_shadow * (0.78 + 0.38 * sun_dapple);
            let pebble_lit = pebble_albedo * bank_irradiance * river_bed_trans
                + pebble_albedo * vec3<f32>(0.02, 0.03, 0.04) * moon_visibility;
            river_shallow_scatter = (pebble_lit - body_lit) * (bank_shallow * 0.56);
        }
    }

    // Backlit subsurface wave-crest glow when viewing sunlit wave shoulders.
    let crest_shoulder = smoothstep(0.54, 0.96, waves.crest);
    let crest_dist_fade = 1.0 - smoothstep(900.0, 4600.0, cam_dist);
    var crest_scatter = vec3<f32>(0.0);
    if (crest_shoulder > 0.001 && crest_dist_fade > 0.001) {
        let bl = max(dot(-view, sun_dir), 0.0);
        let backlight = bl * bl * mix(1.0, bl, 0.40);
        crest_scatter = optics.crest_tint * direct_color * sun_vis * cloud_shadow
            * crest_shoulder
            * (0.04 + 0.44 * backlight)
            * (0.30 + 0.70 * (1.0 - ndv))
            * crest_dist_fade;
    }

    // Reuse vertex-rate aerial perspective for fine/mid meshes (sample_pitch_m <= 64 m)
    // and evaluate via the 3D froxel aerial LUT for coarse distant/orbital meshes.
    // Single-haze isolation: apply aerial perspective ONLY to underwater body /
    // coral sand / foam (scene_color_tex bed_rgb already carries opaque-pass
    // haze; reflections NEVER receive extra aerial perspective).
    var aerial_trans = in.aerial_trans_air.xyz;
    var aerial_inscatter = in.aerial_inscatter;
    var air_t = in.aerial_trans_air.w;
    if (in.sample_pitch_m > 64.0) {
        let aerial = sample_water_aerial_lut(in.world_pos, cam_dist, in.clip.xy, in.sample_pitch_m);
        aerial_trans = aerial.trans;
        aerial_inscatter = aerial.inscatter;
        air_t = aerial.air_t;
    }

    let body_raw = max(
        body_lit + coastal_shelf_scatter + glacial_margin_scatter + river_shallow_scatter + crest_scatter,
        vec3<f32>(0.0),
    );
    let body_hazed = body_raw * aerial_trans + aerial_inscatter;

    var underwater_rgb = body_hazed;
    if (!OPEN_OCEAN_FAST && optics_class == 1u) {
        let path_m = z_column * (1.0 + 1.0 / max(v_up, 0.35));
        // Tropical Coral Lagoon: luminous crystal turquoise sand channels woven
        // with deeper emerald-sapphire coral-reef patches (28 m + 92 m),
        // optically deepening toward azure-teal across 1.5..14.0 m and blending
        // smoothly to deep sapphire ocean beyond the barrier reef drop-off.
        let lagoon_shelf = max(
            1.0 - smoothstep(14.0, 28.0, z_column),
            (1.0 - smoothstep(14.0, 22.0, path_m)) * 0.92,
        );
        let bed_irradiance = ambient * 1.05
            + direct_color * (0.28 + 0.72 * sun_height) * sun_vis * cloud_shadow;
        let coral_sand_albedo = mix(
            vec3<f32>(0.68, 0.80, 0.77),
            vec3<f32>(0.22, 0.41, 0.39),
            lagoon_reef_patch * (0.48 + 0.30 * lagoon_deepen),
        );
        let coral_sand_lit = coral_sand_albedo * bed_irradiance
            + vec3<f32>(0.02, 0.03, 0.04) * moon_visibility;
        let coral_sand_hazed = coral_sand_lit * aerial_trans + aerial_inscatter;
        // Preserve real refracted submerged beach sand (`bed_rgb`) across the
        // shallow 0.0..3.5 m zone out to aerial distances (< 450 m); blend
        // smoothly into synthetic coral sand only further out or in deeper
        // optical beds as `bed_color_trust` fades.
        let near_bed_w = select(0.0, bed_color_trust, need_scene_color);
        let synth_blend = select(
            1.0,
            clamp(
                max(
                    max(
                        smoothstep(450.0, 850.0, cam_dist),
                        smoothstep(3.5, 8.5, z_column) * 0.85,
                    ),
                    1.0 - near_bed_w,
                ),
                0.0,
                1.0,
            ),
            need_scene_color,
        );
        let eff_bed = mix(bed_rgb, coral_sand_hazed, synth_blend);
        let lagoon_sigma = mix(
            optics.sigma_rgb,
            vec3<f32>(0.36, 0.072, 0.036),
            clamp(lagoon_deepen * 0.72 + lagoon_reef_patch * 0.22, 0.0, 1.0),
        );
        let lagoon_trans = exp(-lagoon_sigma * path_m);
        let eff_trans = lagoon_trans * max(near_bed_w, synth_blend * lagoon_shelf);
        underwater_rgb = eff_bed * eff_trans + body_hazed * (vec3<f32>(1.0) - eff_trans);
    } else if (!OPEN_OCEAN_FAST && need_scene_color && bed_color_trust > 0.001) {
        let path_m = z_column * (1.0 + 1.0 / max(v_up, 0.35));
        let trans_rgb = exp(-optics.sigma_rgb * path_m) * bed_color_trust;
        underwater_rgb = bed_rgb * trans_rgb + body_hazed * (vec3<f32>(1.0) - trans_rgb);
    }

    // ------------------------------------------------------------------------
    // Stage 4: Roughness-aware Schlick Fresnel & hybrid reflections
    //          (Tier A Planar -> Tier B Hi-Z SSR -> Tier C Sky)
    // ------------------------------------------------------------------------
    // Compute Fresnel before reflections so steep-angle pixels skip Hi-Z SSR
    // and multi-tap planar blur when reflection energy is minimal.
    let cos_eff = max(ndv, sigma * 1.15);
    let grazing = 1.0 - clamp(cos_eff, 0.0, 1.0);
    let g2 = grazing * grazing;
    let fresnel_raw = optics.f0 + (1.0 - optics.f0) * (g2 * g2 * grazing);
    // Damp specular Fresnel reflection at ultra-thin film depths (< 5 cm) so
    // grazing sky reflections never draw a bright white/blue hard lip on wet sand.
    let thin_film_w = select(
        1.0,
        mix(1.0, smoothstep(0.0, 0.055, z_geom), shore_feather_w),
        has_scene_bed,
    );
    let fresnel = fresnel_raw * thin_film_w;

    // Tier A: Planar mirror reflection when active & water point lies on reflected plane.
    // Evaluated first so fully covered pixels skip both sky-env and Hi-Z SSR lookups.
    var refl_planar = vec3<f32>(0.0);
    var planar_weight = 0.0;
    if (water_frame.plane_origin_enabled.w > 0.5) {
        let d_plane = in.world_pos - water_frame.plane_origin_enabled.xyz;
        let r_earth = max(g.planet_center.w, 1000.0);
        let plane_dist = abs(
            dot(d_plane, water_frame.plane_normal_pad.xyz)
                + dot(d_plane, d_plane) / (2.0 * r_earth),
        );
        let plane_w = 1.0 - smoothstep(1.5, 6.0, plane_dist);
        let planar_dist_fade = 1.0 - smoothstep(2800.0, 4200.0, cam_dist);
        if (plane_w > 0.005 && planar_dist_fade > 0.005) {
            let clip0 = water_frame.planar_view_proj * vec4<f32>(in.world_pos, 1.0);
            if (clip0.w > 0.0) {
                let p0 = project_clip_to_uvz(clip0);
                // Analytical UV derivative of planar projection along the uniform
                // plane normal eliminates a second full project_planar mat4x4 mul.
                let d_clip = water_frame.planar_view_proj
                    * vec4<f32>(water_frame.plane_normal_pad.xyz, 0.0);
                let raw_up_uv = vec2<f32>(
                    d_clip.x * clip0.w - clip0.x * d_clip.w,
                    -(d_clip.y * clip0.w - clip0.y * d_clip.w),
                );
                let up_len = length(raw_up_uv);
                let planar_up_uv = select(
                    vec2<f32>(0.0, 1.0),
                    raw_up_uv / max(up_len, 1e-6),
                    up_len > 1e-5,
                );
                let planar_right_uv = vec2<f32>(planar_up_uv.y, -planar_up_uv.x);

                var view_right = cross(view, up);
                let vr_len = length(view_right);
                view_right = select(east, view_right / max(vr_len, 1e-5), vr_len > 1e-4);
                let view_fwd = cross(up, view_right);

                let slope_right = dot(n_w - up, view_right);
                let slope_fwd = dot(n_w - up, view_fwd);
                // Damp animated wave UV perturbation at grazing view angles and
                // mid/far distances, converting suppressed sub-pixel ripple energy
                // into prefiltered planar mip roughness so reflected bridge trusses
                // and sunlit building facades stay silky instead of sparkling.
                let aniso_ratio = sqrt(min_grad_sq / max(max_grad_sq, 1e-10));
                let grazing_damp = clamp(aniso_ratio * 2.0, 0.22, 1.0);
                let dist_damp = 1.0 - smoothstep(140.0, 1200.0, cam_dist) * 0.65;
                let uv_damp = grazing_damp * dist_damp;
                let sway_x = clamp(slope_right * 0.11 * uv_damp / max(v_up + 0.35, 0.35), -0.028, 0.028);
                let lift = clamp(slope_fwd * 0.16 * uv_damp / max(v_up + 0.28, 0.28), -0.036, 0.036);
                let max_mip = f32(max(textureNumLevels(planar_refl_tex), 1u) - 1u);
                let eff_sigma = sigma
                    + (1.0 - uv_damp) * 0.045
                    + smoothstep(220.0, 1600.0, cam_dist) * 0.035;
                let spread = clamp(eff_sigma * 1.45 * 0.038, 0.0015, 0.026);
                let refl_lod = clamp(
                    0.75 + eff_sigma * 14.0 + smoothstep(220.0, 1400.0, cam_dist) * 0.85,
                    0.75,
                    min(max_mip, 4.0),
                );

                let uv_center = p0.xy + planar_right_uv * sway_x + planar_up_uv * lift;
                let edge = smoothstep(0.0, 0.05, uv_center.x) * smoothstep(0.0, 0.05, 1.0 - uv_center.x)
                    * smoothstep(0.0, 0.05, uv_center.y) * smoothstep(0.0, 0.05, 1.0 - uv_center.y);
                if (edge > 0.005) {
                    let tap_lod = max(refl_lod - 0.35, 0.65);
                    let tap_step = clamp(spread * 0.42, 0.001, 0.008);
                    let tap0 = clamp(uv_center - planar_up_uv * tap_step, vec2<f32>(0.002), vec2<f32>(0.998));
                    let tap1 = clamp(uv_center + planar_up_uv * tap_step, vec2<f32>(0.002), vec2<f32>(0.998));
                    let c0 = max(textureSampleLevel(planar_refl_tex, linear_clamp_samp, tap0, tap_lod).rgb, vec3<f32>(0.0));
                    let c1 = max(textureSampleLevel(planar_refl_tex, linear_clamp_samp, tap1, tap_lod).rgb, vec3<f32>(0.0));
                    let raw_planar = (c0 + c1) * 0.5;
                    // Gentle HDR knee suppresses residual 1-texel reflection fireflies
                    // while leaving normal sunlit facades and sky reflections linear.
                    let pluma = dot(raw_planar, vec3<f32>(0.2126, 0.7152, 0.0722));
                    let knee = select(1.0, (4.0 + (pluma - 4.0) / (1.0 + (pluma - 4.0) * 0.35)) / max(pluma, 1e-4), pluma > 4.0);
                    refl_planar = raw_planar * knee;
                    planar_weight = plane_w * edge * planar_dist_fade;
                }
            }
        }
    }

    var refl_final = refl_planar;
    if (planar_weight < 0.995) {
        // Tier C: Single roughness-tilted sky_environment_tex lookup (replaces dual
        // `sample_reflected_environment()` calls while preserving smooth horizon->zenith
        // roughness broadening across `sigma in [0.04, 0.28]`).
        let refl_dir = reflect(-view, n_w);
        let r_elev = max(dot(refl_dir, up), 0.0);
        let rough_sky_blend = smoothstep(0.04, 0.28, sigma);
        let env_tilt = rough_sky_blend * clamp(sigma * 1.4, 0.0, 0.55);
        let refl_env_dir = mix(refl_dir, up, env_tilt);
        var refl_sky = max(sample_reflected_environment(refl_env_dir), vec3<f32>(0.0));

        let sheltered_bank = select(0.36 * (1.0 - marine_mask), 0.44, is_river);
        if (sheltered_bank > 0.005) {
            // Wooded valley/bank occlusion tames bright open-horizon sky fallback
            // along low grazing reflection angles in inland lakes and rivers, while
            // sea-level harbor/bay basins blend seamlessly with open ocean.
            let bank_strength = sheltered_bank * (1.0 - smoothstep(1800.0, 9000.0, cam_dist));
            let bank_occ = mix(1.0, mix(0.40, 1.0, smoothstep(0.02, 0.24, r_elev)), bank_strength);
            refl_sky *= bank_occ;
        }

        // Tier B: Half-res precomputed Hi-Z SSR lookup (`water_ssr_tex`) with
        // distance-scaled wave-normal UV jitter so ripples dance crisply without
        // divergent DDA raymarching inside the monolithic water fragment shader.
        var refl_ssr_or_sky = refl_sky;
        let skip_ssr_snow_ice = ice_mask > 0.85 && ice.snow_crust > 0.45;
        if (planar_weight < 0.90 && fresnel > 0.065 && !skip_ssr_snow_ice) {
            var ssr_view_right = cross(view, up);
            let svr_len = length(ssr_view_right);
            ssr_view_right = select(east, ssr_view_right / max(svr_len, 1e-5), svr_len > 1e-4);
            let ssr_view_fwd = cross(up, ssr_view_right);
            let ssr_slope_right = dot(n_w - up, ssr_view_right);
            let ssr_slope_fwd = dot(n_w - up, ssr_view_fwd);
            let ssr_aniso = clamp(sqrt(min_grad_sq / max(max_grad_sq, 1e-10)) * 2.0, 0.25, 1.0);
            let ssr_jitter_scale = clamp(0.015 * ssr_aniso / max(v_up + 0.30, 0.30), 0.002, 0.022)
                * (1.0 - smoothstep(1600.0, 3800.0, cam_dist));
            let ssr_uv = clamp(
                screen_uv + vec2<f32>(ssr_slope_right, -abs(ssr_slope_fwd) * 0.45) * ssr_jitter_scale,
                vec2<f32>(0.002),
                vec2<f32>(0.998),
            );
            // 4-tap premultiplied diagonal tent filter smooths half-res SSR
            // hit/miss boundaries on thin bridge decks and distant towers.
            let ssr_texel = vec2<f32>(1.0) / max(vec2<f32>(textureDimensions(water_ssr_tex)), vec2<f32>(1.0));
            let ssr_o = ssr_texel * 0.85;
            let ssr_sample = (
                textureSampleLevel(water_ssr_tex, linear_clamp_samp, clamp(ssr_uv + vec2<f32>(-ssr_o.x, -ssr_o.y), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0)
                + textureSampleLevel(water_ssr_tex, linear_clamp_samp, clamp(ssr_uv + vec2<f32>( ssr_o.x, -ssr_o.y), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0)
                + textureSampleLevel(water_ssr_tex, linear_clamp_samp, clamp(ssr_uv + vec2<f32>(-ssr_o.x,  ssr_o.y), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0)
                + textureSampleLevel(water_ssr_tex, linear_clamp_samp, clamp(ssr_uv + vec2<f32>( ssr_o.x,  ssr_o.y), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0)
            ) * 0.25;
            if (ssr_sample.a > 1e-4) {
                let raw_ssr = max(ssr_sample.rgb / ssr_sample.a, vec3<f32>(0.0));
                let sluma = dot(raw_ssr, vec3<f32>(0.2126, 0.7152, 0.0722));
                let sknee = select(1.0, (4.0 + (sluma - 4.0) / (1.0 + (sluma - 4.0) * 0.35)) / max(sluma, 1e-4), sluma > 4.0);
                let ssr_col = raw_ssr * sknee;
                let ssr_fresnel_fade = smoothstep(0.065, 0.125, fresnel);
                refl_ssr_or_sky = mix(
                    refl_sky,
                    ssr_col,
                    clamp(ssr_sample.a * ssr_fresnel_fade, 0.0, 1.0),
                );
            }
        }

        refl_final = mix(refl_ssr_or_sky, refl_planar, planar_weight);
    }

    // ------------------------------------------------------------------------
    // Stage 5: Fresnel reflection blend
    // ------------------------------------------------------------------------
    let water_rgb = mix(underwater_rgb, refl_final, fresnel);

    // ------------------------------------------------------------------------
    // Stage 6: Cox-Munk slope-space sun glitter + discrete facets + low-sun column
    // ------------------------------------------------------------------------

    let sun_lit = sun_vis_gate * sun_vis * cloud_shadow;
    var glitter_rgb = vec3<f32>(0.0);
    if (sun_lit > 0.001 && ice_mask < 0.995) {
        let half_raw = view + sun_dir;
        let half_len = length(half_raw);
        if (half_len > 1e-4) {
            let h_vec = half_raw / half_len;
            let h_up = dot(h_vec, up);
            if (h_up > 0.005) {
                let s_h = vec2<f32>(-dot(h_vec, east) / h_up, -dot(h_vec, north) / h_up);
                let ds = s_h - wave_slope_en;
                let ds_sq = dot(ds, ds);

                // Broken low-sun glitter column stretches along view-sun meridian.
                let low_sun = 1.0 - smoothstep(0.08, 0.42, sun_height);
                let horiz_sun_2d = vec2<f32>(dot(sun_dir, east), dot(sun_dir, north));
                let hs_len = length(horiz_sun_2d);
                let col_dir = select(w_dir, horiz_sun_2d / max(hs_len, 1e-4), hs_len > 1e-3);
                let col_perp = vec2<f32>(-col_dir.y, col_dir.x);
                let ds_along = dot(ds, col_dir);
                let ds_cross = dot(ds, col_perp);

                let sig2_base = max(sigma2, 0.00035);
                let sig2_along = sig2_base * (1.0 + 1.85 * low_sun);
                let sig2_cross = sig2_base * (1.0 - 0.35 * low_sun);
                let cm_exp = 0.5 * (ds_along * ds_along / sig2_along + ds_cross * ds_cross / sig2_cross);

                var cox_munk = 0.0;
                if (cm_exp < 16.0) {
                    let p_slope = exp(-cm_exp) / (6.2831853 * sqrt(sig2_along * sig2_cross));
                    let vdh_cm = max(dot(view, h_vec), 0.08);
                    let h_up_clamped = max(h_up, 0.14);
                    let h_up2 = h_up_clamped * h_up_clamped;
                    cox_munk = min(p_slope / (4.0 * vdh_cm * h_up2 * h_up2), 28.0);
                }

                // LOD-stable discrete world facets strictly gated to the sun-glint cone.
                var discrete = 0.0;
                if (sun_lit > 0.01
                    && ds_sq < 12.0 * max(sigma2, 1e-4)
                    && cam_dist < 1800.0
                    && dot(s_h, s_h) < 0.30) {
                    let facet_dist_fade = 1.0 - smoothstep(350.0, 1800.0, cam_dist);
                    if (facet_dist_fade > 0.005) {
                        let log_cell = max(log2_foot + 1.6780719, -3.0588937);
                        let oct_f = floor(log_cell);
                        let oct_t = fract(log_cell);
                        let cell_a = exp2(oct_f);
                        let cell_b = cell_a * 2.0;
                        let f_a = evaluate_discrete_facets(en, s_h, breeze_lane, t_anim, cell_a);
                        let f_b = evaluate_discrete_facets(en, s_h, breeze_lane, t_anim, cell_b);
                        discrete = mix(f_a, f_b, oct_t) * (0.35 + 1.45 * breeze_lane) * facet_dist_fade * 5.2;
                    }
                }

                if (cox_munk > 0.0 || discrete > 0.0) {
                    let vdh = max(dot(view, h_vec), 0.08);
                    let f_sun_g = 1.0 - clamp(vdh, 0.0, 1.0);
                    let f_sun_g2 = f_sun_g * f_sun_g;
                    let f_sun = optics.f0 + (1.0 - optics.f0) * (f_sun_g2 * f_sun_g2 * f_sun_g);

                    let glow_warm = select(
                        vec3<f32>(1.0),
                        max(ld.sky_glow.rgb, vec3<f32>(0.0)) * 1.4,
                        dot(ld.sky_glow.rgb, vec3<f32>(1.0)) > 0.01,
                    );
                    let low_sun_tint = mix(vec3<f32>(1.0), glow_warm, 0.52 * low_sun);
                    var glitter = (cox_munk * 0.62 + discrete) * f_sun
                        * direct_color * low_sun_tint * sun_vis * cloud_shadow * air_t;
                    // Soft-compress grazing sun-column spikes into shimmering molten gold.
                    glitter = glitter / (vec3<f32>(1.0) + glitter * 0.24);
                    glitter_rgb += glitter * open_water_w * mix(0.20, 1.0, thin_film_w);
                }
            }
        }
    }

    // Restrained cool lunar glitter path at night.
    if (moon_visibility > 0.01 && ice_mask < 0.995) {
        let mh_raw = view + moon_dir;
        let mh_len = length(mh_raw);
        if (mh_len > 1e-4) {
            let mh = mh_raw / mh_len;
            let mh_up = dot(mh, up);
            if (mh_up > 0.05) {
                let s_mh = vec2<f32>(-dot(mh, east) / mh_up, -dot(mh, north) / mh_up);
                let dsm = s_mh - wave_slope_en;
                let sig2_m = max(sigma2, 0.0012);
                let moon_glint = exp(-0.5 * dot(dsm, dsm) / sig2_m) / (6.2831853 * sig2_m);
                glitter_rgb += min(moon_glint * 0.08, 1.6)
                    * vec3<f32>(0.070, 0.105, 0.195) * moon_visibility * air_t * open_water_w;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 7: Smooth shoreline feathering & exposure-adaptive coastal surf
    // ------------------------------------------------------------------------
    var shore_noise = 0.5;
    if (!OPEN_OCEAN_FAST
        && ((has_scene_bed && shore_feather_w > 0.005)
            || (surf_active && (coastal_shore_dist_m < 58.0 || (has_scene_bed && z_geom < 1.8)))
            || (glacial_probe_active && glacial_shore_dist_m < 16.0))) {
        let sn_ba = sample_noise_ba_lod(en * (1.0 / 5.2), max(base_foam_lod - 2.3785116, 0.0));
        shore_noise = sn_ba.x * 0.65 + sn_ba.y * 0.35;
    }
    // Gentle wave-swash micro-modulation over [0.0, 0.24 m]: vanishes cleanly at
    // exact z_geom == 0 so there are zero jagged noisy cutouts at the waterline.
    let swash_micro = (shore_noise - 0.5) * 0.045 * smoothstep(0.015, 0.12, z_geom);
    let shore_alpha_near = smoothstep(0.0, 0.24, max(z_geom + swash_micro, 0.0));
    let shore_alpha = select(
        1.0,
        mix(1.0, shore_alpha_near, shore_feather_w),
        !OPEN_OCEAN_FAST && need_scene_color,
    );

    var foam_mask = 0.0;
    let sea_wind = clamp(max(sea_energy, wind_energy * 0.92), 0.0, 1.0);
    // Exposure- and slope-adaptive coastal surf & swash:
    // - Sheltered turquoise inlets / sandbars (optics_class == 1u) and enclosed
    //   coves: whisper-thin glistening lapping edge (<= 0.34), preserving the
    //   sandbar-to-turquoise gradient unobstructed.
    // - Sheltered harbors/bays (!is_ocean): calm clean water, wind-gated only.
    // - Open surf beaches: asymmetrical breaking wave fronts (narrow frothy
    //   leading crest + translucent lacy receding backwash with zero solid floor)
    //   plus a soft thin lapping swash line right at the wet-sand edge.
    // - Steep rocky cliffs: energetic frothy surge & trailing spray against rock.
    if (!OPEN_OCEAN_FAST && surf_active && surf_dist_fade > 0.005) {
        let wind_surf = smoothstep(0.06, 0.56, sea_wind);
        let swell_drive = select(
            smoothstep(0.22, 0.68, sea_wind),
            mix(0.56, 1.0, wind_surf),
            is_ocean,
        ) * (1.0 - ice.lead_calm);
        let surf_reach_m = select(18.0, 50.0, is_ocean);

        // Combine full-res shoreline probe with true sloping beach depth `z_geom`
        // so flat gentle beaches & low sandbars locate the exact waterline without
        // flooding deeper flat harbors (e.g. Vancouver) with false foam.
        let valid_beach_depth = has_scene_bed && effective_depth_trust > 0.2 && z_geom < 1.8;
        let d_from_depth = 18.5 * z_geom / (1.0 + 0.18 * z_geom);
        let sandbar_fade = select(
            0.0,
            (1.0 - smoothstep(0.18, 0.32, z_geom))
                * (1.0 - smoothstep(1.4, 2.2, in.optical_depth_m)),
            valid_beach_depth && z_geom < 0.32 && in.optical_depth_m < 2.2,
        );
        let beach_refine_w = select(
            0.0,
            (1.0 - smoothstep(1.0, 1.8, z_geom))
                * (1.0 - smoothstep(3.2, 4.5, in.optical_depth_m)),
            valid_beach_depth && coastal_shore_dist_m < 42.0 && in.optical_depth_m < 4.5,
        );
        let refined_shore_dist = mix(
            coastal_shore_dist_m,
            min(coastal_shore_dist_m, d_from_depth),
            beach_refine_w,
        );

        // Gate screen-space shoreline surf by true 3D optical depth so elevated
        // wooden piers over deep water never trigger dilated foam squares,
        // while keeping steep cliffs and shallow beaches intact.
        let surf_opt_gate = select(
            1.0,
            max(
                1.0 - smoothstep(2.6, 6.8, in.optical_depth_m),
                smoothstep(4.5, 13.0, coastal_land_up) * (1.0 - smoothstep(10.0, 24.0, coastal_shore_dist_m)),
            ),
            is_ocean,
        );
        let shore_prox = max(
            (1.0 - smoothstep(surf_reach_m * 0.72, surf_reach_m, refined_shore_dist)) * surf_opt_gate,
            sandbar_fade,
        );
        // Narrow tropical barrier-reef crest breaker strictly at the outer reef
        // drop-off (depth 3.2..6.2 m with shallow reef crest `z_geom < 1.15 m`).
        let reef_crest_break = select(
            0.0,
            smoothstep(3.2, 4.4, in.optical_depth_m)
                * (1.0 - smoothstep(5.0, 6.2, in.optical_depth_m))
                * (1.0 - smoothstep(0.55, 1.15, z_geom))
                * smoothstep(0.16, 0.42, sea_wind),
            optics_class == 1u && is_ocean && has_scene_bed && synthetic_flat_bed < 0.35 && z_geom < 1.15,
        );
        let surf_zone_mask = max(shore_prox, reef_crest_break);

        var d_surf = 1000.0;
        if (refined_shore_dist < surf_reach_m) {
            d_surf = refined_shore_dist;
        } else if (sandbar_fade > 0.005) {
            d_surf = d_from_depth;
        } else if (reef_crest_break > 0.01) {
            d_surf = z_geom * 6.0;
        }

        if (d_surf < surf_reach_m && surf_zone_mask > 0.005) {
            // Classify coastal exposure & shore steepness continuously.
            let tropical_lagoon_w = select(
                0.0,
                1.0 - smoothstep(3.5, 9.0, in.optical_depth_m),
                optics_class == 1u,
            );
            let sheltered_w = clamp(
                max(tropical_lagoon_w * 0.90, coastal_enclosure * 0.90),
                0.0,
                1.0,
            );
            let open_exposure = select(0.0, clamp(1.0 - sheltered_w, 0.0, 1.0), is_ocean);
            let breaker_exposure = max(open_exposure, reef_crest_break * 0.80);
            let cliff_w = select(
                0.0,
                smoothstep(3.5, 13.0, coastal_land_up)
                    * (1.0 - smoothstep(12.0, 32.0, coastal_shore_dist_m))
                    * open_exposure,
                is_ocean,
            );

            let swirl_a = coast_swirl_a;
            let swirl_b = coast_swirl_b;
            let coast_warp_m = (shore_noise - 0.5) * 1.4
                + (swirl_a - 0.5) * 5.2
                + (swirl_b - 0.5) * 9.0;
            let swirl_en = en + vec2<f32>(swirl_a - 0.5, swirl_b - 0.5) * 7.2;
            // Longshore wave-set grouping breaks surf into organic overlapping arcs.
            let wave_set_a = smoothstep(0.18, 0.84, swirl_b * 0.64 + swirl_a * 0.36);
            let wave_set_b = smoothstep(0.32, 0.88, swirl_a * 0.54 + swirl_b * 0.46);

            // Multi-scale organic foam sampling (1 tap per active scale, non-orthogonal rotations):
            // .x = gossamer lacy web, .y = frothy crest.
            let lace_lod = smoothstep(140.0, 950.0, cam_dist);
            let foam_mid = sample_foam_organic_lod(
                swirl_en * (1.0 / 4.8) + w_dir * (t_anim * 0.05) + vec2<f32>(7.3, 3.1),
                max(base_foam_lod - 2.2630344, 0.0),
                t_anim * 0.85,
            );
            var foam_near = foam_mid;
            if (lace_lod < 0.99) {
                let swirl_rot_near = vec2<f32>(
                    swirl_en.x * 0.8660254 - swirl_en.y * 0.5,
                    swirl_en.x * 0.5 + swirl_en.y * 0.8660254,
                );
                foam_near = sample_foam_organic_lod(
                    swirl_rot_near * (1.0 / 1.75) + w_dir * (t_anim * 0.08),
                    max(base_foam_lod - 0.8073549, 0.0),
                    t_anim * 1.15,
                );
            }
            var foam_macro = foam_mid;
            if (lace_lod > 0.01) {
                let swirl_rot_macro = vec2<f32>(
                    swirl_en.x * 0.7954735 + swirl_en.y * 0.6059884,
                    -swirl_en.x * 0.6059884 + swirl_en.y * 0.7954735,
                );
                foam_macro = sample_foam_organic_lod(
                    swirl_rot_macro * (1.0 / 12.5) - w_perp * (t_anim * 0.03) + vec2<f32>(19.1, 11.7),
                    max(base_foam_lod - 3.6438562, 0.0),
                    t_anim * 0.55,
                );
            }
            let foam_blend = mix(
                foam_near * 0.60 + foam_mid * 0.40,
                foam_mid * 0.56 + foam_macro * 0.44,
                lace_lod,
            );
            let web_blend = mix(
                foam_mid,
                foam_macro * 0.68 + foam_mid * 0.32,
                lace_lod,
            );
            // Restrained far-aerial contrast lift strictly on breaking crests
            // (never boost lacy backwash gaps into chalky solid white bands).
            let aerial_crest_lift = smoothstep(550.0, 1800.0, cam_dist);
            let lacy_web = clamp(foam_blend.x * 0.72 + web_blend.x * 0.28, 0.0, 1.0);
            let frothy_crest = mix(
                foam_blend.y,
                clamp(foam_blend.y * 1.14 + 0.05, 0.0, 1.0),
                aerial_crest_lift,
            );

            // 1. Delicate wet-sand lapping swash lip right along the waterline:
            //    - Sheltered lagoons/sandbars: whisper-thin 0.3..1.6 m edge (<= 0.34)
            //    - Open surf beaches: soft 0.4..2.6 m translucent lacy lip (ZERO solid floor)
            let swash_warp = (shore_noise - 0.5) * 0.85 + (swirl_a - 0.5) * 1.65;
            let d_lip = max(d_surf + swash_warp * mix(0.45, 0.85, open_exposure), 0.0);
            let lip_width_m = mix(1.55, 2.75, open_exposure);
            let lip_pulse = 0.68 + 0.32 * sin(d_lip * 1.15 + t_anim * 1.45 + swirl_b * 3.8);
            let lip_env = smoothstep(-0.15, 0.35, d_surf + 0.15)
                * (1.0 - smoothstep(lip_width_m * 0.28, lip_width_m, d_lip))
                * lip_pulse;
            let lip_lacy = mix(0.04, 1.0, smoothstep(0.14, 0.82, lacy_web));
            let lip_gain = select(
                0.24 * swell_drive,
                mix(0.32, 0.78 * mix(0.74, 1.0, swell_drive), open_exposure),
                is_ocean,
            );
            let swash_lip_foam = lip_env * lip_lacy * lip_gain * (1.0 - cliff_w * 0.55);

            // 2. Asymmetrical shoreward-breaking surf fronts (open surf beaches):
            //    Sharp narrow frothy leading crest + wispy translucent lacy
            //    receding backwash sheet (ZERO opaque solid floor so clear water
            //    and golden submerged sand shine through between wave fronts).
            var breaker_foam = 0.0;
            if (is_ocean && breaker_exposure > 0.04) {
                let d_shoal = max(
                    d_surf + coast_warp_m * 0.68 - (lacy_web - 0.38) * 1.4,
                    0.0,
                );
                // Primary inner shorebreak train (3.0..25.0 m): shoaling wavelength
                // compresses gently near shore.
                let phase_inner = fract(
                    d_shoal * 0.062 + 0.12 * sqrt(d_shoal) + t_anim * 0.145 + swirl_b * 0.62,
                );
                let inner_zone = smoothstep(2.4, 5.2, d_shoal)
                    * (1.0 - smoothstep(18.5, 26.5, d_shoal))
                    * (0.35 + 0.65 * wave_set_a);
                let crest_a_env = smoothstep(0.08, 0.16, phase_inner)
                    * (1.0 - smoothstep(0.20, 0.34, phase_inner));
                let backwash_a_env = smoothstep(0.16, 0.28, phase_inner)
                    * (1.0 - smoothstep(0.32, 0.82, phase_inner));
                let crest_a = inner_zone * crest_a_env
                    * mix(0.10, 1.0, smoothstep(0.10, 0.72, frothy_crest))
                    * 0.96;
                let backwash_a = inner_zone * backwash_a_env
                    * (lacy_web * mix(1.0, lacy_web, 0.25))
                    * 0.46;

                // Secondary outer shoaling roller (17.0..44.0 m): intermittent wave sets.
                let phase_outer = fract(
                    d_shoal * 0.046 + t_anim * 0.105 + swirl_a * 0.55 + 0.41,
                );
                let outer_zone = smoothstep(16.5, 22.5, d_shoal)
                    * (1.0 - smoothstep(34.5, 45.0, d_shoal))
                    * wave_set_b;
                let crest_b_env = smoothstep(0.10, 0.18, phase_outer)
                    * (1.0 - smoothstep(0.22, 0.36, phase_outer));
                let backwash_b_env = smoothstep(0.18, 0.30, phase_outer)
                    * (1.0 - smoothstep(0.34, 0.78, phase_outer));
                let crest_b = outer_zone * crest_b_env
                    * mix(0.04, 1.0, smoothstep(0.16, 0.82, frothy_crest))
                    * 0.70;
                let backwash_b = outer_zone * backwash_b_env
                    * (lacy_web * mix(1.0, lacy_web, 0.45))
                    * 0.28;

                // Delicate gossamer foam streamers drifting between sets (purely lacy).
                let streamer_env = smoothstep(3.5, 9.0, d_surf)
                    * (1.0 - smoothstep(19.0, 34.0, d_shoal))
                    * smoothstep(0.34, 0.82, swirl_a * 0.54 + swirl_b * 0.46);
                let streamers = streamer_env * (lacy_web * mix(1.0, lacy_web, 0.65)) * 0.28;

                let beach_surf = clamp(
                    max(max(crest_a, crest_b), max(backwash_a, backwash_b))
                        + streamers * (1.0 - max(crest_a, crest_b) * 0.65),
                    0.0,
                    1.0,
                );
                breaker_foam = beach_surf * swell_drive * breaker_exposure * (1.0 - cliff_w * 0.65);
            }

            // 3. Steep rocky cliff / headland surge & lacy spray apron (Big Sur).
            var cliff_surge_foam = 0.0;
            if (cliff_w > 0.02) {
                let d_cliff = max(d_surf + coast_warp_m * 0.42, 0.0);
                let surge_pulse = 0.52 + 0.48 * sin(d_cliff * 0.58 + t_anim * 1.35 + swirl_a * 4.0);
                let core_surge = (1.0 - smoothstep(1.8, 7.2, d_cliff))
                    * surge_pulse
                    * mix(0.14, 1.0, smoothstep(0.10, 0.76, frothy_crest));
                let spray_apron = smoothstep(2.5, 6.5, d_cliff)
                    * (1.0 - smoothstep(10.5, 20.0, d_cliff))
                    * (lacy_web * mix(1.0, lacy_web, 0.35))
                    * (0.45 + 0.55 * wave_set_a)
                    * 0.52;
                cliff_surge_foam = clamp(max(core_surge * 0.88, spray_apron), 0.0, 1.0)
                    * swell_drive
                    * cliff_w;
            }

            let surf_raw = clamp(
                max(swash_lip_foam, max(breaker_foam, cliff_surge_foam)),
                0.0,
                1.0,
            );
            let max_foam_cap = select(
                0.30,
                mix(0.34, 0.84, max(breaker_exposure, cliff_w)),
                is_ocean,
            );
            let surf_foam = clamp(
                surf_raw * surf_dist_fade * probe_depth_fade * marine_mask * surf_zone_mask,
                0.0,
                max_foam_cap,
            );
            foam_mask = max(foam_mask, surf_foam);
        }
    } else if (!OPEN_OCEAN_FAST && glacial_probe_active && glacial_shore_dist_m < 14.5 && glacial_margin_drive > 0.05) {
        // Subtle crisp icy shoreline lap & floating brash rim hugging calving
        // glacier walls and cold glacial lake edges (no ocean roller bands).
        let lap_warp = (shore_noise - 0.5) * 1.4 + (coast_swirl_a - 0.5) * 3.2;
        let d_lap = max(glacial_shore_dist_m + lap_warp, 0.0);
        let lap_env = smoothstep(-0.4, 0.9, glacial_shore_dist_m + 0.5)
            * (1.0 - smoothstep(2.2, 11.5, d_lap));
        if (lap_env > 0.005) {
            let lap_lace = sample_foam_lace_lod(
                en * (1.0 / 3.4) + vec2<f32>(4.1, 9.7),
                max(base_foam_lod - 1.7655347, 0.0),
                t_anim * 0.42,
            );
            let aerial_lap = smoothstep(350.0, 1500.0, cam_dist);
            let lap_tex = mix(lap_lace, clamp(lap_lace * 1.35 + 0.16, 0.0, 1.0), aerial_lap);
            let lap_ripple = 0.70 + 0.30 * sin(d_lap * 1.35 + t_anim * 1.1 + coast_swirl_b * 3.0);
            let lap_gain = clamp(glacial_lake_w * 0.36 + glacial_ice_wall_cue * 0.52, 0.0, 0.72);
            let glacial_lap = clamp(
                lap_env * mix(0.28, 1.0, lap_tex) * lap_ripple * lap_gain * glacial_dist_fade,
                0.0,
                0.62,
            );
            foam_mask = max(foam_mask, glacial_lap);
        }
    } else if (!OPEN_OCEAN_FAST && is_river && has_scene_bed && z_contact < 0.30) {
        let riffle_dist_fade = 1.0 - smoothstep(140.0, 720.0, cam_dist);
        if (riffle_dist_fade > 0.005) {
            // Whisper-subtle rocky riffle froth strictly in shallow river margins.
            let riffle_lace = sample_foam_lace_lod(
                en * (1.0 / 0.95) - w_dir * (t_anim * 0.22),
                max(base_foam_lod + 0.0740006, 0.0),
                t_anim * 1.6,
            );
            let shallow_w = smoothstep(0.02, 0.08, z_contact) * (1.0 - smoothstep(0.16, 0.30, z_contact));
            foam_mask = max(foam_mask, clamp(shallow_w * riffle_lace * 0.34 * riffle_dist_fade, 0.0, 0.34));
        }
    }

    // Sparse, organic wind-driven open-ocean whitecaps strictly in higher wind/sea
    // states (never bright zig-zag stripes on calm swells).
    let whitecap_dist = 1.0 - smoothstep(320.0, 1400.0, cam_dist);
    let whitecap_activity = smoothstep(0.38, 0.90, sea_wind);
    let open_fetch = smoothstep(3.0, 14.0, z_column) * shore_lee;
    let whitecap_gate = marine_mask * open_fetch * whitecap_dist * whitecap_activity;
    if (whitecap_gate > 0.005) {
        let cap_thresh_lo = mix(0.92, 0.80, sea_wind);
        let cap_thresh_hi = mix(0.99, 0.94, sea_wind);
        let crest_break = smoothstep(cap_thresh_lo, cap_thresh_hi, waves.crest)
            * smoothstep(0.45, 0.86, breeze_lane);
        if (crest_break > 0.005) {
            let gust_cluster = smoothstep(
                0.48,
                0.86,
                sample_noise_b_lod(en_bent * (1.0 / 72.0) - w_dir * (t_anim * 0.015), max(base_foam_lod - 6.1699250, 0.0)),
            );
            if (gust_cluster > 0.005) {
                let cap_lace = sample_foam_lace_lod(
                    en * (1.0 / 2.8) - w_dir * (t_anim * 0.18) + vec2<f32>(11.4, 5.7),
                    max(base_foam_lod - 1.4854268, 0.0),
                    t_anim * 1.1,
                );
                let whitecap = crest_break * gust_cluster * mix(0.22, 1.0, cap_lace);
                let ocean_foam = clamp(whitecap * 0.56 * whitecap_gate, 0.0, 0.52);
                foam_mask = max(foam_mask, ocean_foam);
            }
        }
    }

    foam_mask *= open_water_w;
    var surface_rgb = water_rgb + glitter_rgb;
    if (!OPEN_OCEAN_FAST && ice.submerged_mask > 0.002) {
        let sub_irradiance = ambient * 1.08
            + direct_color * (0.24 + 0.76 * sun_height) * sun_vis * cloud_shadow;
        let sub_lit = ice.submerged_glow * sub_irradiance
            + ice.submerged_glow * vec3<f32>(0.03, 0.05, 0.08) * moon_visibility;
        let sub_hazed = sub_lit * aerial_trans + aerial_inscatter;
        surface_rgb = mix(surface_rgb, sub_hazed, ice.submerged_mask * (1.0 - fresnel * 0.65));
    }
    if (foam_mask > 0.002) {
        // Thin dissipating marine bubble veils read pale aerated seafoam-turquoise,
        // while thick breaking surf crests read crisp sunlit white.
        let marine_foam_albedo = mix(
            vec3<f32>(0.76, 0.91, 0.92),
            vec3<f32>(0.92, 0.94, 0.96),
            smoothstep(0.14, 0.62, foam_mask),
        );
        let inland_foam_albedo = mix(
            vec3<f32>(0.86, 0.89, 0.91),
            vec3<f32>(0.88, 0.95, 0.98),
            glacial_margin_drive,
        );
        let foam_albedo = mix(inland_foam_albedo, marine_foam_albedo, marine_mask);
        // Reflect warm crimson-coral/amber sunset sky glow on breaking coastal
        // surf during low sun & twilight while keeping midday surf crisp white.
        let foam_twilight = smoothstep(-0.11, -0.02, solar_alt)
            * (1.0 - smoothstep(0.08, 0.24, solar_alt))
            * local_weather_detail
            * (1.0 - local_overcast * 0.75);
        let foam_low_sun_tint = foam_twilight
            * mix(0.22, 0.56, smoothstep(-0.08, 0.04, solar_alt));
        let foam_ambient = mix(
            ambient,
            max(ambient, max(ld.fog_sun.rgb, ld.cloud_lit.rgb) * 0.85),
            foam_low_sun_tint,
        );
        let foam_lit = foam_albedo
            * (foam_ambient * 1.14 + direct_color * (0.18 + 0.82 * sun_height) * sun_vis * cloud_shadow)
            + foam_albedo * vec3<f32>(0.03, 0.04, 0.07) * moon_visibility;
        let foam_hazed = foam_lit * aerial_trans + aerial_inscatter;
        surface_rgb = mix(surface_rgb, foam_hazed, foam_mask);
    }
    if (!OPEN_OCEAN_FAST && ice_mask > 0.002) {
        let ice_irradiance = ambient * 1.12
            + direct_color * (0.16 + 0.84 * sun_height) * sun_vis * cloud_shadow;
        let ice_diff = ice.albedo * ice_irradiance
            + ice.albedo * vec3<f32>(0.03, 0.045, 0.08) * moon_visibility;
        let ice_diff_hazed = ice_diff * aerial_trans + aerial_inscatter;
        // Glossy clear black lake ice (roughness ~ 0.14) keeps crisp Fresnel reflections
        // and clean specular sheen; matte snow-crusted ice stays soft diffuse.
        let ice_gloss = 1.0 - smoothstep(0.14, 0.78, ice.roughness);
        let ice_fresnel = 0.024 + (1.0 - 0.024) * (g2 * g2 * grazing);
        let ice_refl_w = ice_fresnel * ice_gloss * (1.0 - ice.snow_crust * 0.92);
        var ice_spec = vec3<f32>(0.0);
        if (ice_gloss > 0.02 && sun_vis_gate > 0.001) {
            let h_ice = normalize(view + sun_dir);
            let ndh_ice = max(dot(up, h_ice), 0.0);
            let spec_exp = mix(24.0, 140.0, ice_gloss);
            ice_spec = direct_color * pow(ndh_ice, spec_exp)
                * (0.18 * ice_gloss * ice_fresnel * sun_vis * cloud_shadow * air_t);
        }
        let ice_final = mix(ice_diff_hazed, refl_final, ice_refl_w) + ice_spec;
        surface_rgb = mix(surface_rgb, ice_final, ice_mask);
    }

    let final_rgb = select(
        surface_rgb,
        mix(scene_color_orig, surface_rgb, shore_alpha),
        !OPEN_OCEAN_FAST && shore_alpha < 0.999,
    );
    return vec4<f32>(max(final_rgb, vec3<f32>(0.0)), 1.0);
}

// Froxel 3D aerial perspective LUT bindings on @group(0) @binding(8..=10).
// Concatenated into screen-space world/water/flora/ground-cover shaders after
// `aerial_perspective.wgsl`. When the LUT is populated (`trans.a > 0.5`) and
// observer altitude is below 25 km (where `high_alt_pitch_guard == 1.0`),
// replaces ~20 transcendentals/px with two hardware-trilinear 3D texture reads.

@group(0) @binding(8) var aerial_trans_lut: texture_3d<f32>;
@group(0) @binding(9) var aerial_inscatter_lut: texture_3d<f32>;
@group(0) @binding(10) var aerial_lut_samp: sampler;

const AERIAL_LUT_INV_DIST_SCALE: f32 = 1.0 / 40.0;
const AERIAL_LUT_INV_LOG_MAX: f32 = 1.0 / 8.7404966; // 1 / ln(1 + 250000 / 40)

fn apply_aerial_perspective_lut(
    color: vec3<f32>,
    position: vec3<f32>,
    clip_xy: vec2<f32>,
    sample_pitch_m: f32,
) -> vec3<f32> {
    let dist_sq = dot(position, position);
    if (dist_sq < 1e-6) {
        return color;
    }
    let distance_m = sqrt(dist_sq);
    // Clear-day foreground dead-zone fast return (< 35 m, visibility >= 18 km).
    if (distance_m < 35.0 && g.weather0.z >= 18000.0) {
        return color;
    }
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    // Below 25 km altitude, `high_alt_pitch_guard == 1.0` and `orbital_fade == 1.0`,
    // so aerial perspective depends strictly on view ray + distance (exact in froxel LUT).
    if (observer_height < 24500.0 && distance_m <= 250000.0) {
        let uv = clamp(clip_xy / max(g.viewport.xy, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
        let z = clamp(log(1.0 + distance_m * AERIAL_LUT_INV_DIST_SCALE) * AERIAL_LUT_INV_LOG_MAX, 0.0, 1.0);
        // Align texel centers for exact endpoint matching at z=0 and z=1.
        let dims = vec3<f32>(textureDimensions(aerial_trans_lut));
        let uvw = (vec3<f32>(uv, z) * (dims - vec3<f32>(1.0)) + vec3<f32>(0.5)) / dims;
        let trans = textureSampleLevel(aerial_trans_lut, aerial_lut_samp, uvw, 0.0);
        if (trans.a > 0.5) {
            let inscatter = textureSampleLevel(aerial_inscatter_lut, aerial_lut_samp, uvw, 0.0).rgb;
            return color * trans.rgb + inscatter;
        }
    }
    return apply_aerial_perspective(color, position, sample_pitch_m);
}

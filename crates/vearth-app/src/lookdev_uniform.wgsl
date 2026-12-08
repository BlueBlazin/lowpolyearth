// Unified CPU-evaluated Look-Dev atmosphere, sky, fog, lighting, cloud, and
// post-grade uniform (15 vec4<f32> = 240 bytes), bound at @group(0) @binding(7)
// inside `globals_bgl`.
struct LookDev {
    // rgb = linear sun irradiance / pi, w = sun_visible [0..1]
    sun_color_intensity: vec4<f32>,
    // rgb = linear zenith sky, w = exposure
    sky_zenith: vec4<f32>,
    // rgb = linear mid-dome bridge, w = glow_strength
    sky_mid: vec4<f32>,
    // rgb = linear sunward horizon, w = stars_strength
    sky_horizon_sun: vec4<f32>,
    // rgb = linear away-from-sun horizon, w = overcast [0..1]
    sky_horizon_away: vec4<f32>,
    // rgb = linear solar glow/corona, w = sun_elevation_sin
    sky_glow: vec4<f32>,
    // rgb = linear sunward aerial haze, w = fog_density (1/m)
    fog_sun: vec4<f32>,
    // rgb = linear away aerial haze, w = valley_mist_density (1/m)
    fog_away: vec4<f32>,
    // rgb = linear upper hemisphere ambient, w = valley_mist_scale_h_m
    hemi_sky: vec4<f32>,
    // rgb = linear lower hemisphere ground fill, w = ground_fill_ao
    hemi_ground: vec4<f32>,
    // rgb = warm landscape sun bounce, w = cloud_silver_strength
    bounce_color: vec4<f32>,
    // rgb = linear sunlit cloud top, w = bloom_strength
    cloud_lit: vec4<f32>,
    // rgb = linear luminous cloud shade, w = contrast
    cloud_shade: vec4<f32>,
    // rgb = cool shadow lift, w = saturation
    grade_lift: vec4<f32>,
    // rgb = warm highlight gain, w = shadow_toe_strength
    grade_gain: vec4<f32>,
};

@group(0) @binding(7) var<uniform> ld: LookDev;

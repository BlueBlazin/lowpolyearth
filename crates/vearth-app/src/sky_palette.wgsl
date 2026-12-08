// Shared by visible sky, reflected sky and the CPU horizon samples used for
// aerial perspective. Keeps low-sun horizons warm peach-gold instead of muddy
// olive-yellow, and keeps away-from-sun horizons crisp atmospheric blue-silver.
fn sunset_sky_grade(radiance: vec3<f32>, view_sine: f32, solar_sine: f32,
        cosine_gamma: f32, observer_height: f32,
        aerosol_optical_depth: f32, humidity: f32) -> vec3<f32> {
    let twilight = smoothstep(sin(radians(-6.0)), sin(radians(-1.0)), solar_sine)
        * (1.0 - smoothstep(sin(radians(3.0)), sin(radians(14.0)), solar_sine));
    let low_sky = 1.0 - smoothstep(sin(radians(1.5)), sin(radians(22.0)), max(view_sine, 0.0));
    let sunward = smoothstep(-0.15, 0.95, cosine_gamma);
    let surface = 1.0 - smoothstep(8000.0, 24000.0, max(observer_height, 0.0));
    let weather = 0.50 + 0.30 * smoothstep(0.025, 0.20, aerosol_optical_depth)
        + 0.20 * smoothstep(0.45, 0.90, humidity);
    let amount = twilight * low_sky * sunward * surface * weather;
    // Keep low-sun horizons luminous peach-rose toward the sun and cool Nordic
    // slate-blue away, neutralizing Hosek-Wilkie's narrow yellow-green horizon band.
    let warm_grade = mix(vec3<f32>(1.0), vec3<f32>(1.28, 0.88, 0.72), amount);
    let away = smoothstep(-0.35, 0.85, -cosine_gamma) * low_sky * twilight * surface;
    let cool_grade = mix(vec3<f32>(1.0), vec3<f32>(0.86, 0.90, 1.28), away * 0.78);
    var graded = radiance * warm_grade * cool_grade;
    let band = low_sky * twilight * surface;
    let luma = dot(graded, vec3<f32>(0.2126, 0.7152, 0.0722));
    let twilight_tint = mix(vec3<f32>(0.78, 0.88, 1.26), vec3<f32>(1.24, 0.88, 0.72), sunward);
    let balanced = vec3<f32>(luma) * twilight_tint;
    let yellow_chroma = clamp((min(graded.r, graded.g) - graded.b) / max(luma, 0.001), 0.0, 1.0);
    graded = mix(graded, balanced, band * clamp(0.32 + 0.54 * yellow_chroma, 0.0, 0.84));
    let green_excess = max(graded.g - 0.5 * (graded.r + graded.b), 0.0);
    graded.g -= green_excess * (0.72 * band);
    return graded;
}

@group(1) @binding(0) var sky_environment_output: texture_storage_2d<rgba16float, write>;

fn sky_env_hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + vec2<f32>(45.32));
    return fract(r.x * r.y);
}

fn sky_env_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = sky_env_hash21(i);
    let b = sky_env_hash21(i + vec2<f32>(1.0, 0.0));
    let c = sky_env_hash21(i + vec2<f32>(0.0, 1.0));
    let d = sky_env_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sky_env_cloud_fbm(p: vec2<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.55;
    var q = p;
    for (var i = 0u; i < 3u; i += 1u) {
        sum += amp * sky_env_noise2(q);
        q = vec2<f32>(q.x * 1.72 - q.y * 1.18, q.x * 1.18 + q.y * 1.72) + vec2<f32>(11.3, 6.7);
        amp *= 0.46;
    }
    return sum;
}

// Unified Checkpoint B 3-stop painterly sky gradient + subtle sunlit cloud-deck
// radiance locked to LookDev (`ld`) and `aerial_haze_color`, handing off to the
// spherical orbital clear-sky model above 12..32 km altitude.
fn sky_environment_radiance(direction: vec3<f32>, frame: mat3x3<f32>) -> vec3<f32> {
    let up = frame[2];
    let sun_dir = normalize(g.sun_dir.xyz);
    let observer_alt = max(length(g.planet_center.xyz) - g.planet_center.w, 0.0);
    let sky_conditions = vec3<f32>(observer_alt, g.surface.z, g.weather0.y);

    let up_el = clamp(dot(direction, up), 0.0, 1.0);
    let sun_dot = clamp(dot(direction, sun_dir), -1.0, 1.0);
    let sun_h = sun_dir - up * dot(sun_dir, up);
    let rd_h = direction - up * dot(direction, up);
    let az_cos = clamp(
        dot(rd_h, sun_h) / max(length(rd_h) * length(sun_h), 0.0001),
        -1.0,
        1.0,
    );
    let az_toward = smoothstep(-0.35, 0.85, az_cos);

    let horizon_col = mix(ld.sky_horizon_away.rgb, ld.sky_horizon_sun.rgb, az_toward);
    let t_low = smoothstep(0.0, 0.24, up_el);
    let t_hi = smoothstep(0.18, 0.78, up_el);
    var col = mix(horizon_col, ld.sky_mid.rgb, t_low);
    col = mix(col, ld.sky_zenith.rgb, t_hi);

    // Wide atmospheric solar glow + soft corona (water Cox-Munk handles crisp sun glint).
    let sun_vis = ld.sun_color_intensity.w;
    let glow_str = ld.sky_mid.w;
    if (sun_dot > 0.0 && sun_vis > 0.001) {
        let wide_glow = pow(sun_dot, 5.0) * 0.22 + pow(sun_dot, 24.0) * 0.40;
        let soft_core = pow(sun_dot, 96.0) * 0.65;
        col += ld.sky_glow.rgb * (wide_glow * glow_str + soft_core * sun_vis);
    }

    // Project the closed-form thermal inversion slab onto the lower sky dome so
    // water reflections and distant terrain share the same smog/dust/mist ceiling.
    col = apply_sky_inversion_dome(col, direction, up, sun_dir);

    // Exact horizon seam lock with `aerial_haze_color`.
    let haze_lock = aerial_haze_color(direction, up, sun_dir);
    col = mix(haze_lock, col, smoothstep(0.0, 0.075, up_el));

    // Analytic sunlit cloud-deck radiance modulated by low cloud fraction
    // (`g.weather5.x`) and total cover (`g.weather1.z`) without any volumetric march.
    let low_cloud = clamp(g.weather5.x, 0.0, 1.0);
    let cloud_cover = clamp(max(low_cloud, g.weather1.z * 0.85), 0.0, 1.0);
    let local_blend = 1.0 - smoothstep(12000.0, 32000.0, observer_alt);
    if (cloud_cover > 0.02 && local_blend > 0.005) {
        let plane_dist = 2400.0 / max(up_el, 0.055);
        let drift_en = vec2<f32>(dot(g.cloud_drift.xyz, frame[0]), dot(g.cloud_drift.xyz, frame[1]));
        let plane_uv = (vec2<f32>(dot(direction, frame[0]), dot(direction, frame[1])) * plane_dist + drift_en)
            * (1.0 / 6800.0);
        let n = sky_env_cloud_fbm(plane_uv);
        let thresh = mix(0.76, 0.20, cloud_cover);
        let deck_mask = smoothstep(thresh - 0.16, thresh + 0.22, n)
            * smoothstep(0.03, 0.22, up_el);
        // Thick raining decks darken cleanly; broken sunlit cumulus brightens reflections.
        let rain_dark = 1.0 - 0.48 * smoothstep(5.5, 13.0, g.weather5.w);
        let lit_mix = clamp(0.28 + 0.50 * az_toward + 0.25 * max(sun_dot, 0.0), 0.0, 1.0);
        let cloud_col = mix(ld.cloud_shade.rgb, ld.cloud_lit.rgb, lit_mix) * rain_dark;
        let deck_haze = mix(haze_lock, cloud_col, smoothstep(0.04, 0.24, up_el));
        col = mix(col, deck_haze, deck_mask * clamp(0.22 + cloud_cover * 0.65, 0.0, 0.82));
    }

    // Blend into spherical orbital clear-sky model above 12..32 km altitude.
    if (local_blend < 0.999) {
        let orbital = water_reflected_environment(
            direction,
            up,
            g.sun_dir.xyz,
            g.moon_dir.xyz,
            g.moon_dir.w,
            g.weather1.z,
            g.weather5.w,
            sky_conditions,
        );
        col = mix(orbital, col, local_blend);
    }

    return max(col, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8)
fn generate_sky_environment(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 128u || id.y >= 64u) {
        return;
    }
    let frame = sky_environment_frame();
    let direction = frame * sky_environment_decode(id.xy);
    let color = sky_environment_radiance(direction, frame);
    textureStore(sky_environment_output, vec2<i32>(id.xy), vec4<f32>(color, 1.0));
}

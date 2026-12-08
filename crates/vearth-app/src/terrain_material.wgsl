// Multi-scale painterly landscape terrain material & dedicated farmland shader.
//
// Invariants:
// - Standalone WGSL: never references `g: Globals`. All dynamic state is passed
//   explicitly via parameters so `tests/terrain_material.rs` validates and
//   executes this file independently.
// - Explicit derivatives only: every texture lookup uses `textureSampleLevel`
//   driven by precomputed isotropic base mip levels (`base_lod_1024`) from the
//   explicit `world_dx`/`world_dy` parameters (zero `textureSample` or
//   `textureSampleGrad` calls).
// - All soft-terrain normals derive exclusively from `landscape_slope_tex`
//   (exact central-difference heightfield slopes), eliminating scalar-noise
//   shimmer and mid/far Worley craters.

struct TerrainSurface {
    color: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    occlusion: f32,
    standing_cover: f32,
    terminator_break: f32,
    gloss_scale: f32,
};

// Branchless C1-smooth sine/cosine approximation over turns `t` (`t = 1.0` is 2*pi).
// Max error vs true sin/cos is < 0.0011 with zero SFU trig instructions.
fn fast_sin_turns(t: f32) -> f32 {
    let s = fract(t) * 2.0 - 1.0;
    let y = -4.0 * s * (1.0 - abs(s));
    return y * (0.775 + 0.225 * abs(y));
}

fn fast_cos_turns(t: f32) -> f32 {
    return fast_sin_turns(t + 0.25);
}

fn landscape_uv_warp(uv: vec2<f32>) -> vec2<f32> {
    return uv + vec2<f32>(
        fast_sin_turns(uv.y * 0.213) * 0.055 + fast_sin_turns((uv.x * 0.83 + uv.y * 1.17) * 0.137) * 0.038,
        fast_cos_turns(uv.x * 0.291) * 0.055 + fast_cos_turns((uv.x * 1.13 - uv.y * 0.87) * 0.163) * 0.038,
    );
}

// Base isotropic mip level for 1024x1024 landscape textures at unit (1 m) period.
// Callers subtract `log2(period_m)` per octave so a fragment runs one `log2()`
// instead of one per texture tap.
fn base_lod_1024(dx: vec2<f32>, dy: vec2<f32>) -> f32 {
    let max_sq = max(dot(dx, dx), dot(dy, dy));
    return 0.5 * log2(max(max_sq, 1e-12)) + 10.0;
}

// Isotropic mip level for 1024x1024 landscape textures sampled with `smooth_samp` (1x aniso).
fn iso_lod_1024(dx: vec2<f32>, dy: vec2<f32>) -> f32 {
    return max(0.0, base_lod_1024(dx, dy));
}

fn sample_noise_planar(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(landscape_noise_tex, smooth_samp, uv, iso_lod_1024(dx, dy));
}

fn sample_slope_planar(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(landscape_slope_tex, smooth_samp, uv, iso_lod_1024(dx, dy));
}

fn sample_noise_planar_lod(uv: vec2<f32>, base_lod: f32, log2_period: f32) -> vec4<f32> {
    return textureSampleLevel(landscape_noise_tex, smooth_samp, uv, max(0.0, base_lod - log2_period));
}

fn sample_slope_planar_lod(uv: vec2<f32>, base_lod: f32, log2_period: f32) -> vec4<f32> {
    return textureSampleLevel(landscape_slope_tex, smooth_samp, uv, max(0.0, base_lod - log2_period));
}

fn unrotate_2d(g_rot: vec2<f32>) -> vec2<f32> {
    // Inverse-rotate from basis (0.8, 0.6; -0.6, 0.8) back to (east, north).
    return vec2<f32>(g_rot.x * 0.8 - g_rot.y * 0.6, g_rot.x * 0.6 + g_rot.y * 0.8);
}

fn unrotate_2d_b(g_rot: vec2<f32>) -> vec2<f32> {
    // Inverse-rotate from ~61.2° basis (0.48175, 0.87631; -0.87631, 0.48175) back to (east, north).
    return vec2<f32>(
        g_rot.x * 0.48175367 - g_rot.y * 0.87630668,
        g_rot.x * 0.87630668 + g_rot.y * 0.48175367,
    );
}

fn unrotate_grad_2d(g_rot: vec2<f32>, east: vec3<f32>, north: vec3<f32>) -> vec3<f32> {
    let g = unrotate_2d(g_rot);
    return east * g.x + north * g.y;
}

fn unrotate_grad_2d_b(g_rot: vec2<f32>, east: vec3<f32>, north: vec3<f32>) -> vec3<f32> {
    let g = unrotate_2d_b(g_rot);
    return east * g.x + north * g.y;
}

fn sample_noise_wall_xz_lod(
    local_p: vec3<f32>,
    wall_eff_w: vec2<f32>,
    base_lod_zy: f32,
    base_lod_xy: f32,
    inv_u: f32,
    inv_v: f32,
    log2_period: f32,
    uv_bias: vec2<f32>,
) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    if (wall_eff_w.x > 0.0) {
        acc += textureSampleLevel(
            landscape_noise_tex,
            smooth_samp,
            vec2<f32>(local_p.z * inv_u, local_p.y * inv_v) + uv_bias,
            max(0.0, base_lod_zy - log2_period),
        ) * wall_eff_w.x;
    }
    if (wall_eff_w.y > 0.0) {
        acc += textureSampleLevel(
            landscape_noise_tex,
            smooth_samp,
            vec2<f32>(local_p.x * inv_u, local_p.y * inv_v) + uv_bias,
            max(0.0, base_lod_xy - log2_period),
        ) * wall_eff_w.y;
    }
    return acc;
}

fn sample_rock_gradient_iso_lod(
    local_p: vec3<f32>,
    base_lod_xz: f32,
    base_lod_zy: f32,
    base_lod_xy: f32,
    tri_eff_w: vec3<f32>,
    inv_period: f32,
    log2_period: f32,
    dip: f32,
    east: vec3<f32>,
    up: vec3<f32>,
    north: vec3<f32>,
    samp: sampler,
) -> mat2x4<f32> {
    // Column 0: blended RGBA sample (rg = tilt, b = lip/crack AO, a = block tone)
    // Column 1: world-space surface height gradient (xyz), w = upward ledge tilt
    // Wide horizontal rock-course aspect on vertical walls breaks vertical column
    // streaking and reinforces horizontal bedding planes.
    let inv_h = inv_period * 0.72;
    let inv_v = inv_period * 1.18;
    let wall_lod_offset = log2_period - 0.238787;

    var rgba = vec4<f32>(0.0);
    var grad = vec3<f32>(0.0);
    var up_tilt = 0.0;

    if (tri_eff_w.x > 0.0) {
        let uv_x = landscape_uv_warp(vec2<f32>(local_p.z * inv_h, (local_p.y + local_p.z * dip) * inv_v));
        let s = textureSampleLevel(rock_struct_tex, samp, uv_x, max(0.0, base_lod_zy - wall_lod_offset));
        let d = s.rg - vec2<f32>(0.5);
        rgba += s * tri_eff_w.x;
        grad += (north * (d.x * 0.78) + up * (d.y * 1.12)) * tri_eff_w.x;
        up_tilt += (d.y * 1.12) * tri_eff_w.x;
    }
    if (tri_eff_w.y > 0.0) {
        let uv_y = landscape_uv_warp(vec2<f32>(local_p.x, local_p.z) * inv_period);
        let s = textureSampleLevel(rock_struct_tex, samp, uv_y, max(0.0, base_lod_xz - log2_period));
        let d = s.rg - vec2<f32>(0.5);
        rgba += s * tri_eff_w.y;
        grad += (east * d.x + north * d.y) * tri_eff_w.y;
    }
    if (tri_eff_w.z > 0.0) {
        let uv_z = landscape_uv_warp(vec2<f32>(local_p.x * inv_h, (local_p.y + local_p.x * (dip * 1.15)) * inv_v));
        let s = textureSampleLevel(rock_struct_tex, samp, uv_z, max(0.0, base_lod_xy - wall_lod_offset));
        let d = s.rg - vec2<f32>(0.5);
        rgba += s * tri_eff_w.z;
        grad += (east * (d.x * 0.78) + up * (d.y * 1.12)) * tri_eff_w.z;
        up_tilt += (d.y * 1.12) * tri_eff_w.z;
    }
    return mat2x4<f32>(rgba, vec4<f32>(grad, up_tilt));
}

fn stratum_hash11(idx: f32) -> f32 {
    var p = fract(idx * 0.1031 + 0.3117);
    p *= p + 33.33;
    p *= p + p;
    return fract(p) - 0.5;
}

fn terrain_stratum_band(y_m: f32, period_m: f32, phase_shift: f32) -> vec2<f32> {
    // Returns (band_tone in [-0.5, 0.5], ledge_step_slope in [-1.0, 1.0])
    let q = y_m / period_m + phase_shift;
    let idx = floor(q);
    let f = fract(q);
    let h0 = stratum_hash11(idx);
    let h1 = stratum_hash11(idx + 1.0);
    // Flat sedimentary bed transitioning sharply at the contact (0.80..0.98).
    let contact_t = smoothstep(0.80, 0.98, f);
    let band_val = mix(h0, h1, contact_t);
    // Crisp stepped ledge impulse concentrated at the bedding contact.
    let step_pulse = smoothstep(0.76, 0.87, f) * (1.0 - smoothstep(0.89, 0.99, f));
    let ledge_slope = step_pulse * (h1 - h0) * 2.2;
    return vec2<f32>(band_val, ledge_slope);
}

struct SubSurface {
    color: vec3<f32>,
    grad: vec3<f32>,
    ao: f32,
    roughness: f32,
    gloss_scale: f32,
    standing_cover: f32,
};

// Dedicated marsh / swamp / peatland sub-biome (Family 1 sub 1 / WETLAND=70):
// ~72% lush multi-layered golden-olive sawgrass / emerald-olive marsh sedge /
// dried-straw reed prairie woven with ~28% narrow sinuous meandering dark
// olive-amber sloughs & scattered peat pools bordered by soft mossy reed banks.
// Reuses already-fetched noise & slope vectors (0 extra texture taps).
fn wetland_surface_material(
    base_color: vec3<f32>,
    slope: f32,
    n_macro: vec4<f32>,
    n_macro_mix: vec4<f32>,
    n_mid: vec4<f32>,
    n_grain: vec4<f32>,
    n_micro: vec4<f32>,
    g_giant: vec2<f32>,
    g_broad: vec2<f32>,
    g_mid: vec2<f32>,
    g_clump: vec2<f32>,
    g_hummock: vec2<f32>,
    g_turf_mound: vec2<f32>,
    g_micro: vec2<f32>,
    east: vec3<f32>,
    north: vec3<f32>,
    broad_vis: f32,
    macro_vis: f32,
    mid_vis: f32,
    clump_vis: f32,
    micro_vis: f32,
    gentle_close: f32,
    climate_env: vec4<f32>,
) -> SubSurface {
    let flat_slope = 1.0 - smoothstep(0.05, 0.18, slope);
    // Carve narrow sinuous meandering slough ribbons & small scattered peat pools
    // (~25-30% open dark olive-amber water) instead of flooding the entire marsh.
    let channel_warp = (n_macro_mix.r - 0.5) * 0.58 + (n_mid.g - 0.5) * 0.26;
    let meander_a = 1.0 - abs(fract(n_macro.g * 1.55 + channel_warp + 2.0) * 2.0 - 1.0);
    let meander_b_base = 1.0 - abs(n_mid.r * 2.0 - 1.0);
    let meander_b = meander_b_base * meander_b_base;
    let slough_ribbon = clamp(meander_a * 0.86 + meander_b * 0.24 * macro_vis, 0.0, 1.0);
    let peat_basin = clamp(
        0.46 + (0.5 - n_macro_mix.r) * 1.50 + (0.5 - n_mid.g) * 0.95,
        0.0,
        1.0,
    );
    let moisture = clamp(climate_env.z * 0.60 + climate_env.w * 0.40, 0.0, 1.0);
    let slough_field = clamp(
        max(slough_ribbon, peat_basin * (0.86 + 0.14 * moisture)),
        0.0,
        1.0,
    );
    let pool_mask = smoothstep(0.68, 0.84, slough_field) * flat_slope;
    let bank_collar = smoothstep(0.58, 0.72, slough_field)
        * (1.0 - pool_mask) * flat_slope;

    // Lush Sawgrass Prairie (~72%): sunlit golden-olive sawgrass crests,
    // rich emerald-olive marsh sedge hollows, warm dried-straw seasonal reed patches,
    // and high-frequency tufted blade speckle.
    let tussock_mound = smoothstep(
        0.20,
        0.78,
        (1.0 - n_mid.a) * 0.50 + (1.0 - n_grain.a) * 0.50 * mid_vis + (1.0 - mid_vis) * 0.25,
    );
    let sedge_hollow = vec3<f32>(0.038, 0.072, 0.022);
    let sawgrass_crest = vec3<f32>(0.115, 0.148, 0.036);
    let reed_straw = vec3<f32>(0.155, 0.132, 0.052);
    let straw_field = clamp(
        0.5 + (n_macro_mix.g - 0.5) * 1.65 + (n_mid.b - 0.5) * 0.90 + (n_grain.b - 0.5) * 0.55 * mid_vis,
        0.0,
        1.0,
    );
    let blade_speckle = clamp(
        0.5
            + (n_grain.b - 0.5) * (0.68 * mid_vis)
            + (n_micro.b - 0.5) * (0.54 * micro_vis),
        0.0,
        1.0,
    );
    var prairie_col = mix(sedge_hollow, sawgrass_crest, clamp(0.28 + 0.72 * tussock_mound, 0.0, 1.0));
    prairie_col = mix(
        prairie_col,
        reed_straw,
        smoothstep(0.52, 0.86, straw_field) * (0.35 + 0.55 * tussock_mound),
    );
    prairie_col *= 0.78 + 0.44 * blade_speckle;
    let base_prairie = mix(prairie_col, base_color * (0.84 + 0.34 * tussock_mound), 0.18);

    // Soft dark-olive mossy/reed-collar bank + narrow dark olive-tea / peat-amber sloughs.
    let reed_bank_col = vec3<f32>(0.028, 0.046, 0.018) * (0.78 + 0.44 * n_grain.r);
    let warm_marsh = smoothstep(10.0, 22.0, climate_env.y);
    let warm_slough = vec3<f32>(0.018, 0.028, 0.014);
    let cold_peat = vec3<f32>(0.024, 0.019, 0.011);
    let slough_water = mix(cold_peat, warm_slough, warm_marsh)
        * (0.82 + 0.36 * (n_mid.b * 0.62 + n_macro_mix.g * 0.38));

    var col = mix(base_prairie, reed_bank_col, bank_collar * 0.76);
    col = mix(col, slough_water, pool_mask * 0.94);

    // Rich multi-scale tufted hummock relief on sawgrass prairie; mirror-calm flat sloughs.
    let prairie_grad_2d = (g_giant * (0.20 * broad_vis)
        + g_broad * (0.24 * macro_vis)
        + g_mid * (0.34 * mid_vis)
        + (g_hummock * 0.42 + g_clump * 0.36) * clump_vis
        + (g_turf_mound * 0.30 + g_micro * 0.28) * gentle_close)
        * (1.0 - pool_mask * 0.94)
        * (1.0 - bank_collar * 0.35);
    let grad = east * prairie_grad_2d.x + north * prairie_grad_2d.y;

    let tussock_ao = clamp(
        1.0
            - (1.0 - tussock_mound) * 0.32 * mid_vis
            - (1.0 - blade_speckle) * 0.14 * mid_vis
            - (1.0 - n_micro.a) * 0.16 * micro_vis,
        0.52,
        1.0,
    );
    let ao = mix(mix(tussock_ao, 0.74, bank_collar * 0.55), 0.94, pool_mask);
    let pool_rough = mix(0.22, 0.12, smoothstep(0.15, 0.85, pool_mask));
    let rough = mix(mix(0.94, 0.66, bank_collar), pool_rough, pool_mask);
    let gloss = mix(mix(0.055, 0.16, bank_collar), 0.62, pool_mask);
    let stand = mix(mix(0.88, 0.38, bank_collar), 0.0, pool_mask);
    return SubSurface(col, grad, ao, rough, gloss, stand);
}

// Dedicated glacier blue ice, crevasses, serac calving walls & moraine sub-biome
// (Family 3 sub 1 / ICE=68): never sheds ice to bare granite on steep calving walls.
// Reuses already-fetched rock fracture octaves & landscape noise/slopes (0 extra taps).
fn glacier_surface_material(
    base_color: vec3<f32>,
    position_m: vec3<f32>,
    east: vec3<f32>,
    up: vec3<f32>,
    north: vec3<f32>,
    slope: f32,
    n_macro: vec4<f32>,
    n_macro_b: vec4<f32>,
    n_macro_mix: vec4<f32>,
    n_mid: vec4<f32>,
    n_grain: vec4<f32>,
    n_micro: vec4<f32>,
    g_giant: vec2<f32>,
    g_broad: vec2<f32>,
    g_mid: vec2<f32>,
    g_clump: vec2<f32>,
    g_micro: vec2<f32>,
    g_pebble: vec2<f32>,
    rock_grad: vec3<f32>,
    rock_ao: f32,
    rock_up_tilt: f32,
    sastrugi_grad: vec3<f32>,
    broad_vis: f32,
    macro_vis: f32,
    mid_vis: f32,
    clump_vis: f32,
    micro_vis: f32,
    gentle_pebble: f32,
) -> SubSurface {
    let serac_wall = smoothstep(0.32, 0.56, slope);

    // 1. Organic curved transverse crevasse networks & fractured icefall clusters
    //    (non-periodic domain-warped ridged bands + non-orthogonal curved shear arcs,
    //    strictly band-limited by `mid_vis` so distant glaciers never show a waffle grid).
    let crev_axis = normalize(east * 0.64 - north * 0.77);
    let crev_oblique = normalize(east * 0.24 - north * 0.97);
    let flow_axis = normalize(cross(up, crev_axis));

    let crev_zone = smoothstep(
        0.34,
        0.74,
        n_macro.g * 0.44 + n_macro_b.r * 0.34 + n_mid.r * 0.22,
    );
    let arc_bend = sin(dot(position_m, flow_axis) / 163.0 + (n_macro_b.b - 0.5) * 4.2) * 1.45;
    let crev_u_a = dot(position_m, crev_axis) / 27.3
        + arc_bend
        + (n_macro.r - 0.5) * 3.8
        + (n_macro_b.g - 0.5) * 2.9
        + (n_mid.g - 0.5) * 1.35;
    let crev_u_b = dot(position_m, crev_oblique) / 43.7
        + (n_macro_b.r - 0.5) * 3.4
        + (n_mid.r - 0.5) * 1.45
        + (n_grain.g - 0.5) * 0.65 * mid_vis;
    let band_a = 1.0 - abs(fract(crev_u_a) * 2.0 - 1.0);
    let band_b = 1.0 - abs(fract(crev_u_b) * 2.0 - 1.0);
    let ridge_fine = 1.0 - abs(n_mid.g * 2.0 - 1.0);
    let ridge_grain = 1.0 - abs(n_grain.r * 2.0 - 1.0);

    let crev_mid_a = smoothstep(0.76, 0.95, band_a)
        * smoothstep(0.32, 0.72, ridge_fine * 0.65 + n_grain.b * 0.35)
        * mid_vis;
    let crev_mid_b = smoothstep(0.80, 0.96, band_b)
        * smoothstep(0.40, 0.78, ridge_grain)
        * mid_vis * 0.78;
    let crev_branch = smoothstep(0.72, 0.92, ridge_fine * 0.58 + ridge_grain * 0.42) * mid_vis * 0.75;
    let crev_broad_trough = smoothstep(0.68, 0.90, 1.0 - abs(n_macro_b.g * 2.0 - 1.0))
        * smoothstep(0.38, 0.76, n_mid.g * 0.55 + n_macro.r * 0.45)
        * macro_vis * 0.50;
    let crevasse = clamp(
        max(max(max(crev_mid_a, crev_mid_b), crev_branch), crev_broad_trough)
            * crev_zone * (1.0 - serac_wall * 0.65),
        0.0,
        1.0,
    );

    // 2. Broad non-periodic sweeping glacier flow lobes (light firn vs compressed blue ice).
    let flow_coord = dot(position_m, flow_axis) / 149.0
        + sin(dot(position_m, crev_axis) / 211.0 + (n_macro.r - 0.5) * 2.8) * 1.15
        + (n_macro_mix.b - 0.5) * 2.6
        + (n_macro_b.r - 0.5) * 1.8;
    let ogive_wave = mix(
        0.5 + 0.5 * sin(flow_coord * 6.28318530718),
        n_macro_mix.g,
        0.48,
    );

    // 3. Dark stony lateral / medial moraine debris streaks on gentle ice tongues.
    let moraine_ribbon = smoothstep(0.68, 0.88, 1.0 - abs(n_macro_b.r * 2.0 - 1.0))
        * smoothstep(0.40, 0.76, n_mid.b * 0.55 + n_grain.b * 0.45)
        * (1.0 - smoothstep(0.28, 0.52, slope))
        * macro_vis;
    let moraine_w = clamp(moraine_ribbon * 0.88, 0.0, 0.88);

    // 4. Wind-scoured specular blue ice vs bright firn-snow dusting on glacier tongues.
    let blue_ice_deep = vec3<f32>(0.08, 0.34, 0.66);
    let blue_ice_mid = vec3<f32>(0.24, 0.56, 0.82);
    let firn_pale = vec3<f32>(0.76, 0.86, 0.94);
    let scour_ice = smoothstep(0.38, 0.78, n_macro_mix.g * 0.55 + (1.0 - ogive_wave) * 0.45);
    var tongue_col = mix(firn_pale, blue_ice_mid, clamp(0.38 + scour_ice * 0.56, 0.0, 1.0));
    tongue_col = mix(tongue_col, base_color * vec3<f32>(0.82, 0.94, 1.08), 0.18);
    // Glowing deep cyan-turquoise crevasses cutting through the ice tongue.
    let crev_glow = mix(blue_ice_deep * 0.75, vec3<f32>(0.12, 0.56, 0.84), n_mid.b);
    tongue_col = mix(tongue_col, crev_glow, crevasse * 0.92);
    // Stony slate-gravel moraine debris streaks.
    let moraine_col = vec3<f32>(0.082, 0.086, 0.092) * (0.74 + 0.52 * n_grain.b);
    tongue_col = mix(tongue_col, moraine_col, moraine_w);

    // 5. Steep glacier calving / serac walls: fractured translucent cerulean/cyan ice
    //    recolored from `rock_struct_tex` with crisp bright white snow cornices on ledges.
    let serac_tone = clamp(0.5 + (rock_ao - 0.65) * 1.45 + (n_mid.b - 0.5) * 0.45, 0.0, 1.0);
    let serac_deep = vec3<f32>(0.055, 0.28, 0.60);
    let serac_cyan = vec3<f32>(0.24, 0.64, 0.88);
    let serac_hi = vec3<f32>(0.58, 0.86, 0.96);
    var serac_col = mix(mix(serac_deep, serac_cyan, serac_tone), serac_hi, smoothstep(0.55, 0.92, serac_tone));
    let cornice = smoothstep(0.08, 0.34, rock_up_tilt) * (1.0 - smoothstep(0.70, 0.92, slope));
    serac_col = mix(serac_col, vec3<f32>(0.91, 0.95, 0.98), cornice * 0.85);

    let col = mix(tongue_col, serac_col, serac_wall);

    // Normal relief: sharp serac fracture facets on walls, organic crevasse lips &
    // domain-warped ice swells on tongues (zero periodic waffle grooves).
    let crev_grad = crev_axis * (cos(crev_u_a * 6.28318530718) * crev_mid_a * crev_zone * 0.44)
        + crev_oblique * (cos(crev_u_b * 6.28318530718) * crev_mid_b * crev_zone * 0.26);
    let tongue_2d = g_giant * (0.22 * broad_vis)
        + g_broad * (0.24 * macro_vis)
        + g_mid * (0.26 * mid_vis)
        + g_clump * ((0.22 * crev_zone + 0.36 * moraine_w) * clump_vis)
        + g_pebble * (0.32 * gentle_pebble * moraine_w)
        + g_micro * (0.16 * micro_vis);
    let tongue_grad = east * tongue_2d.x + north * tongue_2d.y
        + sastrugi_grad * (0.42 * (1.0 - moraine_w * 0.6))
        + crev_grad * (1.0 - serac_wall * 0.65);
    let serac_grad = rock_grad * 0.86 + (east * g_mid.x + north * g_mid.y) * (0.16 * mid_vis);
    var grad = mix(tongue_grad, serac_grad, serac_wall);
    let g_len = length(grad);
    if (g_len > 1.45) {
        grad *= 1.45 / g_len;
    }

    let tongue_ao = clamp(
        (1.0 - crevasse * 0.46) * (1.0 - moraine_w * 0.22 * (1.0 - n_grain.a)),
        0.46,
        1.0,
    );
    let serac_ao = clamp(mix(0.46, 1.0, rock_ao), 0.44, 1.0);
    let ao = mix(tongue_ao, serac_ao, serac_wall);

    // Wind-scoured specular blue ice (roughness 0.18..0.34, gloss 0.48..0.72) vs
    // snow cornices / firn and rough moraine gravel.
    let ice_rough = mix(0.34, 0.18, clamp(scour_ice * 0.65 + serac_wall * 0.45, 0.0, 1.0));
    var rough = mix(ice_rough, 0.74, cornice * serac_wall);
    rough = mix(rough, 0.90, moraine_w * (1.0 - serac_wall));
    let ice_gloss = mix(0.48, 0.72, clamp(scour_ice * 0.60 + serac_wall * 0.50, 0.0, 1.0));
    var gloss = mix(ice_gloss, 0.26, cornice * serac_wall);
    gloss = mix(gloss, 0.08, moraine_w * (1.0 - serac_wall));

    return SubSurface(col, grad, ao, rough, gloss, 0.0);
}

fn terrain_surface_material(
    base_color: vec3<f32>,
    position_m: vec3<f32>,
    world_pos: vec3<f32>,
    base_normal: vec3<f32>,
    up: vec3<f32>,
    source_weights: vec4<f32>,
    terrain_subweights: vec4<f32>,
    sample_pitch_m: f32,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    climate_env: vec4<f32>,
    material_id: u32,
) -> TerrainSurface {
    return terrain_surface_material_at_elev(
        base_color,
        position_m,
        world_pos,
        base_normal,
        up,
        source_weights,
        terrain_subweights,
        sample_pitch_m,
        world_dx,
        world_dy,
        climate_env,
        material_id,
        dot(position_m, up),
    );
}

fn terrain_surface_material_at_elev(
    base_color: vec3<f32>,
    position_m: vec3<f32>,
    world_pos: vec3<f32>,
    base_normal: vec3<f32>,
    up: vec3<f32>,
    source_weights: vec4<f32>,
    terrain_subweights: vec4<f32>,
    sample_pitch_m: f32,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    climate_env: vec4<f32>,
    material_id: u32,
    elev_above_sea_m: f32,
) -> TerrainSurface {
    let detail = 1.0 - smoothstep(220.0, 950.0, sample_pitch_m);
    if (detail <= 0.001) {
        return TerrainSurface(base_color, base_normal, 0.93, 1.0, 0.0, 0.0, 0.08);
    }

    // Strict lens-scaled multi-band distance filtering from pixel footprint (m/px).
    // Works identically in stable ECEF and camera-relative space and zeroes out
    // fine grain cleanly before aliasing distance.
    let footprint = max(length(world_dx), length(world_dy));
    let fine_pebble_vis = (1.0 - smoothstep(0.03, 0.35, footprint)) * detail;
    let close_vis = (1.0 - smoothstep(0.18, 1.35, footprint)) * detail;
    let micro_vis = (1.0 - smoothstep(0.25, 1.85, footprint)) * detail;
    let clump_vis = (1.0 - smoothstep(1.5, 7.5, footprint)) * detail;
    let mid_vis = (1.0 - smoothstep(2.0, 14.0, footprint)) * detail;
    let macro_vis = (1.0 - smoothstep(18.0, 72.0, footprint)) * detail;
    let broad_vis = (1.0 - smoothstep(64.0, 320.0, footprint)) * detail;

    // Local gravity-aligned East-North-Up basis on the ellipsoid.
    let pole_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
    let east = normalize(cross(pole_ref, up));
    let north = cross(up, east);

    let local_p = vec3<f32>(dot(position_m, east), dot(position_m, up), dot(position_m, north));
    let local_dx = vec3<f32>(dot(world_dx, east), dot(world_dx, up), dot(world_dx, north));
    let local_dy = vec3<f32>(dot(world_dy, east), dot(world_dy, up), dot(world_dy, north));

    let n_local = vec3<f32>(dot(base_normal, east), dot(base_normal, up), dot(base_normal, north));
    let up_dot = clamp(n_local.y, 0.0, 1.0);
    let slope = 1.0 - up_dot;

    let weights = max(source_weights, vec4<f32>(0.0));
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-5);
    let w = weights / w_sum;

    let raw_sub = max(terrain_subweights, vec4<f32>(0.0));
    let sub_sum = raw_sub.x + raw_sub.y + raw_sub.z + raw_sub.w;
    var fallback_sub = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    if (material_id == 67u) {
        fallback_sub = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    } else if (material_id == 66u) {
        fallback_sub = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    } else if (material_id == 6u || material_id == 68u || material_id == 69u || material_id == 70u) {
        fallback_sub = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    }
    let sub = select(fallback_sub, raw_sub / sub_sum, sub_sum > 1e-5);

    // Pure desert dunes (Family 0 sub 0) skip clump/grain fetches;
    // coastal calcareous dunes, salt flats, and outback/badlands retain full mid detail.
    // All sub-biomes including sub 0 sample `n_micro` at close range for fine silica grain.
    let sand_only = w.x > 0.96 && sub.x > 0.96 && slope < 0.26;

    let n2 = n_local * n_local;
    let tri_w = (n2 * n2) / max(dot(n2, n2), 1e-5);

    // Three non-orthogonal orthonormal horizontal bases (0°, 36.87°, 61.2°) share
    // an identical isotropic mip level (`base_lod_xz`), eliminating per-octave `log2()`
    // calls and derivative registers across the entire terrain shader.
    let p_xz = vec2<f32>(local_p.x, local_p.z);
    let rot_p = vec2<f32>(p_xz.x * 0.8 + p_xz.y * 0.6, -p_xz.x * 0.6 + p_xz.y * 0.8);
    let r2_c = 0.48175367;
    let r2_s = 0.87630668;
    let rot2_p = vec2<f32>(p_xz.x * r2_c + p_xz.y * r2_s, -p_xz.x * r2_s + p_xz.y * r2_c);

    // Tightened wall transition (`0.22..0.38`) + dominant-axis wall selection during
    // transition (`steep_blend < 0.65`) and cutoff `0.375` on full cliffs eliminates
    // the 3-tap-per-octave transition explosion while staying seam-free at 45° corners.
    let wall_w_sum = tri_w.x + tri_w.z;
    let wall_w = select(
        vec2<f32>(0.5, 0.5),
        vec2<f32>(tri_w.x, tri_w.z) / wall_w_sum,
        wall_w_sum > 1e-5,
    );
    let steep_blend = smoothstep(0.22, 0.38, slope);
    let wall_cutoff = mix(0.495, 0.375, smoothstep(0.65, 0.90, steep_blend));
    let wall_raw = max(wall_w - vec2<f32>(wall_cutoff), vec2<f32>(0.0));
    let wall_eff_w = select(
        select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), wall_w.x >= wall_w.y),
        wall_raw / max(wall_raw.x + wall_raw.y, 1e-5),
        wall_raw.x + wall_raw.y > 1e-5,
    );

    let base_lod_xz = base_lod_1024(
        vec2<f32>(local_dx.x, local_dx.z),
        vec2<f32>(local_dy.x, local_dy.z),
    );
    var base_lod_zy = base_lod_xz;
    var base_lod_xy = base_lod_xz;
    if (steep_blend > 0.005 || tri_w.x > 0.30 || tri_w.z > 0.30) {
        if (wall_eff_w.x > 0.0 || tri_w.x > 0.30) {
            base_lod_zy = base_lod_1024(
                vec2<f32>(local_dx.z, local_dx.y),
                vec2<f32>(local_dy.z, local_dy.y),
            );
        }
        if (wall_eff_w.y > 0.0 || tri_w.z > 0.30) {
            base_lod_xy = base_lod_1024(
                vec2<f32>(local_dx.x, local_dx.y),
                vec2<f32>(local_dy.x, local_dy.y),
            );
        }
    }

    // Distance-gated shared noise octaves: sub-pixel octaves return neutral 0.5
    // without issuing texture fetches.
    var n_macro = vec4<f32>(0.5);
    var n_macro_b = vec4<f32>(0.5);
    if (broad_vis > 0.02) {
        n_macro = vec4<f32>(0.0);
        if (steep_blend < 0.995) {
            n_macro += sample_noise_planar_lod(p_xz / 271.0, base_lod_xz, 8.082149) * (1.0 - steep_blend);
        }
        if (steep_blend > 0.005) {
            n_macro += sample_noise_wall_xz_lod(
                local_p, wall_eff_w, base_lod_zy, base_lod_xy,
                1.0 / 271.0, 1.0 / 271.0, 8.082149, vec2<f32>(0.0),
            ) * steep_blend;
        }

        let macro_warp = (n_macro.rg - vec2<f32>(0.5)) * 0.24;
        n_macro_b = vec4<f32>(0.0);
        if (steep_blend < 0.995) {
            n_macro_b += sample_noise_planar_lod(rot_p / 443.0 + macro_warp, base_lod_xz, 8.791163)
                * (1.0 - steep_blend);
        }
        if (steep_blend > 0.005) {
            n_macro_b += sample_noise_wall_xz_lod(
                local_p, wall_eff_w, base_lod_zy, base_lod_xy,
                1.0 / 443.0, 1.0 / 443.0, 8.791163,
                vec2<f32>(37.1, 19.7) / 443.0 + macro_warp,
            ) * steep_blend;
        }
    }
    let n_macro_mix = mix(n_macro, n_macro_b, 0.48);

    var n_mid = vec4<f32>(0.5);
    if (macro_vis > 0.02) {
        let mid_warp = (n_macro.rg - vec2<f32>(0.5)) * 0.34 + (n_macro_b.ba - vec2<f32>(0.5)) * 0.26;
        n_mid = vec4<f32>(0.0);
        if (steep_blend < 0.995) {
            n_mid += sample_noise_planar_lod(rot2_p / 53.7 + mid_warp, base_lod_xz, 5.746850)
                * (1.0 - steep_blend);
        }
        if (steep_blend > 0.005) {
            n_mid += sample_noise_wall_xz_lod(
                local_p, wall_eff_w, base_lod_zy, base_lod_xy,
                1.0 / 53.7, 1.0 / 53.7, 5.746850,
                vec2<f32>(17.3, 9.1) / 53.7 + mid_warp,
            ) * steep_blend;
        }
    }

    var n_grain = vec4<f32>(0.5);
    if (mid_vis > 0.02 && !sand_only) {
        // Crisp mid-range rock & foliage granular detail (21.3 m rotated + warped).
        let grain_warp = (n_mid.rg - vec2<f32>(0.5)) * 0.32 + (n_macro_b.rg - vec2<f32>(0.5)) * 0.24;
        n_grain = vec4<f32>(0.0);
        if (steep_blend < 0.995) {
            n_grain += sample_noise_planar_lod(
                rot_p / 21.3 + vec2<f32>(0.29, 0.61) + grain_warp,
                base_lod_xz,
                4.412782,
            ) * (1.0 - steep_blend);
        }
        if (steep_blend > 0.005) {
            n_grain += sample_noise_wall_xz_lod(
                local_p, wall_eff_w, base_lod_zy, base_lod_xy,
                1.0 / 21.3, 1.0 / 21.3, 4.412782,
                vec2<f32>(0.29, 0.61) + grain_warp,
            ) * steep_blend;
        }
    }

    // Taper `n_grain` warp smoothly to zero before `sand_only` skips `n_grain` so `g_micro`
    // and `n_micro` remain C1-continuous across family blends.
    let nm_grain_w = 1.0
        - smoothstep(0.86, 0.95, w.x)
            * smoothstep(0.86, 0.95, sub.x)
            * (1.0 - smoothstep(0.24, 0.30, slope));
    var n_micro = vec4<f32>(0.5);
    if (micro_vis > 0.02) {
        let nm_warp = (n_mid.ba - vec2<f32>(0.5)) * 0.28 + (n_grain.rg - vec2<f32>(0.5)) * (0.16 * nm_grain_w);
        n_micro = vec4<f32>(0.0);
        if (steep_blend < 0.995) {
            n_micro += sample_noise_planar_lod(rot2_p / 6.73 + nm_warp, base_lod_xz, 2.750607)
                * (1.0 - steep_blend);
        }
        if (steep_blend > 0.005) {
            n_micro += sample_noise_wall_xz_lod(
                local_p, wall_eff_w, base_lod_zy, base_lod_xy,
                1.0 / 6.73, 1.0 / 6.73, 2.750607,
                vec2<f32>(0.13, 0.47) + nm_warp,
            ) * steep_blend;
        }
    }

    // -------------------------------------------------------------------------
    // Classify active biomes before fetching planar heightfield slopes so pure
    // sheer cliffs (`rock_presence == 1.0`) skip all unused soft-terrain slope
    // taps and vegetation ALU.
    // -------------------------------------------------------------------------
    let humid_warm = clamp(climate_env.x, 0.0, 1.0);
    let dry_climate = 1.0 - humid_warm;
    // Humid cloud-forest / tropical slopes hold lush moss up to slope 0.65 and
    // reclaim moderate volcanic rock slopes even when vertex weight w.z == 1.0.
    // Dedicated volcanic basalt (sub 1) handles its own lava-flow & moss colonization.
    let humid_reclaim = humid_warm * (1.0 - smoothstep(0.46, 0.74, slope)) * (1.0 - sub.y * 0.72);
    let reclaimed_veg = w.z * (0.78 * humid_reclaim);
    let effective_wy = w.y + reclaimed_veg;
    let effective_wz = w.z - reclaimed_veg;

    let base_luma = max(dot(base_color, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.015);
    let base_chroma = base_color / base_luma;
    let safe_rock_tint = clamp(base_chroma, vec3<f32>(0.80), vec3<f32>(1.24));

    // Patchy emergent bedrock outcrops, jagged boulder ribs & crag spines across
    // mountain shoulders and coastal bluffs (slope 0.05..0.40). Center and
    // contrast-stretch multi-scale fBM + ragged boulder clumps around 0.5 so
    // craggy limestone/granite ribs break cleanly through meadows and headlands.
    let rib_ridge = 1.0 - abs(n_macro_mix.b * 2.0 - 1.0);
    let boulder_cluster = (1.0 - n_mid.a) * 0.55 + (1.0 - n_grain.a) * 0.45 * mid_vis;
    let outcrop_signal = clamp(
        0.5
            + (n_macro.r - 0.5) * 1.55
            + (n_macro_b.g - 0.5) * 1.15
            + (rib_ridge - 0.5) * 0.85
            + (n_mid.r - 0.5) * 0.85
            + (boulder_cluster - 0.45) * 0.58
            + (n_grain.g - 0.5) * 0.45 * mid_vis,
        0.0,
        1.0,
    );
    let shoulder_slope = smoothstep(0.055, 0.30, slope);
    let outcrop_thresh = mix(0.68, 0.32, shoulder_slope);
    let outcrop_onset = smoothstep(
        mix(0.052, 0.24, humid_warm),
        mix(0.115, 0.42, humid_warm),
        slope,
    );
    // Pure desert dunes (including steep 30°–44° slip faces & crest cusps) and active coastal
    // beaches stay sand-only below true bedrock cliff angles so dune faces and sandy foreshores
    // never sprout charcoal alpine bedrock outcrops or sheer-cliff bleed.
    // Flat salt pans & boggy wetlands also suppress emergent granite outcrops.
    let sand_dune_suppress = smoothstep(0.58, 0.86, w.x) * smoothstep(0.52, 0.82, sub.x)
        * (1.0 - smoothstep(0.26, 0.38, slope));
    let coastal_beach_suppress = smoothstep(0.65, 0.90, w.x * sub.y)
        * (1.0 - smoothstep(7.5, 13.5, elev_above_sea_m))
        * (1.0 - smoothstep(0.22, 0.34, slope));
    let sand_rock_suppress = max(sand_dune_suppress, coastal_beach_suppress);
    let flat_biome_suppress = clamp(w.x * sub.z + w.y * sub.y, 0.0, 1.0);
    let emergent_outcrop = smoothstep(outcrop_thresh, outcrop_thresh + 0.13, outcrop_signal)
        * outcrop_onset
        * mix(0.18, 0.96, dry_climate)
        * (1.0 - w.x * 0.72)
        * (1.0 - sand_rock_suppress)
        * (1.0 - flat_biome_suppress);

    let cliff_lo = mix(0.19, 0.62, humid_warm);
    let cliff_hi = mix(0.37, 0.82, humid_warm);
    let rock_noise_shift = (n_macro_mix.r - 0.5) * 0.11 + (n_mid.g - 0.5) * 0.06;
    let emergent_cliff = smoothstep(cliff_lo, cliff_hi, slope + rock_noise_shift)
        * (1.0 - sand_rock_suppress);
    let rock_presence = clamp(
        max(
            effective_wz,
            max(
                max(emergent_cliff, emergent_outcrop),
                w.x * smoothstep(0.28, 0.48, slope) * (1.0 - sub.z * 0.75) * (1.0 - sand_rock_suppress),
            ),
        ),
        0.0,
        1.0,
    );
    let sheer_cliff = smoothstep(0.26, 0.52, slope);

    let rock_volcanic_w = sub.y;
    let rock_badlands_w = sub.z;
    let rock_karst_w = sub.w;
    let raw_sedimentary = smoothstep(1.18, 1.38, base_color.r / max(base_color.g, 0.01))
        * smoothstep(1.35, 1.75, base_color.r / max(base_color.b, 0.01))
        * dry_climate;
    let sedimentary = clamp(
        max(raw_sedimentary * (1.0 - rock_volcanic_w) * (1.0 - rock_karst_w), rock_badlands_w),
        0.0,
        1.0,
    );

    let need_soft_veg = rock_presence < 0.999 && effective_wy > 0.001;
    let need_soft_sand = rock_presence < 0.999 && w.x > 0.001;
    let need_soft = need_soft_veg || need_soft_sand;
    let need_snow = w.w > 0.001;
    let need_rock = rock_presence > 0.015
        || (w.w > 0.001 && slope >= 0.30)
        || (w.w * sub.y > 0.005 && slope >= 0.25);

    let gentle_close_gate = 1.0 - smoothstep(0.22, 0.48, slope);
    let gentle_close = gentle_close_gate * close_vis;
    let gentle_pebble = gentle_close_gate * fine_pebble_vis;

    // Multi-scale Lidar analytical central-difference terrain slopes stored in
    // compact 2D `(east, north)` coordinates (cutting 10+ VGPRs vs 3D vec3s)
    // and fetched strictly when an active biome consumes them.
    var g_giant = vec2<f32>(0.0);
    var g_macro_rib = vec2<f32>(0.0);
    if (broad_vis > 0.02
        && (need_soft_veg || (need_soft_sand && (sub.y > 0.005 || sub.w > 0.005))
            || need_snow || (need_rock && (steep_blend < 0.995 || sedimentary > 0.01)))) {
        let s_giant = sample_slope_planar_lod(
            p_xz / 389.0 + vec2<f32>(0.11, 0.27) + (n_macro_b.rg - vec2<f32>(0.5)) * 0.18,
            base_lod_xz,
            8.603626,
        );
        g_giant = (s_giant.ba - vec2<f32>(0.5)) * 2.0;
        g_macro_rib = (s_giant.rg - vec2<f32>(0.5)) * 2.0;
    }

    var g_broad = vec2<f32>(0.0);
    var g_broad_rib = vec2<f32>(0.0);
    if (macro_vis > 0.02
        && (need_soft || (need_snow && sub.y > 0.005)
            || (need_rock && (steep_blend < 0.995 || sedimentary > 0.01)))) {
        let broad_warp = (n_macro.rg - vec2<f32>(0.5)) * 0.26 + (n_macro_b.ba - vec2<f32>(0.5)) * 0.16;
        let s_broad = sample_slope_planar_lod(
            rot_p / 137.0 + vec2<f32>(0.23, 0.41) + broad_warp,
            base_lod_xz,
            7.098032,
        );
        g_broad = unrotate_2d((s_broad.ba - vec2<f32>(0.5)) * 2.0);
        g_broad_rib = unrotate_2d((s_broad.rg - vec2<f32>(0.5)) * 2.0);
    }

    var g_mid = vec2<f32>(0.0);
    if (mid_vis > 0.02
        && (need_soft_veg || (need_soft_sand && !sand_only) || need_snow
            || (need_rock && rock_badlands_w > 0.005))) {
        let s_mid_warp = (n_macro_mix.rg - vec2<f32>(0.5)) * 0.34 + (n_mid.ba - vec2<f32>(0.5)) * 0.16;
        let s_mid = sample_slope_planar_lod(
            rot2_p / 37.3 + vec2<f32>(0.17, 0.31) + s_mid_warp,
            base_lod_xz,
            5.221104,
        );
        g_mid = unrotate_2d_b((s_mid.rg - vec2<f32>(0.5)) * 2.0);
    }

    var g_clump = vec2<f32>(0.0);
    var g_hummock = vec2<f32>(0.0);
    if (clump_vis > 0.02
        && (need_soft_veg || (need_soft_sand && !sand_only) || (need_snow && sub.y > 0.005)
            || (need_rock && (rock_volcanic_w > 0.005 || rock_badlands_w > 0.005)))) {
        let clump_warp = (n_mid.rg - vec2<f32>(0.5)) * 0.30 + (n_macro_b.rg - vec2<f32>(0.5)) * 0.20;
        let s_clump = sample_slope_planar_lod(
            rot_p / 15.7 + vec2<f32>(0.41, 0.13) + clump_warp,
            base_lod_xz,
            3.972693,
        );
        g_clump = unrotate_2d((s_clump.rg - vec2<f32>(0.5)) * 2.0);
        g_hummock = unrotate_2d((s_clump.ba - vec2<f32>(0.5)) * 2.0);
    }

    var g_micro = vec2<f32>(0.0);
    var g_turf_mound = vec2<f32>(0.0);
    if (micro_vis > 0.02
        && (need_soft || need_snow || (need_rock && (sedimentary > 0.01 || rock_volcanic_w > 0.005)))) {
        let micro_warp = (n_mid.rg - vec2<f32>(0.5)) * 0.30 + (n_grain.ba - vec2<f32>(0.5)) * (0.14 * nm_grain_w);
        let s_micro = sample_slope_planar_lod(
            rot2_p / 6.37 + micro_warp,
            base_lod_xz,
            2.671293,
        );
        g_micro = unrotate_2d_b((s_micro.rg - vec2<f32>(0.5)) * 2.0);
        g_turf_mound = unrotate_2d_b((s_micro.ba - vec2<f32>(0.5)) * 2.0);
    }

    var g_pebble = vec2<f32>(0.0);
    if (fine_pebble_vis > 0.02 && gentle_close_gate > 0.005
        && (need_soft_veg || (need_soft_sand && !sand_only) || (need_snow && sub.y > 0.005))) {
        let s_pebble = sample_slope_planar_lod(
            p_xz / 1.93 + vec2<f32>(0.63, 0.29) + (n_grain.rg - vec2<f32>(0.5)) * (0.24 * nm_grain_w),
            base_lod_xz,
            0.948601,
        );
        g_pebble = (s_pebble.rg - vec2<f32>(0.5)) * 2.0;
    }

    // Running surface accumulator replaces 4 simultaneous biome output structs
    // (cutting ~30 live scalar registers across the 1,800-line material function).
    let soft_raw = w.x + effective_wy;
    let soft_sum = max(soft_raw, 1e-5);
    let veg_frac = effective_wy / soft_sum;
    let sand_frac = w.x / soft_sum;
    let soft_weight = 1.0 - rock_presence;
    let veg_w_total = veg_frac * soft_weight;
    let sand_w_total = sand_frac * soft_weight;
    let soft_stand_scale = clamp(soft_raw, 0.0, 1.0);
    let default_rock_rough = mix(0.88, 0.93, sheer_cliff);
    let default_rock_gloss = mix(0.095, 0.075, sheer_cliff);
    var final_color = base_color * (rock_presence + (soft_raw / soft_sum) * soft_weight);
    var final_grad = vec3<f32>(0.0);
    var final_ao = 1.0;
    var final_rough = mix(mix(0.94, 0.95, veg_frac), default_rock_rough, rock_presence);
    var final_gloss = mix(0.055, default_rock_gloss, rock_presence);
    var final_stand = clamp(veg_frac, 0.0, 1.0) * soft_stand_scale * soft_weight;
    var terminator_break = 0.0;
    var waterfall_mask = 0.0;
    var snow_rock_grad = vec3<f32>(0.0);
    var snow_rock_ao = 1.0;
    var snow_rock_up_tilt = 0.0;

    // -------------------------------------------------------------------------
    // 1. Dual-Archetype Geological Rock & Emergent Hillside Outcrops (22°–55°).
    // -------------------------------------------------------------------------
    // Gentle snowfields without emergent rock skip the triplanar rock block;
    // glacier calving walls (w.w * sub.y) keep it for fractured blue-ice serac relief.
    if (need_rock) {
        var rock_color = base_color;
        var rock_grad = vec3<f32>(0.0);
        var rock_ao = 1.0;
        var rock_up_tilt = 0.0;
        var rock_rough_out = mix(0.88, 0.93, sheer_cliff);
        var rock_gloss_out = mix(0.095, 0.075, sheer_cliff);
        var rock_moss_stand = 0.0;

        // 0.30 axis cutoff drops the negligible 2nd/3rd axes on >85% of slopes
        // while guaranteeing >= 1 positive axis (max(tri_w) >= 1/3 > 0.30) and
        // ensuring gentle slopes (`slope <= 0.22`) only ever sample the Y axis.
        let tri_raw = max(tri_w - vec3<f32>(0.30), vec3<f32>(0.0));
        let tri_eff_w = tri_raw / max(tri_raw.x + tri_raw.y + tri_raw.z, 1e-5);

        // A. Crystalline Alpine / Fjord Gneiss & Granite (monumental jointed slabs).
        // Gentle structural dip + broad vertical undulation with staggered non-commensurate
        // octaves so joints never stack into vertical corduroy grooves.
        let rock_dip = 0.15;
        var local_p_rock = local_p;
        local_p_rock.y += (n_macro_mix.r - 0.5) * 18.0 + (n_macro_b.g - 0.5) * 10.0;
        var great_rgba = vec4<f32>(0.5, 0.5, 1.0, 0.5);
        var great_grad = vec3<f32>(0.0);
        var great_up_tilt = 0.0;
        if (macro_vis > 0.02) {
            let great = sample_rock_gradient_iso_lod(
                local_p_rock, base_lod_xz, base_lod_zy, base_lod_xy, tri_eff_w,
                1.0 / 89.0, 6.475733, rock_dip, east, up, north, smooth_samp,
            );
            great_rgba = great[0];
            great_grad = great[1].xyz;
            great_up_tilt = great[1].w;
        }
        var block_rgba = vec4<f32>(0.5, 0.5, 1.0, 0.5);
        var block_grad = vec3<f32>(0.0);
        var block_up_tilt = 0.0;
        if (mid_vis > 0.02) {
            let block = sample_rock_gradient_iso_lod(
                local_p_rock + vec3<f32>(19.3, 6.7, -14.1), base_lod_xz, base_lod_zy, base_lod_xy, tri_eff_w,
                1.0 / 23.7, 4.566815, rock_dip * 1.15, east, up, north, smooth_samp,
            );
            block_rgba = block[0];
            block_grad = block[1].xyz;
            block_up_tilt = block[1].w;
        }
        var chip_rgba = vec4<f32>(0.5, 0.5, 1.0, 0.5);
        var chip_grad = vec3<f32>(0.0);
        if (micro_vis > 0.02) {
            let chip = sample_rock_gradient_iso_lod(
                local_p_rock + vec3<f32>(-8.3, 3.1, 11.7), base_lod_xz, base_lod_zy, base_lod_xy, tri_eff_w,
                1.0 / 5.3, 2.405992, rock_dip * 0.82, east, up, north, atlas_samp,
            );
            chip_rgba = chip[0];
            chip_grad = chip[1].xyz;
        }

        let cryst_up_tilt = great_up_tilt * 0.58 + block_up_tilt * 0.42;

        // Fade planar XZ heightfield slopes out on steep walls so they cannot project
        // vertical fluted pillars onto cliff faces.
        let planar_wall_fade = 1.0 - steep_blend;
        let cryst_planar_2d = g_giant * (0.28 * broad_vis * planar_wall_fade)
            + g_broad_rib * (0.20 * macro_vis * planar_wall_fade);
        var cryst_grad = great_grad * (0.94 * macro_vis)
            + block_grad * (0.76 * mid_vis)
            + chip_grad * (0.44 * micro_vis)
            + east * cryst_planar_2d.x + north * cryst_planar_2d.y;
        // Cap total crystalline gradient <= 1.65 so real mountain facets stay monumental.
        let cg_len = length(cryst_grad);
        if (cg_len > 1.65) {
            cryst_grad *= 1.65 / cg_len;
        }

        let cliff_crack_gate = max(smoothstep(0.10, 0.34, slope), emergent_outcrop * 0.88);
        let cryst_raw_occ = mix(1.0, great_rgba.b, 0.80 * macro_vis * cliff_crack_gate)
            * mix(1.0, block_rgba.b, 0.74 * mid_vis * cliff_crack_gate)
            * mix(1.0, chip_rgba.b, 0.46 * micro_vis * cliff_crack_gate);
        var cryst_ao = clamp(0.28 + 0.72 * cryst_raw_occ, 0.28, 1.0);

        let block_tone = clamp(
            0.5
                + (great_rgba.a - 0.5) * (0.64 * macro_vis)
                + (block_rgba.a - 0.5) * (0.50 * mid_vis)
                + (chip_rgba.a - 0.5) * (0.28 * micro_vis)
                + (n_grain.b - 0.5) * (0.18 * mid_vis)
                + (n_micro.b - 0.5) * (0.16 * micro_vis),
            0.0,
            1.0,
        );

        // Broad mineral zones + pale rockfall scars + warm ochre erosion cuts + iron weeps.
        let mineral_zone = (n_macro_mix.r - 0.5) * 0.28 * broad_vis;
        let native_rock_factor = clamp((w.z + w.x * 0.75) * 1.15, 0.0, 1.0);
        let dark_alpine = vec3<f32>(0.036, 0.040, 0.047);
        let pale_alpine = vec3<f32>(0.258, 0.248, 0.232);
        let dark_volcanic = vec3<f32>(0.034, 0.048, 0.032);
        let pale_volcanic = vec3<f32>(0.106, 0.122, 0.088);
        let bedrock_lo = mix(dark_alpine, dark_volcanic, humid_warm);
        let bedrock_hi = mix(pale_alpine, pale_volcanic, humid_warm);
        let climate_bedrock = mix(bedrock_lo, bedrock_hi, block_tone)
            * mix(vec3<f32>(1.0), safe_rock_tint, 0.30 * dry_climate);
        let native_bedrock = base_color * (0.56 + 0.88 * block_tone);
        var cryst_color = mix(climate_bedrock, native_bedrock, native_rock_factor)
            * (1.0 + mineral_zone);

        let rockfall_scar = smoothstep(0.64, 0.88, n_macro_mix.g * 0.55 + block_rgba.a * 0.45)
            * smoothstep(0.20, 0.52, slope) * macro_vis;
        cryst_color = mix(cryst_color, cryst_color * vec3<f32>(1.28, 1.24, 1.18), rockfall_scar * 0.42);

        // Sparse warm weathered buff-earth / mineral erosion slips on steep dry
        // breaks without painting alpine granite or pale limestone bright orange.
        let scar_slope = smoothstep(0.18, 0.28, slope) * (1.0 - smoothstep(0.46, 0.58, slope));
        let scar_chute = clamp(
            0.5
                + (n_macro_b.g - 0.5) * 1.95
                + (n_mid.g - 0.5) * 1.10
                + (1.0 - abs(n_macro.r * 2.0 - 1.0) - 0.5) * 0.85,
            0.0,
            1.0,
        );
        let landslide_scar = smoothstep(0.72, 0.92, scar_chute)
            * scar_slope
            * dry_climate
            * (1.0 - sedimentary * 0.65)
            * (1.0 - w.w)
            * macro_vis;
        let scar_ochre_lo = vec3<f32>(0.148, 0.120, 0.086);
        let scar_ochre_hi = vec3<f32>(0.205, 0.170, 0.124);
        let scar_col = mix(
            scar_ochre_lo,
            scar_ochre_hi,
            clamp(n_mid.b * 0.52 + n_grain.b * 0.48, 0.0, 1.0),
        );
        cryst_color = mix(cryst_color, scar_col, landslide_scar * 0.30);

        let rust_weep = smoothstep(0.64, 0.88, n_macro_mix.g * 0.6 + n_mid.r * 0.4) * mid_vis;
        cryst_color *= mix(vec3<f32>(1.0), vec3<f32>(1.14, 0.97, 0.80), rust_weep * 0.18);

        // Weathered pale alpine lichen & quartz-flecked exposed shoulders.
        let lichen_crust = smoothstep(0.64, 0.88, n_grain.b * 0.55 + block_rgba.a * 0.45)
            * smoothstep(0.10, 0.34, slope)
            * (1.0 - sheer_cliff) * dry_climate * mid_vis;
        cryst_color = mix(cryst_color, cryst_color * vec3<f32>(1.16, 1.18, 1.08), lichen_crust * 0.30);

        // Broad, domain-warped water-seepage weathering stains on steep walls
        // (moderate aspect & gentle darkening avoid vertical corduroy striping).
        var streak_n = vec4<f32>(0.5);
        if (slope > 0.22 && mid_vis > 0.02) {
            streak_n = sample_noise_wall_xz_lod(
                local_p,
                wall_eff_w,
                base_lod_zy,
                base_lod_xy,
                1.0 / 58.0,
                1.0 / 135.0,
                5.857981,
                vec2<f32>(
                    (n_macro_mix.b - 0.5) * 0.45 + (n_mid.r - 0.5) * 0.22,
                    (n_macro_mix.r - 0.5) * 0.25,
                ),
            );
        }
        let seep = smoothstep(0.60, 0.86, streak_n.r * 0.72 + streak_n.g * 0.28)
            * smoothstep(0.28, 0.56, slope) * mid_vis;
        cryst_color *= mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.64, 0.68), seep * 0.28);

        // Painted ledge-top light so overhangs stay sculpted in mountain shadow;
        // damped on humid volcanic peaks to avoid bright contour-band stripes.
        let ledge_light = clamp(
            1.0 + cryst_up_tilt * mix(0.66, 0.22, humid_warm),
            0.60,
            1.40,
        );
        cryst_color *= ledge_light;

        // Clinging emerald/olive bush tufts wedged cleanly into horizontal cliff ledges
        // with crisp dark edge AO; on humid volcanic peaks decouple from horizontal ledge tilt.
        let shelf_tilt = cryst_up_tilt * mix(1.0, 0.28, humid_warm);
        let shelf_tuft = smoothstep(
            0.24,
            0.74,
            (1.0 - n_mid.a) * 0.60 + (1.0 - n_grain.a) * 0.40 * mid_vis,
        );
        let shelf_patch = mix(0.35 + 0.65 * shelf_tuft, 0.45 + 0.55 * n_macro_mix.g, humid_warm);
        let shelf_moss = smoothstep(0.10, 0.44, shelf_tilt + up_dot * 0.46 - 0.12)
            * (1.0 - native_rock_factor * 0.55) * (1.0 - w.w) * effective_wy
            * (1.0 - smoothstep(0.36, mix(0.68, 0.88, humid_warm), slope))
            * shelf_patch;
        let ledge_bush_dark = vec3<f32>(0.018, 0.044, 0.015);
        let ledge_bush_emerald = vec3<f32>(0.056, 0.112, 0.032);
        let ledge_bush_col = mix(
            ledge_bush_dark,
            ledge_bush_emerald,
            clamp(n_mid.b * 0.48 + n_grain.b * 0.52, 0.0, 1.0),
        );
        let moss_col = mix(
            ledge_bush_col,
            vec3<f32>(0.046, 0.098, 0.034),
            humid_warm * 0.52,
        );
        let shelf_moss_w = clamp(shelf_moss * mix(0.64, 0.54, humid_warm), 0.0, 0.78);
        cryst_color = mix(cryst_color, moss_col, shelf_moss_w);
        let shelf_edge_ao = smoothstep(0.06, 0.42, shelf_moss_w) * (1.0 - smoothstep(0.55, 0.85, shelf_moss_w));
        cryst_ao = clamp(cryst_ao * (1.0 - shelf_edge_ao * 0.34 - shelf_moss_w * 0.14), 0.28, 1.0);

        // Sparse foaming waterfall cascade ribbons on sheer humid/alpine cliff walls.
        var cryst_waterfall = 0.0;
        if (rock_presence > 0.5 && slope > 0.70) {
            let streak_signal = streak_n.g * 0.60 + streak_n.r * 0.40;
            cryst_waterfall = smoothstep(0.88, 0.94, streak_signal)
                * smoothstep(0.70, 0.84, slope)
                * smoothstep(0.25, 0.65, humid_warm + w.w * 0.6)
                * macro_vis;
            if (cryst_waterfall > 0.002) {
                let foam_n = sample_noise_wall_xz_lod(
                    local_p,
                    wall_eff_w,
                    base_lod_zy,
                    base_lod_xy,
                    1.0 / 4.5,
                    1.0 / 38.0,
                    2.169925,
                    vec2<f32>(0.0),
                );
                let foam_streaks = 0.78
                    + 0.34 * smoothstep(0.25, 0.82, foam_n.r * 0.6 + foam_n.g * 0.4);
                let cascade_col = vec3<f32>(0.72, 0.78, 0.84) * foam_streaks;
                cryst_color = mix(cryst_color, cascade_col, cryst_waterfall * 0.92);
                cryst_ao = mix(cryst_ao, 1.0, cryst_waterfall * 0.75);
            }
        }

        // B. Stratified Sedimentary Sandstone (Grand Canyon, Monument Valley).
        // Continuous horizontal geological beds at 3 vertical periods (120 m, 28 m, 7 m),
        // crisp stepped ledges along `up` at contacts, desert varnish only on sheer walls.
        var sed_color = base_color;
        var sed_grad = vec3<f32>(0.0);
        var sed_ao = 1.0;
        var sed_up_tilt = 0.0;
        if (sedimentary > 0.01) {
            let bed_y = local_p.y + (n_macro_mix.r - 0.5) * 9.0 + (n_mid.r - 0.5) * 2.2;
            let b120 = terrain_stratum_band(bed_y, 120.0, 0.13);
            let b28 = terrain_stratum_band(bed_y, 28.0, 0.47);
            let b7 = terrain_stratum_band(bed_y, 7.0, 0.81);

            let bed_tone = b120.x * (0.44 * broad_vis)
                + b28.x * (0.34 * macro_vis)
                + b7.x * (0.20 * mid_vis);
            let wall_gate = smoothstep(0.14, 0.42, slope);
            let step_up = clamp(
                (b120.y * 0.24 * macro_vis + b28.y * 0.44 * mid_vis + b7.y * 0.36 * mid_vis)
                    * wall_gate,
                -0.48,
                0.48,
            );
            sed_up_tilt = step_up * 0.65;
            let sed_planar_fade = 1.0 - sheer_cliff * 0.75;
            let sed_planar_2d = (g_giant * (0.22 * broad_vis)
                + g_broad * (0.20 * macro_vis)
                + g_micro * (0.16 * micro_vis)) * sed_planar_fade;
            sed_grad = up * step_up + east * sed_planar_2d.x + north * sed_planar_2d.y;

            // Warm terracotta / buff / dusty-ochre horizontal geological beds.
            let warm_band = mix(
                vec3<f32>(0.84, 0.72, 0.64),
                vec3<f32>(1.18, 1.02, 0.82),
                clamp(0.5 + bed_tone * 1.15, 0.0, 1.0),
            );
            sed_color = base_color * warm_band * (1.0 + bed_tone * 0.32);

            // Warm terracotta talus apron on gentler skirts (slope < 0.36).
            let talus = (1.0 - smoothstep(0.18, 0.38, slope)) * (0.5 + 0.5 * n_macro_mix.g);
            sed_color = mix(sed_color, sed_color * vec3<f32>(1.06, 0.96, 0.86), talus * 0.28);

            // Subtle vertical desert-varnish stains ONLY on sheer sandstone cliffs (slope > 0.48).
            let varnish = smoothstep(0.60, 0.86, streak_n.r * 0.68 + streak_n.g * 0.32)
                * smoothstep(0.48, 0.70, slope) * mid_vis;
            sed_color *= mix(vec3<f32>(1.0), vec3<f32>(0.50, 0.44, 0.45), varnish * 0.34);

            // Subtle under-ledge occlusion at stratum steps.
            let step_shadow = clamp(-step_up * 0.65, 0.0, 0.30);
            sed_ao = clamp(1.0 - step_shadow, 0.70, 1.0);

            // Banded Painted Badlands (Family 2 sub 2): multi-period 45 m / 14 m / 4.5 m
            // geological strata unlocked even on rolling eroded hills (slope 0.04..0.50),
            // plus dendritic dry rill gullies & pale gravelly dry washes.
            if (rock_badlands_w > 0.005) {
                let bad_y = local_p.y + (n_macro_mix.r - 0.5) * 6.5 + (n_mid.r - 0.5) * 1.6;
                let bb45 = terrain_stratum_band(bad_y, 45.0, 0.17);
                let bb14 = terrain_stratum_band(bad_y, 14.0, 0.53);
                let bb4 = terrain_stratum_band(bad_y, 4.5, 0.89);
                let bad_tone = bb45.x * (0.46 * broad_vis)
                    + bb14.x * (0.38 * macro_vis)
                    + bb4.x * (0.28 * mid_vis);
                let hill_unlock = smoothstep(0.04, 0.22, slope);
                let bad_step = clamp(
                    (bb45.y * 0.24 * macro_vis + bb14.y * 0.44 * mid_vis + bb4.y * 0.38 * mid_vis)
                        * (0.28 + 0.72 * hill_unlock),
                    -0.50,
                    0.50,
                );
                // Painted geological layers: iron-oxide crimson, golden ochre, pale cream marl, rose-shale.
                let band_phase = fract(bad_y / 14.0 + (n_macro_mix.g - 0.5) * 0.35);
                let oxide_red = vec3<f32>(0.34, 0.115, 0.068);
                let golden_ochre = vec3<f32>(0.42, 0.27, 0.115);
                let cream_marl = vec3<f32>(0.54, 0.48, 0.38);
                let mauve_shale = vec3<f32>(0.24, 0.165, 0.175);
                let painted_lo = mix(oxide_red, golden_ochre, smoothstep(0.15, 0.50, band_phase));
                let painted_hi = mix(cream_marl, mauve_shale, smoothstep(0.55, 0.92, band_phase));
                let painted_strata = mix(
                    painted_lo,
                    painted_hi,
                    clamp(0.5 + bad_tone * 1.35, 0.0, 1.0),
                );
                let rill_net = clamp(
                    (1.0 - abs(n_mid.g * 2.0 - 1.0)) * 0.56
                        + (1.0 - abs(n_grain.r * 2.0 - 1.0)) * 0.44 * mid_vis,
                    0.0,
                    1.0,
                );
                let bad_rill = smoothstep(0.66, 0.88, rill_net) * (0.35 + 0.65 * hill_unlock) * macro_vis;
                let bad_wash = smoothstep(0.76, 0.93, 1.0 - abs(n_macro_b.r * 2.0 - 1.0))
                    * (1.0 - smoothstep(0.14, 0.30, slope)) * broad_vis;
                var bad_col = mix(base_color * (0.85 + 0.55 * (0.5 + bad_tone)), painted_strata, 0.64);
                bad_col = mix(bad_col, bad_col * vec3<f32>(0.68, 0.60, 0.56), bad_rill * 0.62);
                bad_col = mix(bad_col, vec3<f32>(0.38, 0.33, 0.26), bad_wash * 0.58);
                let bad_2d = g_giant * (0.24 * broad_vis)
                    + g_macro_rib * (0.24 * macro_vis)
                    + g_broad * (0.28 * macro_vis)
                    + g_mid * (0.30 * mid_vis)
                    + g_clump * (0.24 * clump_vis)
                    + g_micro * (0.22 * micro_vis);
                let bad_grad = up * bad_step + east * bad_2d.x + north * bad_2d.y;
                let bad_ao = clamp(
                    1.0 - bad_rill * 0.30 - clamp(-bad_step * 0.65, 0.0, 0.30),
                    0.50,
                    1.0,
                );
                sed_color = mix(sed_color, bad_col, rock_badlands_w);
                sed_grad = mix(sed_grad, bad_grad, rock_badlands_w);
                sed_ao = mix(sed_ao, bad_ao, rock_badlands_w);
                sed_up_tilt = mix(sed_up_tilt, bad_step * 0.70, rock_badlands_w);
            }
        }

        rock_color = mix(cryst_color, sed_color, sedimentary);
        rock_grad = mix(cryst_grad, sed_grad, sedimentary);
        rock_ao = mix(cryst_ao, sed_ao, sedimentary);
        rock_up_tilt = mix(cryst_up_tilt, sed_up_tilt, sedimentary);

        let raw_occ_blend = mix(cryst_raw_occ, sed_ao, sedimentary);
        terminator_break = smoothstep(0.24, 0.64, 1.0 - raw_occ_blend) * rock_presence * 0.66 * mid_vis;
        waterfall_mask = cryst_waterfall * (1.0 - sedimentary) * rock_presence;

        // C. True Triplanar Fractured Cliff Rock Override on Sheer Slopes (slope > ~42°).
        // Decouples steep cliff walls from stretched vertical vertex color toward
        // craggy, horizontally/gently-dipping stratified triplanar mineral rock while
        // preserving regional/climate hue cues and keeping humid volcanic peaks free
        // of horizontal contour bands.
        if (sheer_cliff > 0.001) {
            let dry_cliff = 1.0 - humid_warm;

            // Secondary triplanar fracture/joint octave (9.7 m) bridges 23.7 m slabs and
            // 5.3 m close chips on close-to-mid sheer walls; skipped cleanly beyond 4.8 m/px.
            let frac_blend = (1.0 - smoothstep(1.2, 4.8, footprint)) * detail;
            let frac_vis = frac_blend * mid_vis;
            var frac_rgba = vec4<f32>(0.5, 0.5, 1.0, 0.5);
            var frac_grad = vec3<f32>(0.0);
            var frac_up_tilt = 0.0;
            if (frac_vis > 0.02) {
                let frac_dip = rock_dip * 1.18;
                let frac = sample_rock_gradient_iso_lod(
                    local_p_rock + vec3<f32>(11.3, 4.7 * dry_cliff, -7.9),
                    base_lod_xz,
                    base_lod_zy,
                    base_lod_xy,
                    tri_eff_w,
                    1.0 / 9.7,
                    3.277985,
                    frac_dip,
                    east,
                    up,
                    north,
                    smooth_samp,
                );
                frac_rgba = frac[0];
                frac_grad = frac[1].xyz;
                frac_up_tilt = frac[1].w;
            }

            // Organic gently-dipping horizontal geological rock strata (warped by
            // low-frequency 3D noise so limestone/granite/sandstone beds undulate
            // naturally rather than ruler-straight lines, eliminating vertical corduroy).
            let strata_warp = (n_macro.r - 0.5) * 16.0
                + (n_macro_b.g - 0.5) * 11.0
                + (n_mid.r - 0.5) * 3.4
                + (n_grain.g - 0.5) * 0.9 * mid_vis;
            let strata_y = local_p.y + local_p.x * 0.075 - local_p.z * 0.055 + strata_warp;
            let st_major = terrain_stratum_band(strata_y, 38.0, 0.19);
            let st_mid = terrain_stratum_band(strata_y, 13.7, 0.57);
            let st_thin = terrain_stratum_band(strata_y, 4.3, 0.83);
            let strata_strength = mix(0.76, 1.0, sedimentary) * dry_cliff;
            let sheer_bed_tone = (st_major.x * (0.46 * broad_vis)
                + st_mid.x * (0.36 * macro_vis)
                + st_thin.x * (0.22 * mid_vis)) * strata_strength;
            let ledge_continuity = 0.55
                + 0.45 * smoothstep(0.22, 0.78, n_mid.b * 0.60 + n_macro_mix.g * 0.40);
            let strata_step = clamp(
                (st_major.y * (0.28 * macro_vis)
                    + st_mid.y * (0.46 * mid_vis)
                    + st_thin.y * (0.34 * mid_vis)) * strata_strength * ledge_continuity,
                -0.58,
                0.58,
            );
            let strata_joint_line = clamp(
                (abs(st_mid.y) * 0.24 + abs(st_thin.y) * 0.18 + abs(st_major.y) * 0.16)
                    * strata_strength * ledge_continuity * mid_vis,
                0.0,
                0.52,
            );

            // Reuse already-fetched wall-projected noise octaves instead of 2 fresh
            // triplanar fetches (saves 4-6 4x-aniso taps on every sheer cliff pixel).
            let cliff_mineral_n = mix(n_mid, n_macro_mix, 0.35);
            let cliff_streak_n = mix(
                streak_n,
                vec4<f32>(streak_n.g, streak_n.b, streak_n.r, n_grain.b),
                0.30,
            );

            // Extract regional warmth from normalized chromaticity only so stretched
            // orange clay or smeared valley grass cannot paint sheer cliff faces.
            let warm_arid_cue = smoothstep(1.06, 1.32, base_chroma.r / max(base_chroma.b, 0.25))
                * smoothstep(0.96, 1.18, base_chroma.r / max(base_chroma.g, 0.25))
                * dry_cliff;

            let cliff_block_tone = clamp(
                0.5
                    + (great_rgba.a - 0.5) * (0.58 * macro_vis)
                    + (block_rgba.a - 0.5) * (0.50 * mid_vis)
                    + (frac_rgba.a - 0.5) * (0.44 * frac_vis)
                    + (chip_rgba.a - 0.5) * (0.28 * micro_vis)
                    + (n_grain.b - 0.5) * (0.18 * mid_vis)
                    + (n_micro.b - 0.5) * (0.16 * micro_vis)
                    + (cliff_mineral_n.r - 0.5) * (0.24 * broad_vis)
                    + sheer_bed_tone * 0.34,
                0.0,
                1.0,
            );

            // High-dynamic-range linear mineral rock palettes: near-charcoal fissure stone
            // right next to bone-bright sunlit granite/limestone, plus warm travertine & ochre.
            let cool_lo = mix(vec3<f32>(0.028, 0.031, 0.036), vec3<f32>(0.028, 0.040, 0.026), humid_warm);
            let cool_hi = mix(vec3<f32>(0.285, 0.275, 0.255), vec3<f32>(0.104, 0.116, 0.084), humid_warm);
            let trav_lo = vec3<f32>(0.054, 0.045, 0.034);
            let trav_hi = vec3<f32>(0.305, 0.258, 0.192);
            let ochre_lo = vec3<f32>(0.072, 0.040, 0.022);
            let ochre_hi = vec3<f32>(0.308, 0.188, 0.102);

            let warm_lo = mix(trav_lo, ochre_lo, sedimentary * 0.78);
            let warm_hi = mix(trav_hi, ochre_hi, sedimentary * 0.78);
            let mineral_lo = mix(cool_lo, warm_lo, warm_arid_cue);
            let mineral_hi = mix(cool_hi, warm_hi, warm_arid_cue);

            var sheer_albedo = mix(mineral_lo, mineral_hi, cliff_block_tone);

            // Subtle bed-to-bed mineral stratification (pale limestone/dolomite vs buff beds)
            // while preserving regional rock color.
            let strata_tint = mix(
                vec3<f32>(0.84, 0.85, 0.88),
                vec3<f32>(1.16, 1.11, 1.02),
                clamp(0.5 + sheer_bed_tone * 1.18, 0.0, 1.0),
            );
            sheer_albedo *= mix(vec3<f32>(1.0), strata_tint, strata_strength * 0.88);

            // Tightly clamped regional hue bias preserves red-rock vs pale limestone
            // identity without carrying over saturated vertical vertex smears.
            sheer_albedo *= mix(vec3<f32>(1.0), safe_rock_tint, 0.28 * dry_cliff);

            let iron_pocket = smoothstep(0.56, 0.84, cliff_mineral_n.g * 0.62 + cliff_mineral_n.b * 0.38)
                * mid_vis * dry_cliff;
            let iron_tint = mix(
                vec3<f32>(1.14, 0.96, 0.78),
                vec3<f32>(1.22, 0.86, 0.60),
                warm_arid_cue,
            );
            sheer_albedo *= mix(vec3<f32>(1.0), iron_tint, iron_pocket * 0.36);

            let fresh_cleave = smoothstep(
                0.66,
                0.90,
                mix(block_rgba.a, block_rgba.a * 0.55 + frac_rgba.a * 0.45, frac_blend),
            ) * mid_vis;
            sheer_albedo = mix(
                sheer_albedo,
                sheer_albedo * vec3<f32>(1.24, 1.21, 1.15),
                fresh_cleave * 0.30,
            );

            // Subtle, ledge-interrupted weathering stains (never heavy vertical corduroy bars).
            let dark_streak = smoothstep(0.60, 0.88, cliff_streak_n.r * 0.70 + cliff_streak_n.g * 0.30)
                * (1.0 - strata_joint_line * 0.75) * mid_vis;
            let streak_col = mix(
                vec3<f32>(0.58, 0.60, 0.65),
                vec3<f32>(0.52, 0.45, 0.42),
                warm_arid_cue,
            );
            sheer_albedo *= mix(vec3<f32>(1.0), streak_col, dark_streak * 0.24);

            let calcite_streak = smoothstep(
                0.68,
                0.90,
                cliff_streak_n.b * 0.65 + (1.0 - cliff_streak_n.g) * 0.35,
            ) * mid_vis * warm_arid_cue * (1.0 - sedimentary * 0.5);
            sheer_albedo = mix(
                sheer_albedo,
                sheer_albedo * vec3<f32>(1.18, 1.16, 1.10),
                calcite_streak * 0.20,
            );

            let sheer_up_tilt = mix(cryst_up_tilt, cryst_up_tilt * 0.62 + frac_up_tilt * 0.38, frac_blend)
                + strata_step * 0.55;
            let sheer_lip = clamp(
                1.0 + sheer_up_tilt * mix(0.46, 0.14, humid_warm),
                0.70,
                1.30,
            );
            sheer_albedo *= sheer_lip;

            // Deep triplanar fracture AO + horizontal overhanging bedding-ledge crevice AO.
            let sheer_occ_raw = mix(1.0, great_rgba.b, 0.86 * macro_vis)
                * mix(1.0, block_rgba.b, 0.82 * mid_vis)
                * mix(1.0, frac_rgba.b, 0.80 * frac_vis)
                * mix(1.0, chip_rgba.b, 0.50 * micro_vis);
            let ledge_underhang_ao = clamp(-strata_step * 0.68, 0.0, 0.36) + strata_joint_line * 0.38;
            var sheer_crevice_ao = clamp(
                (0.28 + 0.72 * smoothstep(0.10, 0.86, sheer_occ_raw)) * (1.0 - ledge_underhang_ao),
                0.26,
                1.0,
            );

            // Clinging emerald/olive bush tufts wedged into horizontal sheer cliff ledges.
            let sheer_ledge_bush = smoothstep(0.10, 0.36, sheer_up_tilt)
                * smoothstep(0.28, 0.76, (1.0 - n_mid.a) * 0.55 + (1.0 - n_grain.a) * 0.45 * mid_vis)
                * (1.0 - smoothstep(0.62, 0.84, slope))
                * effective_wy
                * (1.0 - w.w)
                * (1.0 - sedimentary * 0.72)
                * mid_vis;
            if (sheer_ledge_bush > 0.005) {
                let sheer_tuft_col = mix(
                    vec3<f32>(0.018, 0.044, 0.015),
                    vec3<f32>(0.054, 0.106, 0.030),
                    clamp(n_grain.b * 0.6 + n_mid.b * 0.4, 0.0, 1.0),
                );
                let tuft_w = clamp(sheer_ledge_bush * 0.82, 0.0, 0.78);
                sheer_albedo = mix(sheer_albedo, sheer_tuft_col, tuft_w);
                let tuft_edge = smoothstep(0.06, 0.40, tuft_w) * (1.0 - smoothstep(0.55, 0.82, tuft_w));
                sheer_crevice_ao = clamp(
                    sheer_crevice_ao * (1.0 - tuft_edge * 0.36 - tuft_w * 0.14),
                    0.26,
                    1.0,
                );
            }

            // Craggy triplanar fracture relief reinforced with horizontal stepped bedding
            // ledges so raking light sculpts stratified limestone/granite/sandstone tiers.
            var sheer_grad = great_grad * (1.08 * macro_vis)
                + block_grad * (0.92 * mid_vis)
                + frac_grad * (0.82 * frac_vis)
                + chip_grad * (0.48 * micro_vis)
                + up * (strata_step * 0.88);
            if (sedimentary > 0.01) {
                sheer_grad += up * (sed_up_tilt * 0.55 * sedimentary);
            }
            let sg_len = length(sheer_grad);
            if (sg_len > 2.35) {
                sheer_grad *= 2.35 / sg_len;
            }

            let cliff_override = sheer_cliff * (1.0 - waterfall_mask);
            let albedo_decouple = cliff_override * mix(0.92, 0.82, sedimentary);
            rock_color = mix(rock_color, sheer_albedo, albedo_decouple);
            rock_grad = mix(rock_grad, sheer_grad, cliff_override);
            rock_ao = mix(rock_ao, sheer_crevice_ao, cliff_override);
            rock_up_tilt = mix(
                rock_up_tilt,
                sheer_up_tilt,
                cliff_override * (1.0 - sedimentary * 0.4),
            );
            terminator_break = max(
                terminator_break,
                smoothstep(0.20, 0.62, 1.0 - sheer_occ_raw) * rock_presence * cliff_override * 0.78 * mid_vis,
            );
        }

        // D. Volcanic Basalt, Pahoehoe/Aa Lava & Icelandic Lichen/Moss (Family 2 sub 1 / VOLCANIC=69).
        // Never lifted to pale granite: deep charcoal-obsidian basalt with ropy pahoehoe arcs,
        // glassy sheen (roughness 0.48..0.72), jagged aa clinker AO (0.32), and vibrant
        // chartreuse-emerald Icelandic moss colonizing older flows in cool/humid climates.
        if (rock_volcanic_w > 0.005) {
            let lava_flow_t = smoothstep(0.32, 0.68, n_macro_mix.g * 0.62 + n_mid.r * 0.38);
            let basalt_obsidian = vec3<f32>(0.015, 0.016, 0.019);
            let basalt_charcoal = vec3<f32>(0.044, 0.046, 0.052);
            let basalt_ash = vec3<f32>(0.072, 0.064, 0.058);
            var lava_col = mix(basalt_obsidian, basalt_charcoal, clamp(block_tone * 0.82 + 0.10, 0.0, 1.0));
            lava_col = mix(lava_col, basalt_ash, smoothstep(0.58, 0.88, n_macro_mix.r) * (1.0 - lava_flow_t) * 0.48);
            // Subtle warm oxidized scoria pockets on aa lava ridges.
            let scoria_oxid = smoothstep(0.68, 0.90, n_mid.b * 0.6 + n_grain.g * 0.4) * (1.0 - lava_flow_t);
            lava_col = mix(lava_col, vec3<f32>(0.088, 0.040, 0.028), scoria_oxid * 0.42);

            // Lobe-curved ropy pahoehoe flow arcs (non-periodic, band-limited) & glassy glaze.
            let rope_vis = (1.0 - smoothstep(0.18, 1.15, footprint)) * detail;
            let rope_axis_a = normalize(east * 0.76 + north * 0.65);
            let rope_axis_b = normalize(east * (-0.38) + north * 0.925);
            let lobe_mix = smoothstep(0.30, 0.70, n_macro_mix.g);
            let rope_axis = normalize(mix(rope_axis_a, rope_axis_b, lobe_mix));
            let rope_phase = (dot(position_m, rope_axis) / 2.13
                + (n_mid.r - 0.5) * 6.4
                + (n_macro_mix.b - 0.5) * 9.5
                + (n_grain.g - 0.5) * 2.2 * mid_vis) * 6.28318530718;
            let pahoehoe_rope = smoothstep(0.38, 0.78, lava_flow_t) * (1.0 - sheer_cliff * 0.75) * rope_vis;
            let rope_grad = rope_axis * (cos(rope_phase) * 0.36 * pahoehoe_rope);
            lava_col *= 1.0 + sin(rope_phase) * (0.13 * pahoehoe_rope);

            // Jagged aa clinker relief vs smoother ropy pahoehoe shells.
            let aa_weight = 1.0 - lava_flow_t;
            let lava_aa_2d = g_clump * (0.36 * clump_vis) + g_micro * (0.34 * micro_vis);
            var lava_grad = mix(
                block_grad * (0.62 * mid_vis) + chip_grad * (0.34 * micro_vis) + rope_grad,
                rock_grad * 1.08 + east * lava_aa_2d.x + north * lava_aa_2d.y,
                max(aa_weight, sheer_cliff),
            );
            let lg_len = length(lava_grad);
            if (lg_len > 2.0) {
                lava_grad *= 2.0 / lg_len;
            }
            let aa_clinker_ao = clamp(
                0.32 + 0.68 * (block_rgba.b * 0.55 + n_grain.a * 0.45 * mid_vis + (1.0 - mid_vis) * 0.45),
                0.32,
                1.0,
            );
            var lava_ao = mix(clamp(0.55 + 0.45 * rock_ao, 0.48, 1.0), aa_clinker_ao, max(aa_weight, sheer_cliff));

            // Glassy obsidian pahoehoe sheen (roughness 0.48..0.72) vs rough scoria clinker.
            let pahoehoe_glaze = clamp(lava_flow_t * (0.55 + 0.45 * smoothstep(0.35, 0.78, block_tone)), 0.0, 1.0);
            var lava_rough = mix(0.72, 0.48, pahoehoe_glaze);
            lava_rough = mix(lava_rough, 0.88, aa_weight * 0.75);
            var lava_gloss = mix(0.14, 0.38, pahoehoe_glaze * (1.0 - aa_weight * 0.65));

            // Vibrant chartreuse-emerald Icelandic moss/lichen colonizing older flows in cool/humid climates.
            let cool_humid = smoothstep(0.46, 0.78, climate_env.z)
                * (1.0 - smoothstep(18.0, 28.0, climate_env.y))
                * smoothstep(-4.0, 4.0, climate_env.y);
            let moss_climate = clamp(max(cool_humid, humid_warm * 0.72), 0.0, 1.0);
            let moss_age = smoothstep(0.34, 0.74, n_macro_mix.r * 0.62 + n_mid.g * 0.38);
            let moss_cushion = smoothstep(
                0.22,
                0.72,
                (1.0 - n_mid.a) * 0.55 + (1.0 - n_grain.a) * 0.45 * mid_vis,
            );
            let lava_moss = clamp(
                moss_age * moss_cushion * moss_climate * (1.0 - smoothstep(0.34, 0.66, slope)),
                0.0,
                0.88,
            );
            if (lava_moss > 0.005) {
                let moss_deep = vec3<f32>(0.044, 0.114, 0.024);
                let moss_chartreuse = vec3<f32>(0.158, 0.218, 0.036);
                let iceland_moss = mix(moss_deep, moss_chartreuse, clamp(n_grain.b * 0.58 + n_mid.b * 0.42, 0.0, 1.0));
                lava_col = mix(lava_col, iceland_moss, lava_moss);
                let moss_rim = smoothstep(0.08, 0.42, lava_moss) * (1.0 - smoothstep(0.55, 0.86, lava_moss));
                lava_ao = clamp(lava_ao * (1.0 - moss_rim * 0.28), 0.32, 1.0);
                let moss_2d = g_clump * (0.44 * clump_vis)
                    + g_hummock * (0.36 * clump_vis)
                    + g_micro * (0.30 * micro_vis);
                lava_grad = mix(
                    lava_grad,
                    east * moss_2d.x + north * moss_2d.y,
                    lava_moss * 0.75,
                );
                lava_rough = mix(lava_rough, 0.94, lava_moss);
                lava_gloss = mix(lava_gloss, 0.06, lava_moss);
            }

            rock_color = mix(rock_color, lava_col, rock_volcanic_w);
            rock_grad = mix(rock_grad, lava_grad, rock_volcanic_w);
            rock_ao = mix(rock_ao, lava_ao, rock_volcanic_w);
            rock_rough_out = mix(rock_rough_out, lava_rough, rock_volcanic_w);
            rock_gloss_out = mix(rock_gloss_out, lava_gloss, rock_volcanic_w);
            rock_moss_stand = max(rock_moss_stand, lava_moss * rock_volcanic_w * 0.78);
        }

        // E. Coastal Karst Limestone (Family 2 sub 3): pale weathered bone-cream & silver-grey
        // stratified limestone with horizontal dissolution bedding joints & vertical karren flutes.
        if (rock_karst_w > 0.005) {
            let karst_lo = vec3<f32>(0.155, 0.150, 0.138);
            let karst_hi = vec3<f32>(0.50, 0.475, 0.42);
            let karst_y = local_p.y + (n_macro_mix.r - 0.5) * 4.5;
            let k_bed = terrain_stratum_band(karst_y, 12.0, 0.31);
            let k_fine = terrain_stratum_band(karst_y, 3.2, 0.73);
            let k_tone = clamp(block_tone * 0.65 + (0.5 + k_bed.x * 0.45 + k_fine.x * 0.25) * 0.35, 0.0, 1.0);
            var karst_col = mix(karst_lo, karst_hi, k_tone);
            // Warm buff calcite pockets & dark grey vertical karren rain-flute streaks.
            let calcite = smoothstep(0.58, 0.86, n_macro_mix.g * 0.6 + n_mid.b * 0.4);
            karst_col = mix(karst_col, karst_col * vec3<f32>(1.14, 1.06, 0.90), calcite * 0.38);
            let karren_flute = smoothstep(0.58, 0.86, streak_n.r * 0.68 + streak_n.g * 0.32)
                * smoothstep(0.24, 0.54, slope) * mid_vis;
            karst_col *= mix(vec3<f32>(1.0), vec3<f32>(0.58, 0.60, 0.64), karren_flute * 0.28);
            let k_step = clamp((k_bed.y * 0.30 + k_fine.y * 0.24) * smoothstep(0.15, 0.45, slope) * mid_vis, -0.40, 0.40);
            let karst_grad = rock_grad * 0.86 + up * k_step;
            let karst_ao = clamp(rock_ao * (1.0 - clamp(-k_step * 0.55, 0.0, 0.24)), 0.30, 1.0);
            rock_color = mix(rock_color, karst_col, rock_karst_w);
            rock_grad = mix(rock_grad, karst_grad, rock_karst_w);
            rock_ao = mix(rock_ao, karst_ao, rock_karst_w);
        }

        final_color += (rock_color - base_color) * rock_presence;
        final_grad += rock_grad * rock_presence;
        final_ao += (rock_ao - 1.0) * rock_presence;
        final_rough += (rock_rough_out - default_rock_rough) * rock_presence;
        final_gloss += (rock_gloss_out - default_rock_gloss) * rock_presence;
        final_stand += rock_moss_stand * rock_presence;
        if (need_snow) {
            snow_rock_grad = rock_grad;
            snow_rock_ao = rock_ao;
            snow_rock_up_tilt = rock_up_tilt;
        }
    }

    // -------------------------------------------------------------------------
    // 2. Lidar-Relief Ecological Hillsides, Moorland & Scree Veins (50 m..20 km).
    // -------------------------------------------------------------------------
    if (need_soft_veg) {
        var veg_color = base_color;
        var veg_grad = vec3<f32>(0.0);
        var veg_ao = 1.0;
        var veg_rough = 0.95;
        var veg_gloss = 0.055;
        var veg_stand = 1.0;
        if (reclaimed_veg > 0.001) {
            let reclaim_frac = clamp(reclaimed_veg / effective_wy, 0.0, 1.0);
            let tropical_moss = vec3<f32>(0.046, 0.094, 0.034);
            veg_color = mix(veg_color, tropical_moss, reclaim_frac * 0.82);
        }

        // Multi-scale living ecosystem mosaic (443 m + 256 m + 48 m + 20 m + 6 m)
        // reuses `n_grain` (decorrelated channels, retaining cellular `.a`) to avoid
        // a redundant 4x-aniso fetch on every vegetation pixel.
        let n_clump = vec4<f32>(n_grain.g, n_grain.r, n_grain.r, n_grain.a);

        // Crisp high-frequency micro-canopy & ground speckle active from 0 m out to >2 km.
        let canopy_speckle = clamp(
            0.5
                + (n_mid.b - 0.5) * (0.58 * macro_vis)
                + (n_grain.b - 0.5) * (0.64 * mid_vis)
                + (n_clump.b - 0.5) * (0.54 * mid_vis)
                + (n_micro.b - 0.5) * (0.46 * micro_vis),
            0.0,
            1.0,
        );

        let broad_drift = (n_macro_mix.r - 0.5) * 0.46 * broad_vis
            + (n_mid.r - 0.5) * 0.28 * macro_vis
            + (canopy_speckle - 0.5) * 0.34 * mid_vis;
        // Contrast-stretch fBM channels around 0.5 so multi-scale ecological
        // zones (golden tussock crests, vibrant emerald hollows, dark chaparral
        // & dwarf-pine clumps) genuinely break up uniform open hillsides.
        let dry_field = clamp(
            0.5 + (n_macro_mix.g - 0.5) * 2.15 + (n_mid.g - 0.5) * 1.05,
            0.0,
            1.0,
        );
        let lush_field = clamp(
            0.5 + (0.5 - n_macro_mix.r) * 2.15 + (0.5 - n_macro_b.g) * 0.95 + (n_mid.r - 0.5) * 1.05,
            0.0,
            1.0,
        );
        let dry_tussock = smoothstep(0.40, 0.78, dry_field) * broad_vis;
        let lush_hollow = smoothstep(0.40, 0.76, lush_field) * broad_vis;
        let gully_channel = smoothstep(0.54, 0.84, 1.0 - abs(n_macro_b.r * 2.0 - 1.0)) * macro_vis;

        veg_color *= (1.0 + broad_drift);
        // Sun-cured golden-ochre dry grass & exposed soil/gravel crests vs deep
        // sunlit emerald-green slopes & drainage bowls (eliminating muddy grey/beige).
        veg_color = mix(
            veg_color,
            veg_color * vec3<f32>(1.32, 1.08, 0.50),
            dry_tussock * mix(0.24, 0.60, dry_climate),
        );
        veg_color = mix(
            veg_color,
            veg_color * vec3<f32>(0.58, 1.32, 0.44),
            clamp(lush_hollow * 0.62 + gully_channel * 0.34, 0.0, 0.76),
        );

        var scree_vein = 0.0;
        var scrub_clump = 0.0;
        let hill_slope = smoothstep(0.030, 0.22, slope);
        // Humid warm peaks stay rich layered tropical greens with zero dead brown
        // heather/bracken or grey scree; temperate/coastal/alpine hillsides get
        // dense high-contrast cypress/chaparral/juniper scrub, heather, ochre erosion
        // breaks & rocky scree veins.
        if (humid_warm < 0.95) {
            // 1) Dense, high-contrast dark cypress/chaparral/juniper/coastal-sage
            // scrub carpeted in ragged cellular bush clumps + granular canopy speckles.
            let scrub_field = clamp(
                0.5
                    + (n_macro.g - 0.5) * 2.15
                    + (0.52 - n_macro.a) * 1.00
                    + (n_mid.r - 0.5) * 0.92,
                0.0,
                1.0,
            );
            let scrub_macro = smoothstep(0.42, 0.70, scrub_field + gully_channel * 0.30) * broad_vis;
            let bush_mound = smoothstep(
                0.24,
                0.74,
                (1.0 - n_mid.a) * 0.54
                    + (1.0 - n_grain.a) * 0.24 * mid_vis
                    + (1.0 - n_clump.a) * 0.22 * mid_vis,
            );
            let canopy_break = smoothstep(0.22, 0.80, bush_mound * 0.74 + canopy_speckle * 0.42);
            let scrub_density = mix(0.38, 1.0, canopy_break) * (0.64 + 0.36 * hill_slope);
            scrub_clump = clamp(scrub_macro * scrub_density * dry_climate, 0.0, 0.94);
            let scrub_dark = vec3<f32>(0.016, 0.036, 0.013);
            let scrub_olive = vec3<f32>(0.044, 0.072, 0.022);
            let scrub_leaf_t = clamp(
                n_clump.b * 0.44 + n_mid.b * 0.32 + n_grain.b * 0.24,
                0.0,
                1.0,
            );
            let scrub_col = mix(scrub_dark, scrub_olive, scrub_leaf_t)
                * (0.78 + 0.44 * canopy_speckle);
            veg_color = mix(veg_color, scrub_col, scrub_clump * 0.90);

            // 2) Warm moorland bracken, alpine heather & dark peat hollows.
            let heather_field = clamp(
                0.5 + (n_macro.g - 0.5) * 1.85 + (n_macro_b.r - 0.5) * 1.10 + (n_mid.r - 0.5) * 0.90,
                0.0,
                1.0,
            );
            let bracken = smoothstep(0.52, 0.80, heather_field)
                * hill_slope * dry_climate * broad_vis * (1.0 - scrub_clump * 0.65);
            let heather_purple = smoothstep(
                0.54,
                0.82,
                clamp(0.5 + (n_macro_b.b - 0.5) * 1.9 + (n_mid.b - 0.5) * 1.0, 0.0, 1.0),
            ) * hill_slope * dry_climate * macro_vis * (1.0 - scrub_clump * 0.55);
            veg_color = mix(veg_color, vec3<f32>(0.128, 0.074, 0.032), bracken * 0.40);
            veg_color = mix(veg_color, vec3<f32>(0.086, 0.056, 0.064), heather_purple * 0.28);

            // 3) Warm exposed ochre-earth erosion cut scars on steeper dry coastal & canyon breaks.
            let veg_scar_slope = smoothstep(0.20, 0.34, slope) * (1.0 - smoothstep(0.48, 0.62, slope));
            let veg_scar_field = clamp(
                0.5
                    + (n_macro_b.g - 0.5) * 1.95
                    + (n_mid.g - 0.5) * 1.10
                    + (1.0 - abs(n_macro.r * 2.0 - 1.0) - 0.5) * 0.85,
                0.0,
                1.0,
            );
            let veg_earth_scar = smoothstep(0.58, 0.82, veg_scar_field)
                * veg_scar_slope
                * dry_climate
                * (1.0 - scrub_clump * 0.78)
                * macro_vis;
            let veg_scar_col = mix(
                vec3<f32>(0.165, 0.086, 0.036),
                vec3<f32>(0.262, 0.142, 0.058),
                clamp(n_mid.b * 0.5 + n_grain.b * 0.5, 0.0, 1.0),
            );
            veg_color = mix(veg_color, veg_scar_col, veg_earth_scar * 0.72);

            // 4) Stony scree veins, weathered limestone/granite gravel & eroded rills
            // breaking crisply across alpine pastures & mountain flanks below rocky ribs.
            let scree_ribbon = clamp(
                (1.0 - abs(n_mid.g * 2.0 - 1.0)) * 0.52
                    + outcrop_signal * 0.38
                    + (0.5 - n_clump.r) * 0.42 * mid_vis
                    + (n_grain.b - 0.5) * 0.28 * mid_vis,
                0.0,
                1.0,
            );
            scree_vein = smoothstep(0.56, 0.80, scree_ribbon)
                * smoothstep(0.045, 0.20, slope)
                * dry_climate * macro_vis * (1.0 - scrub_clump * 0.72);
            let scree_col = vec3<f32>(0.184, 0.175, 0.158)
                * mix(vec3<f32>(1.0), safe_rock_tint, 0.32)
                * (0.68 + 0.62 * clamp(n_mid.b * 0.5 + n_grain.b * 0.5, 0.0, 1.0));
            veg_color = mix(veg_color, scree_col, scree_vein * 0.78);
        } else {
            // Layered tropical cloud-forest canopy: sunlit emerald-lime crowns vs
            // deep shadowed viridian fern hollows (zero horizontal contour bands).
            let lush_slope = smoothstep(0.12, 0.52, slope);
            let fern_hollow = smoothstep(0.45, 0.82, n_macro_b.g * 0.6 + n_mid.b * 0.4) * macro_vis;
            veg_color = mix(veg_color, veg_color * vec3<f32>(0.84, 1.18, 0.76), lush_slope * 0.34);
            veg_color = mix(veg_color, veg_color * vec3<f32>(0.64, 0.84, 0.62), fern_hollow * 0.32);
        }

        // Mute excess blue so savannahs, meadows, and Mediterranean hillsides stay rich & earthy.
        let blue_ceiling = max(veg_color.r, veg_color.g) * 0.72;
        veg_color.b = mix(veg_color.b, min(veg_color.b, blue_ceiling), 0.52);

        // Close-range alpine/temperate meadow vitality & fine turf/pebble tonal grain
        // on low-slope meadows so sunlit grass reads rich, granular, and alive up close.
        let meadow_close = (1.0 - smoothstep(0.16, 0.38, slope))
            * close_vis * dry_climate * (1.0 - scree_vein * 0.85);
        if (meadow_close > 0.005) {
            let micro_grain = 1.0
                + (n_micro.b - 0.5) * (0.24 * close_vis)
                + (n_micro.a - 0.5) * (0.14 * close_vis);
            veg_color *= micro_grain;
            let turf_luma = dot(veg_color, vec3<f32>(0.2126, 0.7152, 0.0722));
            let enriched_turf = mix(vec3<f32>(turf_luma), veg_color, 1.24)
                * vec3<f32>(0.94, 1.07, 0.88);
            veg_color = mix(veg_color, max(enriched_turf, vec3<f32>(0.0)), meadow_close * 0.65);
        }

        // Deep under-canopy micro-shadow AO (0.48..1.0) + turf/gully cavity depth so
        // every bush mound, tussock, and rock bench pops crisply in raking light.
        let micro_turf_ao = mix(
            1.0,
            0.72 + 0.28 * smoothstep(0.08, 0.72, n_micro.a * 0.62 + n_micro.b * 0.38),
            micro_vis * 0.86,
        );
        let mid_canopy_ao = mix(
            1.0,
            0.76 + 0.24 * smoothstep(0.14, 0.78, canopy_speckle),
            mid_vis * 0.66,
        );
        let bush_cavity_ao = 1.0 - scrub_clump * (0.36 * (1.0 - canopy_speckle) + 0.16) * macro_vis;
        let macro_gully_ao = 1.0 - (gully_channel * 0.18 + scree_vein * 0.14) * hill_slope * macro_vis;
        veg_ao = clamp(micro_turf_ao * mid_canopy_ao * bush_cavity_ao * macro_gully_ao, 0.48, 1.0);

        // Subtle ecological roughness modulation (damp moss/scree vs dry tussock).
        veg_rough = clamp(
            0.95 + dry_tussock * 0.025 - lush_hollow * 0.03 - scree_vein * 0.05 + scrub_clump * 0.02,
            0.87,
            0.98,
        );

        // Bold 5-scale Lidar shadow-catching relief + strong 3D bump-mapped scrub/tussock
        // crowns from `landscape_slope_tex` so hillsides read as dense living carpets,
        // reinforced with close-range hummock/turf/pebble relief to break up DEM facets.
        let hill_relief = mix(0.95, 1.88, smoothstep(0.03, 0.26, slope));
        var veg_grad_2d = (g_giant * (0.48 * broad_vis)
            + g_macro_rib * (0.44 * macro_vis)
            + g_broad * (0.44 * macro_vis)
            + g_broad_rib * (0.46 * mid_vis)
            + g_mid * (0.48 * mid_vis)
            + g_clump * (0.36 * clump_vis)
            + g_micro * (0.38 * micro_vis)) * hill_relief
            + (g_hummock * 0.24 + g_clump * 0.30 + g_turf_mound * 0.26 + g_micro * 0.36) * gentle_close
            + g_pebble * (0.30 * gentle_pebble)
            + (g_mid * (0.46 * mid_vis) + g_clump * (0.48 * clump_vis) + g_micro * (0.38 * micro_vis)) * scrub_clump
            + (g_broad_rib * (0.32 * macro_vis) + g_mid * (0.38 * mid_vis)) * scree_vein;
        let vg_len = length(veg_grad_2d);
        if (vg_len > 1.52) {
            veg_grad_2d *= 1.52 / vg_len;
        }
        veg_grad = east * veg_grad_2d.x + north * veg_grad_2d.y;

        // Sub 1: Wetland / Marsh / Peatland (WETLAND=70).
        if (sub.y > 0.005) {
            let wet_sub = wetland_surface_material(
                base_color, slope, n_macro, n_macro_mix, n_mid, n_grain, n_micro,
                g_giant, g_broad, g_mid, g_clump, g_hummock, g_turf_mound, g_micro,
                east, north,
                broad_vis, macro_vis, mid_vis, clump_vis, micro_vis, gentle_close, climate_env,
            );
            veg_color = mix(veg_color, wet_sub.color, sub.y);
            veg_grad = mix(veg_grad, wet_sub.grad, sub.y);
            veg_ao = mix(veg_ao, wet_sub.ao, sub.y);
            veg_rough = mix(veg_rough, wet_sub.roughness, sub.y);
            veg_gloss = mix(veg_gloss, wet_sub.gloss_scale, sub.y);
            veg_stand = mix(veg_stand, wet_sub.standing_cover, sub.y);
        }

        // Sub 2: Arid Heath / Mallee / Spinifex / Steppe.
        if (sub.z > 0.005) {
            let h_soil = mix(
                base_color * vec3<f32>(1.14, 0.94, 0.72),
                vec3<f32>(0.185, 0.132, 0.074),
                0.48,
            ) * (0.86 + 0.28 * n_mid.g);
            let h_bush = smoothstep(
                0.26,
                0.74,
                (1.0 - n_mid.a) * 0.54 + (1.0 - n_grain.a) * 0.46 * mid_vis,
            );
            let h_patch = smoothstep(0.30, 0.74, n_macro_mix.g * 0.62 + n_mid.r * 0.38) * (0.35 + 0.65 * h_bush);
            let mallee_sage = vec3<f32>(0.058, 0.078, 0.044);
            let spinifex_gold = vec3<f32>(0.148, 0.126, 0.056);
            let h_shrub_col = mix(mallee_sage, spinifex_gold, clamp(n_grain.b * 0.60 + n_mid.b * 0.40, 0.0, 1.0));
            let heath_col = mix(h_soil, h_shrub_col, clamp(h_patch * 0.88, 0.0, 0.88));
            let heath_ao = clamp(1.0 - h_patch * (0.30 + 0.16 * (1.0 - n_grain.b)) * mid_vis, 0.52, 1.0);
            let heath_2d = g_giant * (0.28 * broad_vis)
                + g_macro_rib * (0.28 * macro_vis)
                + g_broad_rib * (0.30 * mid_vis)
                + g_mid * (0.36 * mid_vis)
                + (g_clump * 0.44 + g_hummock * 0.34) * (0.35 + 0.65 * h_patch) * clump_vis
                + (g_turf_mound * 0.26 + g_micro * 0.30) * gentle_close
                + g_pebble * (0.24 * gentle_pebble);
            let heath_grad = east * heath_2d.x + north * heath_2d.y;
            veg_color = mix(veg_color, heath_col, sub.z);
            veg_grad = mix(veg_grad, heath_grad, sub.z);
            veg_ao = mix(veg_ao, heath_ao, sub.z);
            veg_rough = mix(veg_rough, 0.94, sub.z);
            veg_stand = mix(veg_stand, clamp(h_patch * 0.72, 0.0, 0.72), sub.z);
        }

        // Sub 3: Tundra / Sub-Arctic Lichen & Frost-Heave Polygons.
        if (sub.w > 0.005) {
            let lichen_mat = smoothstep(0.38, 0.78, n_macro_mix.r * 0.55 + n_mid.b * 0.45);
            let berry_cushion = smoothstep(0.56, 0.84, n_macro_b.g * 0.60 + n_grain.r * 0.40);
            let frost_crack = smoothstep(0.68, 0.90, n_grain.a * 0.55 + n_mid.a * 0.45) * mid_vis;
            let lichen_col = vec3<f32>(0.23, 0.25, 0.19) * (0.86 + 0.28 * n_micro.b * micro_vis);
            let bearberry_col = vec3<f32>(0.142, 0.052, 0.036);
            let peat_trough = vec3<f32>(0.044, 0.038, 0.030);
            var tundra_col = mix(base_color * 0.92, lichen_col, lichen_mat * 0.68);
            tundra_col = mix(tundra_col, bearberry_col, berry_cushion * 0.56);
            tundra_col = mix(tundra_col, peat_trough, frost_crack * 0.52);
            let tundra_ao = clamp(1.0 - frost_crack * 0.34 - (1.0 - n_micro.a) * 0.16 * micro_vis, 0.54, 1.0);
            let tundra_2d = g_giant * (0.30 * broad_vis)
                + g_broad * (0.30 * macro_vis)
                + g_mid * (0.34 * mid_vis)
                + (g_clump * 0.32 + g_hummock * 0.28) * clump_vis
                + (g_turf_mound * 0.24 + g_micro * 0.28) * gentle_close
                + g_pebble * (0.28 * gentle_pebble);
            let tundra_grad = east * tundra_2d.x + north * tundra_2d.y;
            veg_color = mix(veg_color, tundra_col, sub.w);
            veg_grad = mix(veg_grad, tundra_grad, sub.w);
            veg_ao = mix(veg_ao, tundra_ao, sub.w);
            veg_rough = mix(veg_rough, 0.93, sub.w);
            veg_gloss = mix(veg_gloss, 0.065, sub.w);
            veg_stand = mix(veg_stand, 0.45, sub.w);
        }

        final_color += (veg_color - base_color) * veg_w_total;
        final_grad += veg_grad * veg_w_total;
        final_ao += (veg_ao - 1.0) * veg_w_total;
        final_rough += (veg_rough - 0.95) * veg_w_total;
        final_gloss += (veg_gloss - 0.055) * veg_w_total;
        final_stand += (veg_stand - 1.0) * veg_w_total * soft_stand_scale;
    }

    // -------------------------------------------------------------------------
    // 3. Aggregate Ground: Pure Desert Dunes (sub 0), Coastal Calcareous Dunes &
    //    Heath Scrub (sub 1), Evaporite Salt Flats (sub 2 / SALT=67), Red Outback
    //    & Badlands Clay (sub 3 / SOIL=66), with full mid-altitude (300-800 m) relief.
    // -------------------------------------------------------------------------
    if (need_soft_sand) {
        var sand_color = base_color;
        var sand_grad = vec3<f32>(0.0);
        var sand_ao = 1.0;
        var sand_rough = 0.94;
        var sand_gloss = 0.055;
        var sand_stand = 0.0;
        // Sub 0: Pure Silky Wind-Blown Desert Dune Sand (Sahara Erg Chebbi / Namib).
        // Macro dune crests, slip faces, and cast shadows come from real 3D mesh geometry;
        // the shader stays blotch-free and uniform with delicate close-range windward ripples.
        var dune_color = base_color;
        var dune_grad = vec3<f32>(0.0);
        var dune_ao = 1.0;
        var dune_rough = 0.92;
        var dune_gloss = 0.072;
        if (sub.x > 0.005) {
            // Silky, near-uniform luminous sand preserving 96-100% of base_color
            // (gentle broad/mid drift only; zero ridged veining or analytic wave banding).
            let sand_drift = (n_macro_mix.r - 0.5) * 0.05 * broad_vis
                + (n_mid.r - 0.5) * 0.03 * mid_vis;
            dune_color = base_color * (1.0 + sand_drift);

            // Ultra-clean wind-drift contour softness; real 3D mesh supplies macro dune relief
            // through L12/L13 (`footprint <= 36 m`), while distant sand seas beyond L12
            // smoothly fade in clean sweeping analytical dune crests so dunes continue to
            // the horizon without any tile-boundary mottling step.
            let dune_2d = g_broad * (0.015 * macro_vis) + g_micro * (0.015 * gentle_close);
            dune_grad = east * dune_2d.x + north * dune_2d.y;

            let far_dune_vis = smoothstep(68.0, 128.0, footprint)
                * (1.0 - smoothstep(180.0, 320.0, footprint))
                * (1.0 - smoothstep(0.14, 0.34, slope));
            if (far_dune_vis > 0.005) {
                let d_dir_a = normalize(east * 0.4695 + north * 0.8829); // ~28 deg matching cliff_relief
                let d_warp_a = (n_macro_b.r - 0.5) * 1.6;
                let d_phase_a = (dot(position_m, d_dir_a) / 256.0 + d_warp_a) * 6.28318530718;
                let d_env_a = 0.55 + 0.45 * smoothstep(0.22, 0.78, n_macro.r);
                let d_slope_a = (cos(d_phase_a) + 0.32 * cos(d_phase_a * 2.0 + 0.55)) * d_env_a;
                dune_grad += d_dir_a * (d_slope_a * 0.22 * far_dune_vis);
                dune_color *= 1.0 + sin(d_phase_a) * d_env_a * 0.025 * far_dune_vis;
            }

            // Delicate windward-only aeolian ripples (0.24 m wavelength, ~2.75 deg slope,
            // zero albedo modulation), Nyquist-faded and masked off steep geometric slip faces.
            let windward_ripple_mask = 1.0 - smoothstep(0.06, 0.14, slope);
            let ripple_vis = (1.0 - smoothstep(0.020, 0.090, footprint)) * micro_vis * windward_ripple_mask;
            if (ripple_vis > 0.005) {
                let ripple_dir_a = normalize(east * 0.84 + north * 0.54);
                let ripple_perp = normalize(-east * 0.54 + north * 0.84);
                let ripple_dir_b = normalize(ripple_dir_a * 0.988 + ripple_perp * 0.156);
                let r_warp_a = (n_micro.r - 0.5) * 2.0 + (n_mid.r - 0.5) * 2.6;
                let r_phase_a = (dot(position_m, ripple_dir_a) / 0.24 + r_warp_a) * 6.28318530718;
                let r_warp_b = (n_micro.b - 0.5) * 1.8 - (n_mid.r - 0.5) * 1.6;
                let r_phase_b = (dot(position_m, ripple_dir_b) / 0.255 + r_warp_b) * 6.28318530718;
                let r_mix = smoothstep(0.25, 0.75, n_micro.r * 0.6 + n_mid.r * 0.4);
                let r_slope_a = (cos(r_phase_a) + 0.18 * cos(r_phase_a * 2.0)) * 0.85;
                let r_slope_b = (cos(r_phase_b) + 0.18 * cos(r_phase_b * 2.0)) * 0.85;
                dune_grad += mix(ripple_dir_a * r_slope_a, ripple_dir_b * r_slope_b, r_mix) * (0.048 * ripple_vis);
            }

            // Pure silky AO (0.96..1.0) with no fake wave troughs or Worley blotches.
            dune_ao = clamp(1.0 - (1.0 - n_micro.r) * 0.025 * micro_vis, 0.96, 1.0);

            // Fine dry-silica quartz micro-grain roughness on close desert sand.
            let dune_grain = smoothstep(0.62, 0.92, n_micro.b * 0.72 + n_mid.b * 0.28) * micro_vis;
            dune_rough = clamp(0.92 - dune_grain * 0.06, 0.86, 0.93);
            dune_gloss = clamp(0.070 + dune_grain * 0.032, 0.065, 0.105);
        }

        // Sub 1: Coastal Beach, Shallow Seabed & Elevated Barrier Dune Sand.
        // Active beach & foreshore (`elev_above_sea_m <= 7.5 m`, including submerged
        // sandy seabed down to `-8 m`): preserves 94-100% of `base_color` (white silica,
        // golden quartz, volcanic black basalt, pink coral, shingle) with silky wave-graded
        // smoothness and delicate band-limited micro-ripples (zero green scrub blotches or
        // lumpy hillocks). Elevated coastal barrier dunes (`> 9 m`, blended `7.5..14.0 m`)
        // smoothly fade in natural dune stabilization and restrained coastal sage scrub.
        var coastal_color = base_color;
        var coastal_grad = vec3<f32>(0.0);
        var coastal_ao = 1.0;
        var coastal_rough = 0.90;
        var coastal_gloss = 0.07;
        var coastal_stand = 0.0;
        if (sub.y > 0.005) {
            let dune_elev_w = smoothstep(7.5, 14.0, elev_above_sea_m);

            // 1. Active beach & foreshore: silky, uniform sand preserving 94-100% of `base_color`.
            let beach_drift = (n_macro_mix.r - 0.5) * 0.065 * broad_vis
                + (n_mid.g - 0.5) * 0.035 * mid_vis;
            let beach_color = base_color * (1.0 + beach_drift);

            // Delicate, fine, band-limited wind/swash micro-ripples (`0.58 m` wavelength,
            // low amplitude `0.045`), fading smoothly out in wet swash and underwater.
            let dry_ripple_gate = smoothstep(0.15, 0.85, elev_above_sea_m);
            let beach_ripple_vis = (1.0 - smoothstep(0.05, 0.24, footprint)) * micro_vis * dry_ripple_gate;
            let beach_2d = g_broad * (0.015 * macro_vis) + g_micro * (0.035 * gentle_close);
            var beach_grad = east * beach_2d.x + north * beach_2d.y;
            if (beach_ripple_vis > 0.005) {
                let swash_axis = normalize(east * 0.76 + north * 0.65);
                let b_ripple_c = dot(position_m, swash_axis) / 0.58
                    + (n_mid.r - 0.5) * 1.6 + (n_macro_b.g - 0.5) * 0.8;
                let b_phase = b_ripple_c * 6.28318530718;
                beach_grad += swash_axis * (cos(b_phase) * (0.045 * beach_ripple_vis));
            }
            // Subtle rounded pebble/shingle micro-texture on cool neutral shingle coves.
            let shingle_cue = smoothstep(0.10, 0.20, base_luma)
                * (1.0 - smoothstep(0.36, 0.52, base_luma))
                * (1.0 - smoothstep(1.08, 1.24, base_color.r / max(base_color.b, 0.01)))
                * dry_ripple_gate;
            beach_grad += (east * g_pebble.x + north * g_pebble.y) * (0.14 * gentle_pebble * shingle_cue);

            // Subtle fine sand-grain micro-sparkle/micro-roughness (`0.86..0.92` dry sand).
            let grain_sparkle = smoothstep(0.68, 0.92, n_micro.b * 0.65 + n_grain.b * 0.35)
                * micro_vis * dry_ripple_gate;
            let beach_rough = clamp(0.90 - grain_sparkle * 0.04 + shingle_cue * 0.02, 0.86, 0.92);
            let beach_gloss = clamp(0.065 + grain_sparkle * 0.035, 0.06, 0.10);
            let beach_ao = clamp(1.0 - (1.0 - n_micro.a) * 0.025 * micro_vis, 0.96, 1.0);

            if (dune_elev_w <= 0.001) {
                coastal_color = beach_color;
                coastal_grad = beach_grad;
                coastal_ao = beach_ao;
                coastal_rough = beach_rough;
                coastal_gloss = beach_gloss;
                coastal_stand = 0.0;
            } else {
                // 2. Elevated coastal barrier dunes (`> 9 m`, e.g. Hutt Lagoon 15-45 m ridges):
                // preserve `base_color` while fading in natural dune crests & cleaner sage-olive scrub.
                let dune_axis = normalize(east * 0.82 + north * 0.57);
                let dune_axis_b = normalize(east * 0.54 + north * 0.84);
                let ridge_60_vis = (1.0 - smoothstep(10.0, 44.0, footprint)) * detail;
                let ridge_18_vis = (1.0 - smoothstep(2.2, 10.0, footprint)) * detail;
                let dune_env_60 = 0.42 + 0.58 * smoothstep(0.22, 0.78, n_macro_b.r * 0.55 + n_macro.g * 0.45);
                let dune_env_18 = 0.42 + 0.58 * smoothstep(0.20, 0.80, n_macro_mix.r);
                let ridge_60_c = dot(position_m, dune_axis) / 67.0
                    + (n_macro.r - 0.5) * 2.4
                    + (n_macro_b.g - 0.5) * 1.9;
                let ridge_18_c = dot(position_m, dune_axis_b) / 21.7
                    + (n_mid.r - 0.5) * 2.1
                    + (n_macro_mix.g - 0.5) * 1.6;
                let p60 = ridge_60_c * 6.28318530718;
                let p18 = ridge_18_c * 6.28318530718;
                let dune_crest_60 = sin(p60) * dune_env_60;
                let dune_crest_18 = sin(p18) * dune_env_18;
                let dune_slope_60 = (cos(p60) + 0.30 * cos(p60 * 2.0)) * (0.14 * ridge_60_vis * dune_env_60);
                let dune_slope_18 = (cos(p18) + 0.25 * cos(p18 * 2.0)) * (0.11 * ridge_18_vis * dune_env_18);
                let dune_sand = base_color * (1.0
                    + (n_macro_mix.r - 0.5) * 0.12 * broad_vis
                    + (n_mid.g - 0.5) * 0.06 * mid_vis
                    + dune_crest_18 * (0.035 * ridge_18_vis));
                let scrub_zone = smoothstep(
                    0.44,
                    0.76,
                    clamp(
                        0.5 + (n_macro.g - 0.5) * 1.35 + (n_macro_b.r - 0.5) * 1.15 + (n_mid.r - 0.5) * 0.55,
                        0.0,
                        1.0,
                    ),
                );
                let bush_mounds = smoothstep(
                    0.32,
                    0.78,
                    (1.0 - n_mid.a) * 0.52 + (1.0 - n_grain.a) * 0.48 * mid_vis,
                );
                let blowout_streak = smoothstep(
                    0.50,
                    0.82,
                    n_macro.r * 0.50 + n_macro_b.g * 0.35 + (0.5 + 0.5 * dune_crest_60) * 0.15,
                );
                let heath_mask = clamp(
                    scrub_zone * (0.40 + 0.60 * bush_mounds) * (1.0 - blowout_streak * 0.72),
                    0.0,
                    0.58,
                ) * dune_elev_w;
                let heath_olive = vec3<f32>(0.062, 0.088, 0.044);
                let heath_sage = vec3<f32>(0.118, 0.136, 0.078);
                let heath_spinifex = vec3<f32>(0.175, 0.156, 0.086);
                let heath_t = clamp(n_grain.b * 0.55 + n_mid.b * 0.45, 0.0, 1.0);
                let heath_col = mix(
                    mix(heath_olive, heath_sage, heath_t),
                    heath_spinifex,
                    smoothstep(0.55, 0.90, n_mid.r) * 0.42,
                );
                let elev_color = mix(dune_sand, heath_col, heath_mask);
                let elev_ao = clamp(
                    1.0 - heath_mask * (0.30 + 0.12 * (1.0 - n_grain.b)) * mid_vis
                        - (1.0 - n_micro.a) * 0.06 * micro_vis,
                    0.70,
                    1.0,
                );
                let elev_2d = g_giant * (0.14 * broad_vis)
                    + g_broad * (0.16 * macro_vis)
                    + g_mid * (0.18 * mid_vis)
                    + (g_clump * 0.28 + g_hummock * 0.22) * (0.25 + 0.75 * heath_mask) * clump_vis
                    + (g_turf_mound * 0.14 + g_micro * 0.16) * gentle_close
                    + g_pebble * (0.12 * gentle_pebble);
                let elev_grad = east * elev_2d.x + north * elev_2d.y
                    + dune_axis * (dune_slope_60 * 0.55)
                    + dune_axis_b * (dune_slope_18 * 0.60);
                coastal_color = mix(beach_color, elev_color, dune_elev_w);
                coastal_grad = mix(beach_grad, elev_grad, dune_elev_w);
                coastal_ao = mix(beach_ao, elev_ao, dune_elev_w);
                coastal_rough = mix(beach_rough, mix(0.91, 0.95, heath_mask), dune_elev_w);
                coastal_gloss = mix(beach_gloss, mix(0.065, 0.05, heath_mask), dune_elev_w);
                coastal_stand = heath_mask * 0.58;
            }
        }

        // Sub 2: Evaporite Salt Flats & Pink-Lake Salt Crust (SALT=67).
        var salt_color = base_color;
        var salt_grad = vec3<f32>(0.0);
        var salt_ao = 1.0;
        var salt_rough = 0.26;
        var salt_gloss = 0.64;
        if (sub.z > 0.005) {
            let salt_w = w.x * sub.z;
            let poly_mid = smoothstep(0.58, 0.86, n_grain.a * 0.60 + n_mid.a * 0.40) * mid_vis;
            var poly_close = 0.0;
            if (salt_w > 0.01 && micro_vis > 0.02) {
                let n_salt_poly = sample_noise_planar_lod(
                    p_xz / 2.2 + (n_mid.rg - vec2<f32>(0.5)) * 0.12,
                    base_lod_xz,
                    1.137504,
                );
                poly_close = smoothstep(0.60, 0.86, n_salt_poly.a) * micro_vis;
            }
            let salt_ridge = clamp(max(poly_mid * 0.82, poly_close), 0.0, 1.0);
            let ridge_rim = salt_ridge * (1.0 - salt_ridge) * 4.0;

            // Detect pink/amber mineral tint cue from regional vertex color (Hutt Lagoon / Lake Hillier)
            // while keeping pure white salt pans (Uyuni / Bonneville) crisp crystalline alabaster.
            let pink_cue = smoothstep(1.06, 1.30, base_color.r / max(base_color.g, 0.02))
                * smoothstep(0.95, 1.25, base_color.r / max(base_color.b, 0.02));
            let salt_white = vec3<f32>(0.76, 0.77, 0.75);
            let salt_pink = vec3<f32>(0.78, 0.56, 0.58);
            let salt_amber = vec3<f32>(0.72, 0.60, 0.46);
            let plate_base = mix(
                mix(base_color, salt_white, 0.50),
                mix(salt_pink, salt_amber, n_macro_mix.b * 0.45),
                pink_cue * (0.45 + 0.35 * n_macro_mix.g),
            );
            let brine_film = clamp(
                smoothstep(0.30, 0.72, n_macro_mix.r * 0.55 + n_mid.g * 0.45 + climate_env.w * 0.35)
                    * (1.0 - salt_ridge * 0.85),
                0.0,
                1.0,
            );
            salt_color = mix(
                plate_base * mix(1.0, 0.88, brine_film * 0.65),
                vec3<f32>(0.88, 0.89, 0.88),
                salt_ridge * 0.74,
            );
            salt_color = mix(salt_color, salt_color * vec3<f32>(1.04, 0.94, 0.86), ridge_rim * (0.20 + 0.25 * pink_cue));
            salt_ao = clamp(1.0 - salt_ridge * 0.16 * micro_vis - (1.0 - n_grain.a) * 0.08 * mid_vis, 0.78, 1.0);
            let crust_2d = g_mid * (0.18 * mid_vis) + g_clump * (0.24 * clump_vis) + g_pebble * (0.24 * gentle_pebble);
            salt_grad = (east * crust_2d.x + north * crust_2d.y)
                * mix(0.18, 1.0, max(salt_ridge, 1.0 - brine_film * 0.82));
            salt_rough = mix(0.46, mix(0.32, 0.18, brine_film), 1.0 - salt_ridge * 0.75);
            salt_gloss = mix(0.32, mix(0.55, 0.78, brine_film), 1.0 - salt_ridge * 0.70);
        }

        // Sub 3: Red Outback, Monument Valley / Wadi Rum Arid Desert Floor & Badlands Clay (SOIL=66).
        var outback_color = base_color;
        var outback_grad = vec3<f32>(0.0);
        var outback_ao = 1.0;
        var outback_rough = 0.94;
        var outback_stand = 0.0;
        if (sub.w > 0.005) {
            let ob_y = local_p.y + (n_macro_mix.r - 0.5) * 7.5 + (n_mid.r - 0.5) * 1.8;
            let ob45 = terrain_stratum_band(ob_y, 45.0, 0.19);
            let ob14 = terrain_stratum_band(ob_y, 14.0, 0.53);
            let ob4 = terrain_stratum_band(ob_y, 4.5, 0.87);
            let ob_band = ob45.x * (0.46 * broad_vis) + ob14.x * (0.36 * macro_vis) + ob4.x * (0.24 * mid_vis);
            let ob_hill_gate = smoothstep(0.04, 0.18, slope);
            let ob_step = clamp(
                (ob45.y * 0.20 * macro_vis + ob14.y * 0.36 * mid_vis + ob4.y * 0.30 * mid_vis)
                    * (0.10 + 0.90 * ob_hill_gate),
                -0.42,
                0.42,
            );
            let ob_strata_tint = mix(
                vec3<f32>(0.86, 0.74, 0.65),
                vec3<f32>(1.14, 1.03, 0.90),
                clamp(0.5 + ob_band * 1.15, 0.0, 1.0),
            );
            // Smooth sun-baked terracotta variation (avoid ridged .g oil-slick marbling on flat plains).
            let ob_drift = (n_macro_mix.r - 0.5) * 0.14 * broad_vis
                + (n_mid.r - 0.5) * 0.08 * mid_vis
                + (n_grain.b - 0.5) * 0.07 * mid_vis;
            outback_color = base_color * (1.0 + ob_drift) * mix(vec3<f32>(1.0), ob_strata_tint, 0.16 + 0.68 * ob_hill_gate);

            // Subtle arid drainage rills (mostly on sloped skirts), warm sandy washes,
            // light desert gravel bars, and sparse desert scrub flecks.
            let rill_zone = 0.35 + 0.65 * smoothstep(0.32, 0.78, n_macro.r * 0.55 + n_macro_b.r * 0.45);
            let rill_net = clamp(
                (1.0 - abs(n_mid.r * 2.0 - 1.0)) * 0.52 + (1.0 - abs(n_grain.r * 2.0 - 1.0)) * 0.48 * mid_vis,
                0.0,
                1.0,
            );
            let dry_rill = smoothstep(0.76, 0.94, rill_net)
                * rill_zone
                * (0.15 + 0.85 * smoothstep(0.04, 0.22, slope))
                * mix(macro_vis * 0.35, mid_vis, 0.72);
            let dry_wash = smoothstep(0.76, 0.93, 1.0 - abs(n_macro_b.r * 2.0 - 1.0))
                * (1.0 - smoothstep(0.12, 0.28, slope)) * broad_vis;
            let gravel_bar = smoothstep(0.60, 0.88, n_macro.r * 0.52 + n_mid.b * 0.48)
                * (1.0 - ob_hill_gate) * (1.0 - dry_wash) * broad_vis;
            let spinifex_dot = smoothstep(
                0.70,
                0.90,
                (1.0 - n_grain.a) * 0.58 + (1.0 - n_mid.a) * 0.42,
            ) * (1.0 - ob_hill_gate) * (1.0 - dry_wash) * mid_vis;

            outback_color = mix(outback_color, outback_color * vec3<f32>(0.85, 0.78, 0.72), dry_rill * 0.34);
            outback_color = mix(outback_color, outback_color * vec3<f32>(0.90, 0.86, 0.82), gravel_bar * 0.20);
            outback_color = mix(
                outback_color,
                mix(outback_color * vec3<f32>(1.08, 1.04, 0.96), vec3<f32>(0.38, 0.31, 0.23), 0.35),
                dry_wash * 0.36,
            );
            outback_color = mix(outback_color, vec3<f32>(0.135, 0.128, 0.062), spinifex_dot * 0.42);
            outback_ao = clamp(
                1.0 - dry_rill * 0.12 - clamp(-ob_step * 0.38, 0.0, 0.18) - spinifex_dot * 0.12 - (1.0 - n_grain.b) * 0.06 * mid_vis,
                0.74,
                1.0,
            );
            let outback_2d = g_giant * (0.12 * broad_vis)
                + g_broad * (0.14 * macro_vis)
                + g_mid * (0.16 * mid_vis)
                + (g_clump * 0.12 + g_hummock * 0.10) * clump_vis
                + g_micro * (0.18 * gentle_close)
                + g_pebble * (0.22 * gentle_pebble);
            outback_grad = up * ob_step + east * outback_2d.x + north * outback_2d.y;
            outback_rough = mix(0.94, 0.88, dry_wash);
            outback_stand = spinifex_dot * 0.34;
        }

        sand_color = dune_color * sub.x + coastal_color * sub.y + salt_color * sub.z + outback_color * sub.w;
        sand_grad = dune_grad * sub.x + coastal_grad * sub.y + salt_grad * sub.z + outback_grad * sub.w;
        sand_ao = dune_ao * sub.x + coastal_ao * sub.y + salt_ao * sub.z + outback_ao * sub.w;
        sand_rough = dune_rough * sub.x + coastal_rough * sub.y + salt_rough * sub.z + outback_rough * sub.w;
        sand_gloss = dune_gloss * sub.x + coastal_gloss * sub.y + salt_gloss * sub.z + 0.06 * sub.w;
        sand_stand = coastal_stand * sub.y + outback_stand * sub.w;

        final_color += (sand_color - base_color) * sand_w_total;
        final_grad += sand_grad * sand_w_total;
        final_ao += (sand_ao - 1.0) * sand_w_total;
        final_rough += (sand_rough - 0.94) * sand_w_total;
        final_gloss += (sand_gloss - 0.055) * sand_w_total;
        final_stand += sand_stand * sand_w_total * soft_stand_scale;
    }

    // -------------------------------------------------------------------------
    // 4. Sculpted Glacial Snowpack (sub 0), Wind-Carved Sastrugi & Glacier Blue
    //    Ice / Crevasses / Serac Walls / Moraine (sub 1 / ICE=68).
    // -------------------------------------------------------------------------
    if (need_snow) {
        var snow_color = base_color;
        var snow_grad = vec3<f32>(0.0);
        var snow_ao = 1.0;
        var snow_rough = 0.79;
        var snow_gloss = 0.25;
        // Crisp rocky arêtes & wind-scoured crests poke cleanly through snowpack (sub 0)
        // on steep slopes (slope > 0.52); glacier ice (sub 1) NEVER sheds to bare granite
        // on steep calving walls.
        let arete_scour = smoothstep(0.42, 0.56, slope);
        let drifted = up_dot + snow_rock_up_tilt * 0.54
            - (1.0 - snow_rock_ao) * 0.34
            + (n_macro_mix.g - 0.5) * 0.22
            + (n_mid.r - 0.5) * 0.12
            - arete_scour * 0.24;
        let crest_shed = 1.0 - smoothstep(0.54, 0.74, slope)
            * (1.0 - clamp(snow_rock_up_tilt * 1.35, 0.0, 0.65));
        let cling = smoothstep(0.54, 0.74, drifted) * crest_shed;
        let effective_snow = w.w * mix(cling, 1.0, sub.y);

        // Anisotropic wind-sculpted snowdrift & sastrugi normals from `landscape_slope_tex`
        // (elongated along prevailing alpine wind, steeper cross-wind drift crests).
        let wind_e = 0.78;
        let wind_n = 0.62;
        let wind_axis = east * wind_e + north * wind_n;
        let cross_axis = east * (-wind_n) + north * wind_e;
        let p_wind = vec2<f32>(
            p_xz.x * wind_e + p_xz.y * wind_n,
            -p_xz.x * wind_n + p_xz.y * wind_e,
        );

        let drift_warp = (n_macro.rg - vec2<f32>(0.5)) * 0.42 + (n_macro_b.ba - vec2<f32>(0.5)) * 0.34;
        var sastrugi_grad = vec3<f32>(0.0);
        var sastrugi_trough = 0.0;
        if (macro_vis > 0.02) {
            let inv_macro_s = vec2<f32>(1.0 / 79.0, 1.0 / 27.3);
            let s_drift = sample_slope_planar_lod(
                p_wind * inv_macro_s + drift_warp,
                base_lod_xz,
                5.170,
            );
            let d_sw = (s_drift.ba - vec2<f32>(0.5)) * 2.0;
            let d_flute = (s_drift.rg - vec2<f32>(0.5)) * 2.0;
            sastrugi_grad += (wind_axis * (d_sw.x * 0.20) + cross_axis * (d_sw.y * 0.42)) * macro_vis
                + (wind_axis * (d_flute.x * 0.14) + cross_axis * (d_flute.y * 0.32)) * macro_vis;
            sastrugi_trough = clamp(-d_flute.y * 0.55 - d_sw.y * 0.45, 0.0, 1.0) * macro_vis;
        }
        if (mid_vis > 0.02) {
            // Non-orthogonal secondary drift basis (~20° rotated from primary wind) +
            // irrational periods & dual-octave warp break rectangular snow/glacier grids.
            let wind2_e = 0.5230;
            let wind2_n = 0.8523;
            let wind2_axis = east * wind2_e + north * wind2_n;
            let cross2_axis = east * (-wind2_n) + north * wind2_e;
            let p_wind2 = vec2<f32>(
                p_xz.x * wind2_e + p_xz.y * wind2_n,
                -p_xz.x * wind2_n + p_xz.y * wind2_e,
            );
            let inv_mid_s = vec2<f32>(1.0 / 19.3, 1.0 / 6.17);
            let mid_drift_warp = (n_mid.rg - vec2<f32>(0.5)) * 0.38
                + (n_macro_b.rg - vec2<f32>(0.5)) * 0.26;
            let s_ripple = sample_slope_planar_lod(
                p_wind2 * inv_mid_s + vec2<f32>(0.37, 0.19) + mid_drift_warp,
                base_lod_xz,
                3.087,
            );
            let d_rip = (s_ripple.rg - vec2<f32>(0.5)) * 2.0;
            sastrugi_grad += (wind2_axis * (d_rip.x * 0.12) + cross2_axis * (d_rip.y * 0.28)) * mid_vis;
            sastrugi_trough = max(sastrugi_trough, clamp(-d_rip.y * 0.55, 0.0, 1.0) * mid_vis * 0.85);
        }

        let snow_2d = g_giant * (0.24 * broad_vis)
            + g_mid * (0.14 * mid_vis)
            + g_micro * (0.12 * micro_vis);
        snow_grad = east * snow_2d.x + north * snow_2d.y + sastrugi_grad;
        let snow_g_len = length(snow_grad);
        if (snow_g_len > 0.72) {
            snow_grad *= 0.72 / snow_g_len;
        }

        // Cool sapphire/glacial blue depth in wind-scoured ice crevices, sastrugi
        // troughs, and thin snow-to-rock margins — eliminating flat matte white paint.
        let snow_margin = smoothstep(0.02, 0.42, cling) * (1.0 - smoothstep(0.42, 0.88, cling));
        let wind_scour_ice = smoothstep(0.52, 0.82, n_macro_mix.b * 0.62 + n_mid.g * 0.38)
            * smoothstep(0.08, 0.42, slope) * macro_vis;
        let crevice_depth = clamp(
            (1.0 - snow_rock_ao) * 0.72 + sastrugi_trough * 0.46 + snow_margin * 0.55 + wind_scour_ice * 0.58,
            0.0,
            1.0,
        );

        let snow_tone = (n_macro_mix.r - 0.5) * 0.10 * broad_vis
            + (n_mid.g - 0.5) * 0.06 * mid_vis;
        let powder_crest = vec3<f32>(0.90, 0.93, 0.96);
        let cool_drift = vec3<f32>(0.73, 0.82, 0.92);
        let glacial_blue = vec3<f32>(0.36, 0.57, 0.82);

        var snow_albedo = mix(cool_drift, powder_crest, clamp(0.56 + snow_tone * 2.4, 0.0, 1.0));
        snow_albedo = mix(snow_albedo, glacial_blue, clamp(crevice_depth * 0.56, 0.0, 0.62));
        snow_color = mix(base_color * 0.95, snow_albedo, 0.76);

        snow_ao = clamp(
            mix(0.82, 1.0, snow_rock_ao) * (1.0 - sastrugi_trough * 0.10 - snow_margin * 0.08),
            0.74,
            1.0,
        );

        // Wind-glazed ice specular & subtle crystalline micro-sparkle on sunlit snow faces
        // (strictly clamped within roughness [0.70, 0.86] and gloss_scale [0.20, 0.295]).
        let ice_glaze = clamp(wind_scour_ice * 0.72 + snow_margin * 0.45 + sastrugi_trough * 0.25, 0.0, 1.0);
        let micro_sparkle = smoothstep(0.68, 0.92, n_micro.b * 0.65 + n_mid.b * 0.35)
            * (0.35 * mid_vis + 0.65 * micro_vis);
        snow_rough = clamp(0.83 - ice_glaze * 0.10 - micro_sparkle * 0.055, 0.705, 0.86);
        snow_gloss = clamp(0.21 + ice_glaze * 0.055 + micro_sparkle * 0.032, 0.20, 0.295);

        // Sub 1: Glacier Blue Ice, Crevasses, Serac Walls & Moraine (ICE=68).
        if (sub.y > 0.005) {
            let glac = glacier_surface_material(
                base_color, position_m, east, up, north, slope,
                n_macro, n_macro_b, n_macro_mix, n_mid, n_grain, n_micro,
                g_giant, g_broad, g_mid, g_clump, g_micro, g_pebble,
                snow_rock_grad, snow_rock_ao, snow_rock_up_tilt, sastrugi_grad,
                broad_vis, macro_vis, mid_vis, clump_vis, micro_vis, gentle_pebble,
            );
            snow_color = mix(snow_color, glac.color, sub.y);
            snow_grad = mix(snow_grad, glac.grad, sub.y);
            snow_ao = mix(snow_ao, glac.ao, sub.y);
            snow_rough = mix(snow_rough, glac.roughness, sub.y);
            snow_gloss = mix(snow_gloss, glac.gloss_scale, sub.y);
        }

        // Snow & glacier ice ride on top of both soft terrain and rock ledges.
        final_color = mix(final_color, snow_color, effective_snow);
        final_grad = mix(final_grad, snow_grad + snow_rock_grad * (0.14 * (1.0 - sub.y)), effective_snow);
        final_ao = mix(final_ao, snow_ao, effective_snow);
        final_rough = mix(final_rough, snow_rough, effective_snow);
        final_gloss = mix(final_gloss, snow_gloss, effective_snow);
        final_stand *= (1.0 - effective_snow);
    }

    // Mikkelsen tangent-plane surface gradient perturbation.
    let tangent_grad = final_grad - base_normal * dot(base_normal, final_grad);
    let perturbed_normal = normalize(base_normal - tangent_grad);

    let standing_cover = clamp(final_stand, 0.0, 1.0);
    let roughness = mix(final_rough, 0.34, waterfall_mask);
    // Matte natural ground suppresses plastic grazing Fresnel sheen on default sub 0;
    // specialized sub-biomes (salt brine, wetland pools, glacier blue ice, volcanic glass)
    // and foaming cliff waterfalls carry true physical specular optics.
    let gloss_scale = mix(final_gloss, 0.42, waterfall_mask);

    return TerrainSurface(
        final_color,
        perturbed_normal,
        roughness,
        final_ao,
        standing_cover,
        terminator_break,
        gloss_scale,
    );
}

// Dedicated painterly farmland material for material_id 72..=78:
// - Smooth broad tonal drifts (256 m + 443 m + 48 m, +/-16%, zero high-freq speckle)
// - Travelling wind-wave sheen (+/-12% silky anisotropic bands across wheat/hay/pasture)
// - Strictly band-limited drill rows (1.25 m) and sprayer tramlines (18 m)
// - Close-range under-thatch darkening under 3D grass/wheat stalks
// - High standing_cover (0.85) so SunlitGroundModel warms golden fields in low sun.
fn farmland_surface_material(
    base_color: vec3<f32>,
    position_m: vec3<f32>,
    world_pos: vec3<f32>,
    base_normal: vec3<f32>,
    up: vec3<f32>,
    material_id: u32,
    sample_pitch_m: f32,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    wind_phase: vec2<f32>,
) -> TerrainSurface {
    let detail = 1.0 - smoothstep(220.0, 950.0, sample_pitch_m);
    if (detail <= 0.001) {
        return TerrainSurface(base_color, base_normal, 0.94, 1.0, 0.65, 0.0, 0.055);
    }

    let footprint = max(length(world_dx), length(world_dy));
    let fine_pebble_vis = (1.0 - smoothstep(0.03, 0.35, footprint)) * detail;
    let close_vis = (1.0 - smoothstep(0.18, 1.5, footprint)) * detail;
    let mid_vis = (1.0 - smoothstep(1.8, 11.0, footprint)) * detail;
    let macro_vis = (1.0 - smoothstep(16.0, 90.0, footprint)) * detail;
    let broad_vis = (1.0 - smoothstep(64.0, 420.0, footprint)) * detail;

    let pole_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
    let east = normalize(cross(pole_ref, up));
    let north = cross(up, east);

    let local_p = vec3<f32>(dot(position_m, east), dot(position_m, up), dot(position_m, north));
    let local_dx = vec3<f32>(dot(world_dx, east), dot(world_dx, up), dot(world_dx, north));
    let local_dy = vec3<f32>(dot(world_dy, east), dot(world_dy, up), dot(world_dy, north));

    let p_xz = vec2<f32>(local_p.x, local_p.z);
    let rot_p = vec2<f32>(p_xz.x * 0.8 + p_xz.y * 0.6, -p_xz.x * 0.6 + p_xz.y * 0.8);
    let base_lod_xz = base_lod_1024(
        vec2<f32>(local_dx.x, local_dx.z),
        vec2<f32>(local_dy.x, local_dy.z),
    );

    // Smooth multi-scale tonal drift (256 m + 443 m + 48 m, zero fine static),
    // gated by visibility so distant/orbital parcels skip sub-pixel taps.
    var n256 = vec4<f32>(0.5);
    var n443 = vec4<f32>(0.5);
    if (broad_vis > 0.02) {
        n256 = sample_noise_planar_lod(p_xz / 256.0, base_lod_xz, 8.0);
        n443 = sample_noise_planar_lod(
            rot_p / 443.0 + (n256.rg - vec2<f32>(0.5)) * 0.10,
            base_lod_xz,
            8.791163,
        );
    }
    var n48 = vec4<f32>(0.5);
    if (macro_vis > 0.02) {
        n48 = sample_noise_planar_lod(
            rot_p / 48.0 + (n256.ba - vec2<f32>(0.5)) * 0.12,
            base_lod_xz,
            5.584963,
        );
    }
    let n_broad = mix(n256, n443, 0.45);

    // Classify parcel surface character smoothly from material_id & linear albedo.
    let luma = dot(base_color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let warm_brown = smoothstep(1.08, 1.32, base_color.r / max(base_color.g, 0.005))
        * (1.0 - smoothstep(0.11, 0.22, luma));
    let is_plough = select(warm_brown, 1.0, material_id == 77u);
    let is_stubble = select(0.0, 1.0, material_id == 78u);
    let green_ratio = base_color.g / max(base_color.r, 0.005);
    let is_pasture = select(
        smoothstep(0.98, 1.18, green_ratio) * (1.0 - is_plough),
        1.0,
        material_id == 76u,
    );
    let is_flower = select(0.0, 1.0, material_id == 73u);
    let is_wheat = clamp((1.0 - is_plough) * (1.0 - is_pasture) * (1.0 - is_flower), 0.0, 1.0);
    let is_standing = clamp((1.0 - is_plough) * (1.0 - is_stubble * 0.65), 0.0, 1.0);
    let up_dot = clamp(dot(base_normal, up), 0.0, 1.0);
    let slope = 1.0 - up_dot;
    // Lush evergreen tropical tea-plantation hillsides (Nuwara Eliya, Darjeeling,
    // Shizuoka): require saturated emerald tea green (`g/r > 1.55`) and non-pasture
    // material_id so temperate/alpine pastures never sprout synthetic contour rings.
    let is_tea = smoothstep(1.55, 1.95, base_color.g / max(base_color.r, 0.01))
        * smoothstep(1.35, 1.75, base_color.g / max(base_color.b, 0.01))
        * smoothstep(0.05, 0.25, slope)
        * select(1.0, 0.0, material_id == 76u)
        * (1.0 - is_plough)
        * (1.0 - is_stubble);

    // Smooth +/-16% broad tonal drift across parcels, plus richer living turf
    // & wild meadow texture on natural pastures (`material_id == 76u`).
    let drift = ((n_broad.r - 0.5) * 0.22 * broad_vis)
        + ((n48.r - 0.5) * 0.14 * macro_vis);
    var color = base_color * (1.0 + drift);
    // Warm golden sun-ripened pocket vs lush emerald-olive hollow.
    let warm_pocket = smoothstep(0.40, 0.78, n_broad.g) * broad_vis;
    color = mix(color, color * vec3<f32>(1.12, 1.06, 0.82), warm_pocket * 0.34 * is_standing * (1.0 - is_tea * 0.65));
    if (material_id == 76u) {
        let lush_f = clamp(0.5 + (0.5 - n_broad.r) * 2.2 + (n48.g - 0.5) * 1.1, 0.0, 1.0);
        let lush_turf = smoothstep(0.42, 0.78, lush_f) * broad_vis;
        let bush_f = clamp(0.5 + (n_broad.g - 0.5) * 2.0 + (0.52 - n_broad.a) * 0.9, 0.0, 1.0);
        let alpine_scrub = smoothstep(0.52, 0.78, bush_f)
            * smoothstep(0.32, 0.76, 1.0 - n48.a)
            * smoothstep(0.05, 0.22, slope)
            * macro_vis;
        let rock_bench = smoothstep(0.62, 0.86, clamp(0.5 + (n_broad.r - 0.5) * 2.0 + (n48.r - 0.5) * 1.1, 0.0, 1.0))
            * smoothstep(0.08, 0.28, slope)
            * macro_vis;
        color = mix(color, color * vec3<f32>(0.68, 1.24, 0.54), lush_turf * 0.52);
        color = mix(color, vec3<f32>(0.028, 0.052, 0.022), alpine_scrub * 0.72);
        color = mix(color, vec3<f32>(0.17, 0.165, 0.152) * (0.82 + 0.36 * n48.b), rock_bench * 0.65);
        if (close_vis > 0.02) {
            let n_meadow_micro = sample_noise_planar_lod(p_xz / 5.5, base_lod_xz, 2.459432);
            let meadow_grain = 1.0
                + (n_meadow_micro.b - 0.5) * (0.24 * close_vis)
                + (n_meadow_micro.a - 0.5) * (0.14 * close_vis);
            color *= meadow_grain;
            let gentle_m = (1.0 - smoothstep(0.16, 0.38, slope)) * close_vis * (1.0 - rock_bench * 0.85);
            let m_luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
            let m_rich = mix(vec3<f32>(m_luma), color, 1.24) * vec3<f32>(0.94, 1.07, 0.88);
            color = mix(color, max(m_rich, vec3<f32>(0.0)), gentle_m * 0.62);
        }
    }

    // Subtle travelling wind-wave sheen across wheat/hay/pasture (+/-12% silky bands).
    let wind_len = length(wind_phase);
    let wind_dir = select(vec2<f32>(0.8, 0.6), wind_phase / wind_len, wind_len > 1e-4);
    let wave_coord = dot(p_xz, wind_dir) * 0.11
        + dot(p_xz, vec2<f32>(-wind_dir.y, wind_dir.x)) * 0.025
        - wind_len * 0.85
        + (n48.g - 0.5) * 2.2;
    let wave_band = sin(wave_coord) * 0.65 + sin(wave_coord * 1.73 + 1.4) * 0.35;
    let wind_sheen = wave_band * (0.12 * is_standing * (1.0 - is_tea * 0.70) * (1.0 - is_flower * 0.85) * macro_vis);
    color *= (1.0 + wind_sheen);

    // Strictly band-limited fine drill rows (0.65 m) and sprayer tramlines (18 m),
    // softened on steeper hillsides so sloped fields stay smoothly sculpted.
    let row_axis = normalize(east * 0.8 + north * 0.6);
    let across_m = dot(position_m, row_axis);
    let slope_row_fade = 1.0 - smoothstep(0.16, 0.38, slope) * 0.55;
    let drill_vis = (1.0 - smoothstep(0.10, 0.34, footprint)) * detail * (1.0 - is_tea) * (1.0 - is_flower) * slope_row_fade;
    let drill_wave = sin(across_m * (6.28318530718 / 0.65));
    let drill_amp = is_plough * 0.038 + is_wheat * 0.022;
    color *= (1.0 + drill_wave * drill_amp * drill_vis);

    let tram_vis = (1.0 - smoothstep(2.4, 9.5, footprint)) * detail * (1.0 - is_tea) * (1.0 - is_flower) * slope_row_fade;
    let tram_u = abs(fract(across_m / 18.0 + 0.5) - 0.5) * 18.0;
    // Twin wheel tracks ~1.8 m apart every 18 m, suppressed on pasture & terraced hillsides.
    let wheel_a = 1.0 - smoothstep(0.18, 0.52, abs(tram_u - 0.90));
    let tram_mask = wheel_a * tram_vis * (1.0 - is_pasture * 0.85);
    color *= (1.0 - tram_mask * 0.12);

    // Under-thatch ground darkening in close 3D blade range (`footprint < 0.20`) so
    // foreground 3D grass/wheat stalks sit in grounded depth while mid/far terrain
    // retains the exact sunlit canopy average.
    let close_thatch = (1.0 - smoothstep(0.10, 0.24, footprint)) * is_standing * (1.0 - is_tea * 0.5) * detail;
    var ao = mix(1.0, 0.78, close_thatch);

    // Smooth hummock normals from `landscape_slope_tex.ba` + pasture turf relief
    // + gentle plough furrow slope.
    var farm_grad = vec3<f32>(0.0);
    if (macro_vis > 0.02) {
        let s_broad = sample_slope_planar_lod(p_xz / 110.0, base_lod_xz, 6.781360);
        let gb = (s_broad.ba - vec2<f32>(0.5)) * 2.0;
        farm_grad = (east * gb.x + north * gb.y) * (select(0.12, 0.34, material_id == 76u) * macro_vis);
    }
    if (material_id == 76u && mid_vis > 0.02) {
        let s_pasture = sample_slope_planar_lod(rot_p / 28.0, base_lod_xz, 4.807355);
        farm_grad += unrotate_grad_2d((s_pasture.rg - vec2<f32>(0.5)) * 2.0, east, north) * (0.32 * mid_vis);
        if (close_vis > 0.02) {
            let gentle_p = (1.0 - smoothstep(0.22, 0.48, slope)) * close_vis;
            let s_p_clump = sample_slope_planar_lod(
                rot_p / 14.0 + vec2<f32>(0.41, 0.13),
                base_lod_xz,
                3.807355,
            );
            let s_p_micro = sample_slope_planar_lod(
                p_xz / 5.8 + (n48.rg - vec2<f32>(0.5)) * 0.16,
                base_lod_xz,
                2.536053,
            );
            let gp_clump = unrotate_grad_2d((s_p_clump.rg - vec2<f32>(0.5)) * 2.0, east, north);
            let gp_hummock = unrotate_grad_2d((s_p_clump.ba - vec2<f32>(0.5)) * 2.0, east, north);
            let gp_m = (s_p_micro.rg - vec2<f32>(0.5)) * 2.0;
            let gp_b = (s_p_micro.ba - vec2<f32>(0.5)) * 2.0;
            farm_grad += (gp_hummock * 0.22 + gp_clump * 0.28
                + (east * gp_b.x + north * gp_b.y) * 0.24
                + (east * gp_m.x + north * gp_m.y) * 0.34) * gentle_p;
            if (fine_pebble_vis > 0.02) {
                let s_p_peb = sample_slope_planar_lod(
                    p_xz / 1.8 + vec2<f32>(0.63, 0.29),
                    base_lod_xz,
                    0.847997,
                );
                let gp_peb = (s_p_peb.rg - vec2<f32>(0.5)) * 2.0;
                farm_grad += (east * gp_peb.x + north * gp_peb.y)
                    * (0.28 * (1.0 - smoothstep(0.22, 0.48, slope)) * fine_pebble_vis);
            }
        }
    }
    if (drill_vis > 0.005) {
        let furrow_slope = cos(across_m * (6.28318530718 / 0.65))
            * (0.08 * is_plough + 0.035 * is_wheat) * drill_vis;
        farm_grad += row_axis * furrow_slope;
    }

    // Sculpted contoured emerald tea-bush hedge ribbons following terrain elevation contours,
    // strictly band-limited from analytic derivatives (compute-shader safe).
    if (is_tea > 0.005) {
        let contour = local_p.y * 0.72 + (n256.r - 0.5) * 3.5 + (n48.g - 0.5) * 0.65;
        let contour_fw = max((abs(local_dx.y) + abs(local_dy.y)) * 0.72, footprint * 0.14);
        let tea_band_vis = (1.0 - smoothstep(0.16, 0.55, contour_fw)) * detail;
        let c_frac = fract(contour);
        let lane_dist = min(c_frac, 1.0 - c_frac);
        let lane_aa = max(0.06, contour_fw * 0.42);
        // Manicured rounded emerald-lime hedge table separated by deep shaded picking lanes.
        let hedge_mask = smoothstep(0.10, 0.10 + lane_aa + 0.10, lane_dist);
        let crown_dome = sin(clamp((c_frac - 0.10) / 0.80, 0.0, 1.0) * 3.14159265);
        let bush_mottle = 0.92 + 0.16 * n48.r;
        let hedge_top = color * vec3<f32>(1.14, 1.18, 0.92) * mix(0.92, 1.08, crown_dome) * bush_mottle;
        let picking_lane = color * vec3<f32>(0.48, 0.56, 0.44);
        let tea_terrace = mix(picking_lane, hedge_top, hedge_mask);
        let tea_far = color * vec3<f32>(0.96, 1.06, 0.88);
        color = mix(color, mix(tea_far, tea_terrace, tea_band_vis), is_tea);
        ao *= mix(1.0, mix(0.68, 1.0, hedge_mask), is_tea * tea_band_vis);

        let horiz_n = base_normal - up * dot(base_normal, up);
        let horiz_len = length(horiz_n);
        let downhill = select(east, horiz_n / horiz_len, horiz_len > 0.01);
        let tea_step_slope = (cos(c_frac * 6.28318530718) * 0.44 + (1.0 - hedge_mask) * 0.24)
            * is_tea * tea_band_vis;
        farm_grad += downhill * tea_step_slope;
    }

    // Dedicated Flower-Bed Furrows & Terraces (material_id == 73u):
    // replaces generic wheat sheen with crisp dark-loam bulb-bed alleys,
    // dusty limestone lavender alleys, and contour-following golden terraces.
    var flower_stand_mod = 1.0;
    if (material_id == 73u) {
        let is_lavender = smoothstep(0.95, 1.25, base_color.b / max(base_color.g, 0.01))
            * (1.0 - smoothstep(0.18, 0.36, slope));
        let is_golden_terrace = smoothstep(0.05, 0.22, slope)
            * smoothstep(1.08, 1.42, base_color.r / max(base_color.b, 0.01))
            * smoothstep(1.02, 1.32, base_color.g / max(base_color.b, 0.01));

        // 1. Flat/gentle flower rows: dark-loam bulb-bed alleys (1.80 m) OR dusty limestone lavender alleys (1.40 m).
        let row_pitch = mix(1.80, 1.40, is_lavender);
        let row_fw = max((abs(dot(world_dx, row_axis)) + abs(dot(world_dy, row_axis))) / row_pitch, footprint / (row_pitch * 2.0));
        let row_vis = (1.0 - smoothstep(0.14, 0.48, row_fw)) * detail * (1.0 - is_golden_terrace);
        if (row_vis > 0.005) {
            let r_f = fract(across_m / row_pitch + (n256.g - 0.5) * 0.35);
            let alley_half = mix(0.14, 0.19, is_lavender);
            let edge_d = min(r_f, 1.0 - r_f);
            let row_aa = max(0.035, row_fw * 0.40);
            let bed_mask = smoothstep(alley_half, alley_half + row_aa + 0.05, edge_d);
            let bed_t = clamp((r_f - alley_half) / max(1.0 - 2.0 * alley_half, 0.1), 0.0, 1.0);
            let bed_crown = sin(bed_t * 3.14159265);
            let dark_loam_alley = vec3<f32>(0.052, 0.039, 0.026) * (0.84 + 0.32 * n48.r);
            let limestone_alley = vec3<f32>(0.36, 0.33, 0.27) * (0.86 + 0.28 * n48.b);
            let alley_col = mix(dark_loam_alley, limestone_alley, is_lavender);
            let bed_col = color * mix(0.92, 1.12, bed_crown) * (0.92 + 0.16 * n48.g);
            color = mix(color, mix(alley_col, bed_col, bed_mask), row_vis);
            ao *= mix(1.0, mix(mix(0.68, 0.80, is_lavender), 1.0, bed_mask), row_vis);
            let bed_slope = cos(bed_t * 3.14159265) * mix(0.32, 0.44, is_lavender) * bed_mask * row_vis;
            farm_grad += row_axis * bed_slope;
            flower_stand_mod = mix(flower_stand_mod, mix(0.16, 1.0, bed_mask), row_vis);
        }

        // 2. Contour-following golden terraces on sloped flower hills (canola / rapeseed / marigold).
        if (is_golden_terrace > 0.005) {
            let f_contour = local_p.y * 0.58 + (n256.r - 0.5) * 3.2 + (n48.g - 0.5) * 0.55;
            let f_fw = max((abs(local_dx.y) + abs(local_dy.y)) * 0.58, footprint * 0.12);
            let f_band_vis = (1.0 - smoothstep(0.16, 0.54, f_fw)) * detail;
            let fc = fract(f_contour);
            let f_dist = min(fc, 1.0 - fc);
            let f_aa = max(0.05, f_fw * 0.40);
            let terrace_top = smoothstep(0.12, 0.12 + f_aa + 0.08, f_dist);
            let riser_col = vec3<f32>(0.095, 0.074, 0.044) * (0.85 + 0.30 * n48.r);
            let gold_crown = color * vec3<f32>(1.14, 1.08, 0.82) * (0.92 + 0.16 * sin(fc * 3.14159265));
            let terraced = mix(riser_col, gold_crown, terrace_top);
            color = mix(color, terraced, is_golden_terrace * f_band_vis);
            ao *= mix(1.0, mix(0.70, 1.0, terrace_top), is_golden_terrace * f_band_vis);
            let horiz_n = base_normal - up * dot(base_normal, up);
            let horiz_len = length(horiz_n);
            let downhill = select(east, horiz_n / horiz_len, horiz_len > 0.01);
            farm_grad += downhill * ((cos(fc * 6.28318530718) * 0.36 + (1.0 - terrace_top) * 0.28) * is_golden_terrace * f_band_vis);
            flower_stand_mod = mix(flower_stand_mod, mix(0.20, 1.0, terrace_top), is_golden_terrace * f_band_vis);
        }
    }

    let tangent_grad = farm_grad - base_normal * dot(base_normal, farm_grad);
    let perturbed_normal = normalize(base_normal - tangent_grad);

    // High standing_cover (0.85) on wheat/pasture/hay lets SunlitGroundModel warm
    // golden fields in low sun; turned plough stays matte bare earth (0.08).
    let standing_cover = mix(0.08, 0.85, is_standing) * flower_stand_mod;
    let roughness = mix(0.96, 0.92, is_standing);
    let gloss_scale = mix(0.05, 0.065, is_standing);

    return TerrainSurface(
        color,
        perturbed_normal,
        roughness,
        ao,
        standing_cover,
        0.0,
        gloss_scale,
    );
}

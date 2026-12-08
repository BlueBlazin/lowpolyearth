// Zero-CPU-per-frame GPU-instanced ambient micro-life:
// 1. 256 procedural ambient motes (golden dusk fireflies & sunlit daylight pollen)
//    in a world-fixed ECEF toroidal 64 m x 22 m x 64 m cell around the camera.
// 2. 32 procedural soaring fjord / coastal birds (4 triangles per bird, 2 articulated
//    wings) gliding in slow circular thermal arcs 180..420 m away and 35..140 m above
//    local ground/water during daylight.
//
// Invariants:
// - Drawn into HDR color right before Bloom & Tonemap with premultiplied alpha
//   (`src = One`, `dst = OneMinusSrcAlpha`), depth-tested (reversed-Z `Greater`),
//   `depth_write_enabled = false`, gated on CPU to `camera_altitude_m < 1800 m`.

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

struct AmbientLifeUniform {
    /// xyz = local East unit vector in ECEF, w = solar_alt_rad
    east_solar: vec4<f32>,
    /// xyz = local North unit vector in ECEF, w = local_agl_m
    north_agl: vec4<f32>,
    /// xyz = local Up unit vector in ECEF, w = mote_land_density [0..1]
    up_mote_density: vec4<f32>,
    /// xyz = camera ECEF modulo 4096 m, w = cam_alt_m modulo 22 m
    cam_mod_alt: vec4<f32>,
    /// x = camera_altitude_m - local_surface_alt_m (for bird band placement),
    /// y = time_s (smooth simulation clock), z = fog/haze color hint, w = unused
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<uniform> life: AmbientLifeUniform;

const TAU: f32 = 6.28318530718;

fn hash_u32(v: u32) -> u32 {
    var x = v * 747796405u + 2891336453u;
    let word = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn hash3(seed: u32) -> vec3<f32> {
    return vec3<f32>(
        hash01(seed * 3u + 11u),
        hash01(seed * 3u + 17u),
        hash01(seed * 3u + 29u),
    );
}

// ---------------------------------------------------------------------------
// 1. 256 Procedural Ambient Motes (Golden Dusk Fireflies & Sunlit Pollen)
// ---------------------------------------------------------------------------

struct MoteVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) alpha: f32,
    @location(3) additive_mix: f32,
};

@vertex
fn vs_mote(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> MoteVsOut {
    var out: MoteVsOut;
    out.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    out.additive_mix = 0.0;

    let land_density = life.up_mote_density.w;
    let agl = life.north_agl.w;
    let agl_fade = 1.0 - smoothstep(65.0, 120.0, agl);
    let global_gate = land_density * agl_fade;
    if (global_gate <= 0.002) {
        return out;
    }

    let solar_alt = life.east_solar.w;
    // Deep night below -0.30 rad gently quiets fireflies; golden hour / dusk / blue hour
    // (< 0.18 rad) glows warmly; bright daylight (>= 0.18 rad) shows subtle sunlit pollen.
    let night_keep = smoothstep(-0.32, -0.14, solar_alt);
    let firefly_mix = (1.0 - smoothstep(0.08, 0.18, solar_alt)) * night_keep;
    let pollen_mix = smoothstep(0.14, 0.24, solar_alt);
    if (firefly_mix + pollen_mix <= 0.002) {
        return out;
    }

    let east = life.east_solar.xyz;
    let north = life.north_agl.xyz;
    let up = life.up_mote_density.xyz;
    let t = life.params.y;

    // World-fixed ECEF 64 m x 22 m x 64 m toroidal cell (zero camera swimming).
    let base_phase = hash3(ii + 101u) * 64.0;
    let rel_ecef = fract((base_phase - life.cam_mod_alt.xyz) / 64.0 + 0.5) * 64.0 - 32.0;
    let rel_horiz = rel_ecef - up * dot(rel_ecef, up);
    let h_phase = hash01(ii * 7u + 911u) * 22.0;
    let rel_up = fract((h_phase - life.cam_mod_alt.w) / 22.0 + 0.5) * 22.0 - 11.0;

    // World-cell hash keeps per-mote drift frequencies stable as cells wrap.
    let world_cell = vec3<i32>(floor((life.cam_mod_alt.xyz + rel_ecef) / 64.0 + 0.5));
    let cell_hash = u32(world_cell.x * 73856093 ^ world_cell.y * 19349663 ^ world_cell.z * 83492791);
    let r1 = hash01(ii ^ cell_hash ^ 0x1357u);
    let r2 = hash01(ii ^ cell_hash ^ 0x2468u);
    let r3 = hash01(ii ^ cell_hash ^ 0x9abcu);
    let r4 = hash01(ii ^ cell_hash ^ 0xdef0u);

    // Gentle Lissajous drift.
    let drift = east * (sin(t * (0.42 + r1 * 0.36) + r2 * TAU) * 1.15)
        + north * (cos(t * (0.37 + r2 * 0.30) + r3 * TAU) * 1.15)
        + up * (sin(t * (0.58 + r3 * 0.42) + r4 * TAU) * 0.52);

    var center_rel = rel_horiz + up * rel_up + drift;
    // Keep motes slightly above ground level so they float over grass/meadows rather than underground.
    let min_rel_up = -agl + 0.45;
    if (center_rel.y == center_rel.y && dot(center_rel, up) < min_rel_up) {
        center_rel += up * (min_rel_up - dot(center_rel, up));
    }

    let horiz_dist = length(rel_horiz);
    let edge_fade = (1.0 - smoothstep(23.0, 31.0, horiz_dist))
        * (1.0 - smoothstep(7.5, 10.8, abs(rel_up)))
        * smoothstep(1.8, 5.0, length(center_rel));
    if (edge_fade <= 0.002) {
        return out;
    }

    // Soft pulsing glow for fireflies; gentle glint for sunlit pollen.
    let pulse_sin = 0.5 + 0.5 * sin(t * (1.35 + r4 * 1.65) + r1 * TAU);
    let firefly_pulse = pulse_sin * pulse_sin * (0.28 + 0.72 * pulse_sin);
    let pollen_glint = 0.60 + 0.40 * sin(t * (0.75 + r3 * 0.60) + r2 * TAU);

    let clip_center = g.view_proj * vec4<f32>(center_rel, 1.0);
    if (clip_center.w <= 0.1 || clip_center.z <= 0.0) {
        return out;
    }

    // Quad corners (2 triangles = 6 vertices).
    var corner = vec2<f32>(0.0);
    switch (vi) {
        case 0u: { corner = vec2<f32>(-1.0, -1.0); }
        case 1u: { corner = vec2<f32>(1.0, -1.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(-1.0, -1.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(-1.0, 1.0); }
    }

    // Screen-space billboard sizing: crisp 2.2..4.2 px for fireflies, 1.4..2.4 px for pollen.
    let dist = max(length(center_rel), 1.0);
    let world_radius_px = mix(1.8 + r2 * 0.8, 2.8 + r1 * 1.5, firefly_mix)
        * clamp(14.0 / (dist + 6.0), 0.55, 1.35);
    let ndc_offset = corner * (world_radius_px * 2.0 / max(g.viewport.xy, vec2<f32>(1.0)));

    out.clip = vec4<f32>(
        clip_center.xy + ndc_offset * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    out.local_uv = corner;

    // Warm golden-amber fireflies (feeds Bloom gently) vs ultra-subtle sunlit pollen specks.
    let hue_shift = (r3 - 0.5) * 0.25;
    let firefly_col = vec3<f32>(3.2 + hue_shift, 1.9 - hue_shift * 0.4, 0.45) * firefly_pulse;
    let pollen_col = vec3<f32>(1.25, 1.12, 0.86) * pollen_glint;

    let firefly_w = firefly_mix * global_gate * edge_fade;
    let pollen_w = pollen_mix * global_gate * edge_fade * 0.18;

    out.color = firefly_col * firefly_w + pollen_col * pollen_w;
    out.alpha = pollen_w;
    out.additive_mix = clamp(firefly_mix, 0.0, 1.0);
    return out;
}

@fragment
fn fs_mote(in: MoteVsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) {
        discard;
    }
    let core = exp(-r2 * 4.8);
    let halo = exp(-r2 * 1.9) * 0.28 * in.additive_mix;
    let shape = core + halo;
    // Premultiplied alpha: fireflies have alpha ~ 0 (pure additive HDR glow),
    // while daylight pollen blends subtly with alpha ~ 0.18 * core.
    let out_rgb = in.color * shape;
    let out_a = clamp(in.alpha * core, 0.0, 0.45);
    return vec4<f32>(out_rgb, out_a);
}

// ---------------------------------------------------------------------------
// 2. 32 Procedural Soaring Fjord / Coastal Birds (4 triangles = 12 vertices)
// ---------------------------------------------------------------------------

struct BirdVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) alpha: f32,
};

@vertex
fn vs_bird(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BirdVsOut {
    var out: BirdVsOut;
    out.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;

    let solar_alt = life.east_solar.w;
    let daylight_fade = smoothstep(0.02, 0.09, solar_alt);
    if (daylight_fade <= 0.002) {
        return out;
    }

    let east = life.east_solar.xyz;
    let north = life.north_agl.xyz;
    let up = life.up_mote_density.xyz;
    let t = life.params.y;
    let local_agl = life.params.x;

    // World-fixed toroidal 840 m x 840 m horizontal grid -> high ring 180..420 m.
    let b_phase = hash3(ii + 701u) * 840.0;
    let rel_ecef = fract((b_phase - life.cam_mod_alt.xyz) / 840.0 + 0.5) * 840.0 - 420.0;
    let thermal_center_h = rel_ecef - up * dot(rel_ecef, up);

    let r1 = hash01(ii * 13u + 31u);
    let r2 = hash01(ii * 17u + 53u);
    let r3 = hash01(ii * 19u + 79u);
    let r4 = hash01(ii * 23u + 97u);

    // Circular thermal soaring arc.
    let orbit_r = 28.0 + r1 * 38.0;
    let dir_sign = select(-1.0, 1.0, (ii & 1u) == 0u);
    let omega = (0.11 + r2 * 0.11) * dir_sign;
    let angle = t * omega + r3 * TAU;
    let ca = cos(angle);
    let sa = sin(angle);

    let orbit_offset = (east * ca + north * sa) * orbit_r;
    let horiz_pos = thermal_center_h + orbit_offset;
    let horiz_dist = length(horiz_pos);

    // Smooth toroidal ring gate: 180..420 m range around camera.
    let ring_fade = smoothstep(155.0, 195.0, horiz_dist)
        * (1.0 - smoothstep(390.0, 445.0, horiz_dist));
    if (ring_fade <= 0.002) {
        return out;
    }

    // 35..140 m above local ground / water surface, with slow thermal climb bobbing.
    let target_agl = 35.0 + r4 * 105.0 + sin(t * 0.28 + r1 * TAU) * 5.0;
    let rel_up = target_agl - local_agl;
    let bird_pos = horiz_pos + up * rel_up;

    // Flight tangent basis with gentle inward bank into the thermal turn.
    let fwd = normalize((-east * sa + north * ca) * dir_sign);
    let flat_right = normalize(cross(fwd, up));
    let bank_angle = 0.24 * dir_sign;
    let right = normalize(flat_right * cos(bank_angle) + up * sin(bank_angle));
    let bird_up = normalize(cross(right, fwd));

    // Wingspan ~0.95..1.55 m with subtle animated V-wing soaring & periodic gentle flap.
    let span = 0.95 + r2 * 0.60;
    let id_f = f32(ii);
    let flap_gate = 0.30 + 0.70 * smoothstep(-0.15, 0.75, sin(t * 0.42 + id_f * 2.13));
    let inner_lift = (0.15 + 0.22 * sin(t * 5.0 + id_f * 1.73) * flap_gate) * span;
    let tip_lift = (0.08 + 0.40 * sin(t * 5.0 + id_f * 1.73 - 0.55) * flap_gate) * span;

    let nose = vec3<f32>(0.0, 0.0, 0.42 * span);
    let tail = vec3<f32>(0.0, -0.02 * span, -0.46 * span);
    let l_elbow = vec3<f32>(-0.52 * span, inner_lift, 0.08 * span);
    let l_trail = vec3<f32>(-0.44 * span, inner_lift * 0.68, -0.18 * span);
    let l_tip = vec3<f32>(-1.00 * span, tip_lift, -0.15 * span);
    let r_elbow = vec3<f32>(0.52 * span, inner_lift, 0.08 * span);
    let r_trail = vec3<f32>(0.44 * span, inner_lift * 0.68, -0.18 * span);
    let r_tip = vec3<f32>(1.00 * span, tip_lift, -0.15 * span);

    // 4 triangles (12 vertices): 2 inner wings + 2 swept outer wingtips.
    var local_p = vec3<f32>(0.0);
    switch (vi) {
        case 0u: { local_p = nose; }
        case 1u: { local_p = tail; }
        case 2u: { local_p = l_elbow; }
        case 3u: { local_p = l_elbow; }
        case 4u: { local_p = l_trail; }
        case 5u: { local_p = l_tip; }
        case 6u: { local_p = nose; }
        case 7u: { local_p = r_elbow; }
        case 8u: { local_p = tail; }
        case 9u: { local_p = r_elbow; }
        case 10u: { local_p = r_tip; }
        default: { local_p = r_trail; }
    }

    let world_rel = bird_pos + right * local_p.x + bird_up * local_p.y + fwd * local_p.z;
    let clip = g.view_proj * vec4<f32>(world_rel, 1.0);
    if (clip.w <= 0.1 || clip.z <= 0.0) {
        return out;
    }

    // Crisp dark avian silhouette gently softened by distance aerial haze.
    let haze_t = clamp((horiz_dist - 180.0) / 700.0, 0.0, 0.35);
    let base_silhouette = vec3<f32>(0.018, 0.022, 0.028);
    let haze_col = max(g.aerial_side.rgb, vec3<f32>(0.12, 0.16, 0.22));
    let shaded = mix(base_silhouette, haze_col, haze_t);

    let alpha = ring_fade * daylight_fade;
    out.clip = clip;
    out.color = shaded * alpha;
    out.alpha = alpha;
    return out;
}

@fragment
fn fs_bird(in: BirdVsOut) -> @location(0) vec4<f32> {
    if (in.alpha <= 0.002) {
        discard;
    }
    return vec4<f32>(in.color, in.alpha);
}

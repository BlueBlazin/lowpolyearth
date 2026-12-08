// Procedural volumetric auroral draperies (Aurora Borealis & Aurora Australis).
// Four sweeping geomagnetic arcs built from nested core + halo shells produce
// soft 3D volumetric thickness, luminous emerald-aqua curtains, wispy vertical
// field-aligned rays, and localized substorm violet/crimson streamers with zero
// textures, buffers, seams, or sharp ribbon silhouettes.

struct Globals {
    view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,
    moon_dir: vec4<f32>,
    ambient: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    planet_center: vec4<f32>,
    viewport: vec4<f32>,
    sky: vec4<f32>, // z = UTC modulo 4096 s
    horizon_glow_0: vec4<f32>,
    horizon_glow_1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) up_ecef: vec3<f32>,
    @location(2) sheet_normal: vec3<f32>,
    @location(3) magnetic_angle: f32,
    @location(4) altitude_m: f32,
    // x = arc_id (0..3), y = shell_core (1 = inner core, 0 = outer halo),
    // z = hemi_offset, w = fold_energy
    @location(5) arc_meta: vec4<f32>,
    // x = lower_boundary_m, y = upper_boundary_m, z = shell_weight, w = arc_strength
    @location(6) bounds_weight: vec4<f32>,
};

const TAU: f32 = 6.283185307179586;
const SEGMENTS: u32 = 2048u;
const CURTAINS_PER_HEMISPHERE: u32 = 10u;
const WGS84_A: f32 = 6378137.0;
const WGS84_B: f32 = 6356752.314245;

// Fixed tilted geomagnetic dipole (~11 degrees from geographic pole).
const MAGNETIC_AXIS: vec3<f32> = vec3<f32>(0.0480, -0.1545, 0.9868);

fn ellipsoid_radius(direction: vec3<f32>) -> f32 {
    let equatorial = direction.x * direction.x + direction.y * direction.y;
    let inverse_radius_sq = equatorial / (WGS84_A * WGS84_A)
        + direction.z * direction.z / (WGS84_B * WGS84_B);
    return inverseSqrt(max(inverse_radius_sq, 1e-20));
}

fn hash_u32(n: u32) -> f32 {
    var x = n * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Smooth cubic-interpolated 1D periodic value noise wrapping cleanly over
// `period` integer cells around the geomagnetic oval.
fn periodic_noise_1d(angle: f32, period: u32, offset: f32, seed: u32) -> f32 {
    let p_f = f32(period);
    let u = (angle / TAU) * p_f + offset;
    let cell = floor(u);
    let f = u - cell;
    let w = f * f * (3.0 - 2.0 * f);
    let i0 = u32(((i32(cell) % i32(period)) + i32(period)) % i32(period));
    let i1 = (i0 + 1u) % period;
    let v0 = hash_u32(i0 * 1597334677u ^ seed);
    let v1 = hash_u32(i1 * 1597334677u ^ seed);
    return mix(v0, v1, w);
}

// Smooth 2D periodic-in-angle, open-in-altitude value noise.
fn periodic_noise_2d(angle: f32, y: f32, period: u32, offset: f32, seed: u32) -> f32 {
    let p_f = f32(period);
    let u = (angle / TAU) * p_f + offset;
    let cx = floor(u);
    let cy = floor(y);
    let fx = u - cx;
    let fy = y - cy;
    let wx = fx * fx * (3.0 - 2.0 * fx);
    let wy = fy * fy * (3.0 - 2.0 * fy);
    let ix0 = u32(((i32(cx) % i32(period)) + i32(period)) % i32(period));
    let ix1 = (ix0 + 1u) % period;
    let iy0 = u32(i32(cy) + 4096);
    let iy1 = iy0 + 1u;
    let a = hash_u32((ix0 * 1597334677u) ^ (iy0 * 3812015801u) ^ seed);
    let b = hash_u32((ix1 * 1597334677u) ^ (iy0 * 3812015801u) ^ seed);
    let c = hash_u32((ix0 * 1597334677u) ^ (iy1 * 3812015801u) ^ seed);
    let d = hash_u32((ix1 * 1597334677u) ^ (iy1 * 3812015801u) ^ seed);
    return mix(mix(a, b, wx), mix(c, d, wx), wy);
}

fn precipitation_flux(angle: f32, phase: f32, arc_f: f32, hemi_offset: f32) -> f32 {
    let s1 = sin(angle * (2.0 + arc_f) - phase * 7.0 + arc_f * 2.13 + hemi_offset);
    let s2 = sin(angle * (5.0 + 2.0 * arc_f) + phase * 13.0 - arc_f * 1.17 - hemi_offset * 0.7);
    let s3 = sin(angle * (11.0 + arc_f * 3.0) - phase * 23.0 + arc_f * 0.71 + hemi_offset * 1.3);
    return clamp(0.54 + 0.23 * s1 + 0.14 * s2 + 0.09 * s3, 0.0, 1.0);
}

// Sweeping, deeply S-curved auroral arcs with analytic angular derivative.
fn arc_fold(angle: f32, phase: f32, arc_id: u32, hemi_offset: f32) -> vec2<f32> {
    let af = f32(arc_id);

    let f1 = 2.0 + f32(arc_id % 3u);
    let t1 = 11.0 + 3.0 * af;
    let p1 = af * 1.93 + hemi_offset;
    let u1 = angle * f1 + phase * t1 + p1;
    let amp1 = 1.35 + 0.22 * sin(af * 1.7 + hemi_offset);

    let fw = 4.0 + af * 2.0;
    let tw = 17.0 + 4.0 * af;
    let pw = af * 1.43 - hemi_offset * 1.2;
    let uw = angle * fw - phase * tw + pw;
    let warp = 0.72 * sin(uw);
    let d_warp = 0.72 * fw * cos(uw);

    let f2 = 6.0 + f32(arc_id % 3u) * 3.0;
    let t2 = 29.0 + 5.0 * af;
    let p2 = af * 0.91 + hemi_offset * 0.6;
    let u2 = angle * f2 - phase * t2 + p2 + warp;
    let d_u2 = f2 + d_warp;
    let s2 = sin(u2);
    let c2 = cos(u2);
    let amp2 = 0.85;

    let f3 = 15.0 + af * 3.0;
    let t3 = 47.0 + 6.0 * af;
    let p3 = af * 2.61 - hemi_offset * 0.5;
    let u3 = angle * f3 + phase * t3 + p3 + 0.42 * s2;
    let d_u3 = f3 + 0.42 * c2 * d_u2;
    let amp3 = 0.30;

    let fold_deg = amp1 * sin(u1) + amp2 * s2 + amp3 * sin(u3);
    let d_fold_deg = amp1 * cos(u1) * f1
        + amp2 * c2 * d_u2
        + amp3 * cos(u3) * d_u3;
    return vec2<f32>(fold_deg, d_fold_deg);
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32,
        @builtin(instance_index) instance: u32) -> VsOut {
    var out: VsOut;
    let segment = vertex >> 1u;
    let vertical = f32(vertex & 1u);
    let angle = f32(segment) / f32(SEGMENTS) * TAU;
    let layer_index = instance % CURTAINS_PER_HEMISPHERE;
    let is_south = instance >= CURTAINS_PER_HEMISPHERE;
    let hemisphere = select(1.0, -1.0, is_south);
    let hemi_offset = select(0.0, 2.07, is_south);

    // Four staggered sweeping volumetric arcs spanning the quiet-time
    // geomagnetic oval (~66.2..72.0 deg magnetic latitude) so polar observers
    // (Tromso, Lofoten, Reykjavik, Yellowknife, Fairbanks) get layered overhead
    // drapery without leaking into mid-latitude horizons:
    //   Arc 0 (0..2): Primary hero emerald-lime drapery (3 volumetric shells)
    //   Arc 1 (3..5): Counter-sweeping secondary drapery (3 volumetric shells)
    //   Arc 2 (6..7): Equatorward active arc (2 volumetric shells)
    //   Arc 3 (8..9): Poleward sweeping high drapery (2 volumetric shells)
    var arc_id: u32 = 0u;
    var base_lat_deg: f32 = 67.2;
    var radial_offset_deg: f32 = 0.0;
    var shell_core: f32 = 1.0;
    var shell_weight: f32 = 0.40;
    var arc_strength: f32 = 1.0;
    var alt_shift_m: f32 = 0.0;

    if layer_index < 3u {
        arc_id = 0u;
        base_lat_deg = 67.2;
        arc_strength = 1.08;
        if layer_index == 0u {
            radial_offset_deg = -0.32;
            shell_core = 0.18;
            shell_weight = 0.28;
            alt_shift_m = 5000.0;
        } else if layer_index == 1u {
            radial_offset_deg = 0.0;
            shell_core = 1.0;
            shell_weight = 0.54;
            alt_shift_m = 0.0;
        } else {
            radial_offset_deg = 0.34;
            shell_core = 0.18;
            shell_weight = 0.26;
            alt_shift_m = 6000.0;
        }
    } else if layer_index < 6u {
        arc_id = 1u;
        base_lat_deg = 69.4;
        arc_strength = 0.96;
        if layer_index == 3u {
            radial_offset_deg = -0.30;
            shell_core = 0.20;
            shell_weight = 0.28;
            alt_shift_m = 5500.0;
        } else if layer_index == 4u {
            radial_offset_deg = 0.0;
            shell_core = 1.0;
            shell_weight = 0.52;
            alt_shift_m = 1000.0;
        } else {
            radial_offset_deg = 0.30;
            shell_core = 0.20;
            shell_weight = 0.26;
            alt_shift_m = 6500.0;
        }
    } else if layer_index < 8u {
        arc_id = 2u;
        base_lat_deg = 66.2;
        arc_strength = 0.84;
        if layer_index == 6u {
            radial_offset_deg = -0.14;
            shell_core = 0.92;
            shell_weight = 0.56;
            alt_shift_m = -1500.0;
        } else {
            radial_offset_deg = 0.26;
            shell_core = 0.22;
            shell_weight = 0.34;
            alt_shift_m = 7000.0;
        }
    } else {
        arc_id = 3u;
        base_lat_deg = 72.0;
        arc_strength = 0.78;
        if layer_index == 8u {
            radial_offset_deg = -0.14;
            shell_core = 0.90;
            shell_weight = 0.54;
            alt_shift_m = 3000.0;
        } else {
            radial_offset_deg = 0.28;
            shell_core = 0.22;
            shell_weight = 0.32;
            alt_shift_m = 9000.0;
        }
    }

    let arc_f = f32(arc_id);
    let magnetic_north = normalize(MAGNETIC_AXIS);
    let magnetic_x = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), magnetic_north));
    let magnetic_y = normalize(cross(magnetic_north, magnetic_x));
    let around = magnetic_x * cos(angle) + magnetic_y * sin(angle);
    let around_perp = -magnetic_x * sin(angle) + magnetic_y * cos(angle);

    let phase = g.sky.z * (TAU / 4096.0);
    let fold = arc_fold(angle, phase, arc_id, hemi_offset);
    let shell_ripple = radial_offset_deg
        * (1.0 + 0.24 * sin(angle * (7.0 + arc_f * 2.0) - phase * 17.0 + f32(layer_index)));
    let lat_deg = clamp(base_lat_deg + fold.x + shell_ripple, 64.2, 83.5);
    let magnetic_latitude = hemisphere * radians(lat_deg);
    let cos_lat = cos(magnetic_latitude);
    let sin_lat = sin(magnetic_latitude);
    let up = normalize(around * cos_lat + magnetic_north * sin_lat);

    let d_lat_rad = hemisphere * radians(fold.y);
    let north_lat = -around * sin_lat + magnetic_north * cos_lat;
    let raw_tangent = around_perp * cos_lat + north_lat * d_lat_rad;
    let tangent = normalize(raw_tangent) * hemisphere;
    let fold_slope = abs(d_lat_rad) / max(cos_lat, 0.14);
    let fold_energy = smoothstep(0.10, 0.90, fold_slope);

    let flux = precipitation_flux(angle, phase, arc_f, hemi_offset);
    let lower_boundary_m = 103000.0
        + alt_shift_m
        - 7500.0 * flux
        + 3200.0 * sin(angle * 7.0 + arc_f * 1.9 + hemi_offset)
        + 1400.0 * sin(angle * 19.0 - phase * 11.0 - arc_f * 0.8);
    let upper_boundary_m = 275000.0
        + alt_shift_m * 1.4
        + 105000.0 * flux
        + 18000.0 * sin(angle * 5.0 - arc_f * 1.1 + phase * 13.0);

    let mesh_lower_m = lower_boundary_m - 26000.0;
    let mesh_upper_m = upper_boundary_m + 75000.0;
    let requested_altitude = mix(mesh_lower_m, mesh_upper_m, vertical);

    let dipole_field = 3.0 * dot(magnetic_north, up) * up - magnetic_north;
    let field_outward = normalize(dipole_field
        * select(-1.0, 1.0, dot(dipole_field, up) >= 0.0));
    let field_vertical = max(dot(field_outward, up), 0.35);
    let surface_radius = ellipsoid_radius(up);
    let surface_pos = g.planet_center.xyz + up * surface_radius;
    let world_pos = surface_pos
        + field_outward * (requested_altitude / field_vertical);
    let world_up = normalize(world_pos - g.planet_center.xyz);
    let altitude = length(world_pos - g.planet_center.xyz)
        - ellipsoid_radius(world_up);
    let sheet_normal = normalize(cross(field_outward, tangent));

    out.pos = g.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.up_ecef = world_up;
    out.sheet_normal = sheet_normal;
    out.magnetic_angle = angle;
    out.altitude_m = altitude;
    out.arc_meta = vec4<f32>(arc_f, shell_core, hemi_offset, fold_energy);
    out.bounds_weight = vec4<f32>(
        lower_boundary_m,
        upper_boundary_m,
        shell_weight,
        arc_strength,
    );
    return out;
}

fn dome_at(index: u32) -> f32 {
    if index < 4u {
        return g.horizon_glow_0[index];
    }
    return g.horizon_glow_1[index - 4u];
}

fn horizon_sample(direction: vec3<f32>, up: vec3<f32>) -> f32 {
    var east = cross(vec3<f32>(0.0, 0.0, 1.0), up);
    if dot(east, east) < 1e-5 {
        east = cross(vec3<f32>(1.0, 0.0, 0.0), up);
    }
    east = normalize(east);
    let north = normalize(cross(up, east));
    let azimuth = atan2(dot(direction, east), dot(direction, north));
    let sector = fract(azimuth / TAU + 1.0) * 8.0;
    let i0 = u32(floor(sector)) & 7u;
    let i1 = (i0 + 1u) & 7u;
    return mix(dome_at(i0), dome_at(i1), fract(sector));
}

fn planet_blocks(point: vec3<f32>) -> bool {
    let distance = length(point);
    let direction = point / max(distance, 1.0);
    let axes = vec3<f32>(WGS84_A, WGS84_A, WGS84_B);
    let origin = -g.planet_center.xyz / axes;
    let ray = direction / axes;
    let a = dot(ray, ray);
    let b = dot(origin, ray);
    let c = dot(origin, origin) - 1.0;
    let discriminant = b * b - a * c;
    if discriminant <= 0.0 {
        return false;
    }
    let ground_distance = (-b - sqrt(discriminant)) / a;
    return ground_distance > 0.0 && ground_distance < distance - 1000.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if planet_blocks(in.world_pos) {
        discard;
    }

    let solar_altitude = dot(normalize(in.up_ecef), normalize(g.sun_dir.xyz));
    let darkness = 1.0 - smoothstep(sin(radians(-12.0)),
        sin(radians(-4.0)), solar_altitude);
    if darkness <= 0.001 {
        discard;
    }

    let angle = in.magnetic_angle;
    let arc_f = in.arc_meta.x;
    let shell_core = in.arc_meta.y;
    let hemi_offset = in.arc_meta.z;
    let fold_energy = in.arc_meta.w;
    let lower_boundary_m = in.bounds_weight.x;
    let upper_boundary_m = in.bounds_weight.y;
    let shell_weight = in.bounds_weight.z;
    let arc_strength = in.bounds_weight.w;

    let arc_seed = u32(arc_f + 0.5) * 9176u + select(131u, 52177u, hemi_offset > 0.5);
    let phase = g.sky.z * (TAU / 4096.0);
    let drift = g.sky.z * (1.0 / 4096.0);

    let flux = precipitation_flux(angle, phase, arc_f, hemi_offset);
    let h = in.altitude_m;
    let height_above_lower = h - lower_boundary_m;
    let span_m = max(upper_boundary_m - lower_boundary_m, 70000.0);
    let alt_norm = clamp(height_above_lower / span_m, 0.0, 1.35);

    // Broad organic arc modulation: curtains brighten, ripple, and dissolve
    // gracefully across the sky without leaving empty dead voids.
    let arc_env = periodic_noise_1d(angle, 12u, drift * 2.0 + arc_f * 0.37, arc_seed + 17u);
    let arc_gate = 0.24 + 0.76 * smoothstep(0.14, 0.78, arc_env * 0.62 + flux * 0.48);

    // Domain warp gently bends field-aligned shafts across height & longitude.
    let warp_broad = periodic_noise_2d(
        angle,
        alt_norm * 1.1,
        22u,
        -drift * 4.0 + arc_f * 0.21,
        arc_seed + 53u,
    ) - 0.5;
    let w_angle = angle + warp_broad * 0.068;

    // Four smooth, non-periodic noise octaves stretched strongly along vertical
    // field lines (low vertical frequency, organic varying horizontal widths)
    // to create silky, feathery luminous streamers — never a rigid sine barcode
    // and never a featureless airbrush gradient.
    let n_drapery = periodic_noise_2d(
        w_angle,
        alt_norm * 1.05 - drift * 2.0,
        44u,
        drift * 5.0 + arc_f * 0.43,
        arc_seed + 109u,
    );
    let n_pillar = periodic_noise_2d(
        w_angle,
        alt_norm * 0.34,
        128u,
        -drift * 11.0 + arc_f * 0.67,
        arc_seed + 241u,
    );
    let n_streamer = periodic_noise_2d(
        w_angle + warp_broad * 0.022,
        alt_norm * 0.22,
        288u,
        drift * 17.0 - arc_f * 0.19,
        arc_seed + 419u,
    );
    let n_wisp = periodic_noise_2d(
        w_angle - warp_broad * 0.015,
        alt_norm * 0.18,
        544u,
        -drift * 23.0 + arc_f * 0.51,
        arc_seed + 617u,
    );

    // Derivative anti-aliasing converges cleanly to analytical means at distance.
    let fp_pillar = fwidth(angle) * 128.0 / TAU;
    let fp_stream = fwidth(angle) * 288.0 / TAU;
    let fp_wisp = fwidth(angle) * 544.0 / TAU;
    let pillar = mix(smoothstep(0.14, 0.90, n_pillar), 0.50, smoothstep(0.32, 1.45, fp_pillar));
    let streamer = mix(
        pow(max(smoothstep(0.18, 0.92, n_streamer), 1e-6), 1.35),
        0.44,
        smoothstep(0.28, 1.35, fp_stream),
    );
    let wisp = mix(
        pow(max(smoothstep(0.26, 0.95, n_wisp), 1e-6), 1.55),
        0.36,
        smoothstep(0.25, 1.25, fp_wisp),
    );

    // Combine soft luminous drapery mist with distinct, silky vertical rays:
    // inner core shells resolve rich bright streamers while outer halo shells
    // supply velvety atmospheric glow around them.
    let vertical_ray = clamp(0.46 * pillar + 0.38 * streamer + 0.24 * wisp, 0.0, 1.25);
    let core_ray_body = mix(0.28, 0.14, smoothstep(0.15, 0.78, alt_norm))
        + mix(0.76, 1.05, smoothstep(0.10, 0.68, alt_norm)) * vertical_ray;
    let halo_body = 0.44 + 0.56 * n_drapery * (0.65 + 0.50 * pillar);
    let drapery = mix(halo_body, core_ray_body * (0.58 + 0.56 * n_drapery), shell_core);

    // Soft luminous lower border with organic ray-foot undulations.
    let foot_undulation = (pillar - 0.5) * 9000.0 + (n_drapery - 0.5) * 7000.0;
    let h_from_foot = height_above_lower + foot_undulation;
    let lower_soft = mix(15500.0, 6800.0, shell_core);
    let bottom_fade = smoothstep(-lower_soft, lower_soft * 0.90, h_from_foot);

    // Bright vertical streamers shoot dramatically higher into the upper sky,
    // creating natural uneven feathery tops instead of a uniform horizontal ceiling.
    let ray_shoot_m = (vertical_ray * 0.72 + n_drapery * 0.28 - 0.42) * 115000.0;
    let height_above_upper = h - (upper_boundary_m + ray_shoot_m);
    let top_fade = 1.0 - smoothstep(-68000.0, 32000.0, height_above_upper);
    let vertical_fade = bottom_fade * top_fade;

    // Localized substorm patches: ~75-85% of the sky stays iconic luminous
    // emerald-lime & aqua-teal (like classic Norway/Alaska displays), while
    // localized energetic patches blossom with translucent violet & rose-crimson
    // vertical streamers rising above the green core.
    let storm_n = periodic_noise_1d(angle, 9u, -drift * 3.0 + arc_f * 0.53, arc_seed + 701u);
    let storm_raw = smoothstep(0.48, 0.86, storm_n * 0.76 + flux * 0.32 + fold_energy * 0.22);
    let storm_zone = storm_raw * storm_raw;

    // 1. Dominant 557.7 nm atomic oxygen emerald-lime & aqua-teal curtains:
    //    blazing lime-emerald lower core ascending high into silky emerald-teal.
    let rim_u = max(h_from_foot - 5500.0, 0.0) / 22000.0;
    let lower_glow = exp(-rim_u * rim_u);
    let green_decay = exp(-max(h_from_foot, 0.0) / 102000.0);
    let green_profile = green_decay * (0.56 + 0.92 * lower_glow * (0.45 + 0.55 * shell_core));
    let green_tint = mix(
        vec3<f32>(0.24, 1.00, 0.34), // luminous lime-emerald 557.7 nm lower rim
        vec3<f32>(0.03, 0.86, 0.58), // silky emerald-aqua mid/upper drapery
        smoothstep(0.06, 0.55, alt_norm),
    );

    // 2. Soft localized N2+ lavender-violet vertical streamers in active storm
    //    patches (blends organically with green into luminous pale lavender!).
    let violet_u = (h - 220000.0) / 88000.0;
    let violet_streamer = smoothstep(145000.0, 208000.0, h)
        * exp(-violet_u * violet_u)
        * storm_zone
        * (0.35 + 0.95 * pow(max(vertical_ray, 1e-6), 1.35));
    let violet_tint = vec3<f32>(0.44, 0.16, 0.92);

    // 3. Ethereal high-altitude 630.0 nm ruby-rose plumes rising above the most
    //    energetic storm streamers.
    let red_u = (h - 278000.0) / 115000.0;
    let red_streamer = smoothstep(188000.0, 250000.0, h)
        * exp(-red_u * red_u)
        * storm_zone
        * (0.28 + 0.95 * pow(max(vertical_ray, 1e-6), 1.45));
    let red_tint = vec3<f32>(0.84, 0.10, 0.34);

    // 4. Delicate fast-electron rose-pink lower-edge kiss on peak active bends.
    let kiss_u = (h_from_foot - 1200.0) / 6500.0;
    let lower_kiss_profile = exp(-kiss_u * kiss_u)
        * shell_core
        * storm_zone
        * smoothstep(0.55, 0.90, flux * 0.62 + fold_energy * 0.55);
    let kiss_tint = vec3<f32>(0.92, 0.16, 0.52);

    // Soft grazing-edge rolloff + oblique fold boost:
    // Eliminates razor-sharp polygonal silhouette lines where a curved ribbon
    // turns exactly edge-on (`ndotv -> 0`), while glowing softly and warmly at
    // natural oblique fold angles (`ndotv ~ 0.18..0.42`).
    let world_dist = length(in.world_pos);
    let view_direction = -in.world_pos / max(world_dist, 1.0);
    let sheet_n = in.sheet_normal / max(length(in.sheet_normal), 1e-5);
    let ndotv = abs(dot(sheet_n, view_direction));
    let edge_soft = smoothstep(0.0, 0.15, ndotv);
    let oblique_boost = 1.0 / sqrt(ndotv * ndotv + 0.28);
    let path_gain = clamp(oblique_boost * 0.85, 0.72, 1.65) * edge_soft;

    // Curved-Earth airmass extinction, urban skyglow washout, and orbital restraint.
    let planet_dist = length(g.planet_center.xyz);
    let observer_up = -g.planet_center.xyz / max(planet_dist, 1.0);
    let observer_altitude = max(planet_dist - ellipsoid_radius(observer_up), 0.0);
    let air_column = exp(-observer_altitude / 8500.0);
    let low_air_column = exp(-observer_altitude / 1500.0);
    let horizon_dip = -sqrt(min(2.0 * observer_altitude / WGS84_A, 0.99));
    let ray_dir = -view_direction;
    let elev_above_horizon = dot(ray_dir, observer_up) - horizon_dip;
    let sin_el = max(elev_above_horizon, 0.0);
    // Optical airmass (~1 at zenith, ~9 at 5 deg, ~19 at 2 deg) extinguishes
    // distant mid-latitude horizon peeks while keeping overhead polar arcs crisp.
    let airmass = 1.0 / max(sin_el + 0.025 * exp(-11.0 * sin_el), 0.025);
    let atm_trans = exp(-0.24 * (airmass - 1.0));
    let horizon_cutoff = smoothstep(0.012, 0.065, elev_above_horizon);
    let horizon_atten = mix(1.0, atm_trans * horizon_cutoff, air_column);

    // Urban light pollution (Black Marble local + azimuthal horizon domes)
    // washes out quiet aurora in Bortle 8-9 cities, especially near the horizon
    // and for the fainter upper-altitude red/violet 630 nm emissions.
    let local_glow = clamp(g.sky.w * low_air_column, 0.0, 1.0);
    let horizon_lobe = pow(1.0 - clamp(sin_el, 0.0, 1.0), 3.0);
    let dome_glow = horizon_sample(ray_dir, observer_up) * low_air_column;
    let skyglow = local_glow * (0.40 + 0.60 * horizon_lobe)
        + dome_glow * horizon_lobe * 0.70;
    let green_skyglow_vis = 1.0 - smoothstep(0.18, 0.72, skyglow);
    let upper_skyglow_vis = 1.0 - smoothstep(0.10, 0.48, skyglow);

    let orbital_restraint = mix(
        1.0,
        0.24,
        smoothstep(280000.0, 2200000.0, observer_altitude),
    );

    let intensity = darkness
        * vertical_fade
        * drapery
        * arc_gate
        * shell_weight
        * arc_strength
        * path_gain
        * horizon_atten
        * orbital_restraint;

    let green = green_tint * green_profile * 0.72 * green_skyglow_vis;
    let violet = violet_tint * violet_streamer * 0.24 * upper_skyglow_vis;
    let red = red_tint * red_streamer * 0.22 * upper_skyglow_vis;
    let lower_kiss = kiss_tint * lower_kiss_profile * 0.22 * upper_skyglow_vis;

    let color = (green + violet + red + lower_kiss) * intensity;
    if max(color.r, max(color.g, color.b)) < 0.00002 {
        discard;
    }
    return vec4<f32>(color, 1.0);
}

// Shared by world surfaces, sky dome, tree impostors, ground cover, and flora.
// Chromatic aerial perspective + closed-form thermal inversion slab for 3-regime
// boundary-layer haze (urban smog, desert dust/haboob, and valley/coastal mist)
// locked to the unified LookDev horizon palette (`ld`).

struct AerialLayers {
    tau_upper: f32,
    tau_smog: f32,
    tau_dust: f32,
    tau_mist: f32,
};

struct AerialPalette {
    upper: vec3<f32>,
    smog: vec3<f32>,
    dust: vec3<f32>,
    mist: vec3<f32>,
};

fn aerial_height(position: vec3<f32>) -> f32 {
    let radial = position - g.planet_center.xyz;
    let radius = length(radial);
    let polar = radial.z / max(radius, 1.0);
    let surface_radius = 6378137.0 * (1.0 - 0.0033528 * polar * polar);
    return max(radius - surface_radius, 0.0);
}

// Exact exponential integral for a linearly changing height. The symmetric
// small-difference limit avoids cancellation on flat ground and ridge lines.
fn aerial_layer_column(start_height: f32, end_height: f32,
        distance_m: f32, scale_height: f32) -> f32 {
    let difference = (end_height - start_height) / scale_height;
    if abs(difference) < 0.01 {
        return distance_m * exp(-(start_height + end_height) * (0.5 / scale_height))
            * (1.0 + difference * difference / 24.0);
    }
    return distance_m * (exp(-start_height / scale_height)
        - exp(-end_height / scale_height)) / difference;
}

fn aerial_softplus(x: f32) -> f32 {
    return max(x, 0.0) + log(1.0 + exp(-abs(x)));
}

// Overflow-safe closed-form analytic integral through a logistic thermal-inversion
// slab of density 1 / (1 + exp((h - ceiling_h) / softness_m)).
fn aerial_inversion_column(
    h0: f32,
    h1: f32,
    dist: f32,
    ceiling_h: f32,
    softness_m: f32,
) -> f32 {
    let inv_s = 1.0 / max(softness_m, 1.0);
    let u0 = (h0 - ceiling_h) * inv_s;
    let u1 = (h1 - ceiling_h) * inv_s;
    if min(u0, u1) > 25.0 {
        return 0.0;
    }
    if max(u0, u1) < -25.0 {
        return dist;
    }
    let du = u1 - u0;
    if abs(du) < 0.01 {
        return dist / (1.0 + exp(clamp(0.5 * (u0 + u1), -25.0, 25.0)));
    }
    let avg = (aerial_softplus(-u0) - aerial_softplus(-u1)) / du;
    return dist * clamp(avg, 0.0, 1.0);
}

// Returns vec4(smog, dust, valley_mist_regime, precip_curtain_strength).
fn aerial_regime_weights() -> vec4<f32> {
    let aerosol = clamp(g.surface.z, 0.0, 1.0);
    let dust_frac = clamp(g.weather6.x, 0.0, 1.0);
    let hum = clamp(g.weather0.y, 0.0, 1.0);
    let precip = max(g.weather0.w, 0.0);
    let precip_wash = smoothstep(0.8, 8.0, precip) * 0.72;
    let smog = smoothstep(0.14, 0.55, aerosol * (1.0 - dust_frac * 0.72))
        * (1.0 - precip_wash);
    let dust = smoothstep(0.10, 0.50, aerosol * dust_frac * (1.0 - hum * 0.60));
    let mist_density = max(ld.fog_away.w, 0.0);
    let mist_regime = smoothstep(0.00018, 0.00052, mist_density)
        * (1.0 - clamp(smog * 0.65 + dust * 0.85, 0.0, 1.0));
    let curtain = select(0.0, smoothstep(1.5, 16.0, precip), g.surface.w >= 0.0);
    return vec4<f32>(smog, dust, mist_regime, curtain);
}

fn aerial_weather_medium(observer_altitude: f32) -> f32 {
    if g.surface.w < 0.0 {
        return 0.0;
    }
    let low_cloud = clamp(g.weather5.x, 0.0, 1.0);
    let cloud_optical_depth = max(g.weather5.w, 0.0);
    let rain_load = 1.0 - exp(-max(g.weather0.w, 0.0) / 4.0);
    let cloud_base = clamp(g.weather3.x, 300.0, 9000.0);
    let cloud_top = clamp(max(g.weather3.y, cloud_base + 600.0),
        cloud_base + 600.0, 15000.0);
    let access = 1.0 - smoothstep(cloud_top + 1200.0,
        cloud_top + 9000.0, observer_altitude);
    return access * (low_cloud * smoothstep(1.2, 8.0, cloud_optical_depth) * 1.8
        + rain_load * 1.35);
}

fn aerial_layers_with(
    position: vec3<f32>,
    distance_m: f32,
    observer_height: f32,
    observer_up: vec3<f32>,
) -> AerialLayers {
    let midpoint_height = aerial_height(position * 0.5);
    let surface_height = aerial_height(position);
    let half_distance = distance_m * 0.5;
    let local_weather = 1.0 - smoothstep(25000.0, 120000.0, observer_height);
    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    // Clear 35 m foreground dead-zone keeps nearby terrain/trees razor-sharp on
    // clear days while letting dense fog (low visibility) attenuate up to the lens.
    let dead_zone = 35.0 * smoothstep(3000.0, 18000.0, visibility);
    let air_distance = max(distance_m - dead_zone, 0.0);
    let air_scale = air_distance / max(distance_m, 1.0);
    let molecular_column = (aerial_layer_column(observer_height, midpoint_height,
        half_distance, 8000.0) + aerial_layer_column(midpoint_height, surface_height,
        half_distance, 8000.0)) * air_scale;
    let aerosol_column = (aerial_layer_column(observer_height, midpoint_height,
        half_distance, 1800.0) + aerial_layer_column(midpoint_height, surface_height,
        half_distance, 1800.0)) * air_scale;

    let regimes = aerial_regime_weights();
    let smog = regimes.x;
    let dust = regimes.y;
    let curtain = regimes.w;

    let base_density = max(ld.fog_sun.w, 0.8e-5);
    let clear_vis = smoothstep(10000.0, 26000.0, visibility);
    let clear_day_air = smoothstep(0.18, 0.42, ld.sky_glow.w)
        * (1.0 - clamp(ld.sky_horizon_away.w, 0.0, 1.0) * 0.85);
    let near_clear_relief = mix(
        1.0,
        mix(0.42, 0.76, smoothstep(2500.0, 16000.0, distance_m)),
        clear_vis * clear_day_air,
    );
    let raw_visibility_extinction = max(3.912 / visibility - 1.6e-5, 0.0) * near_clear_relief;
    let regime_sum = clamp(smog + dust, 0.0, 1.0);
    // When urban smog or a dust haboob carries low visibility inside the
    // boundary inversion slab, route that extinction into `tau_smog` / `tau_dust`
    // and keep only a clean upper-air residual in `tau_upper` so high peaks
    // above the lid stay crisp while the basin below adopts the regime color.
    let slab_vis_share = regime_sum * 0.92;
    let upper_visibility_extinction = raw_visibility_extinction * (1.0 - slab_vis_share);
    let slab_visibility_extinction = raw_visibility_extinction * slab_vis_share;
    let regime_denom = max(smog + dust, 1e-4);
    let smog_share = select(0.0, smog / regime_denom, regime_sum > 0.001);
    let dust_share = select(0.0, dust / regime_denom, regime_sum > 0.001);
    let precipitation = clamp(g.weather0.w / 24.0, 0.0, 1.0);
    let snow = 1.0 - smoothstep(-0.8, 1.8, g.weather0.x);
    let weather_extinction = precipitation * mix(1.8e-5, 7.0e-5, snow)
        + aerial_weather_medium(observer_height) * 0.5e-5;

    let dh = observer_height - surface_height;
    let valley_base = max(
        0.5 * (observer_height + surface_height - sqrt(dh * dh + 160.0 * 160.0)),
        0.0,
    );

    // Regime 1: Urban smog / thermal inversion lid (base_h + 280..520 m, 55 m softness).
    var tau_smog = 0.0;
    if smog > 0.001 && local_weather > 0.001 && air_distance > 0.0 {
        let smog_ceiling = valley_base + mix(520.0, 280.0, smog);
        let smog_col = aerial_inversion_column(
            observer_height, surface_height, air_distance, smog_ceiling, 55.0,
        );
        let smog_alt = exp(-valley_base / 2600.0);
        let smog_ext = smog * 2.8e-4 + slab_visibility_extinction * smog_share * 0.60;
        tau_smog = smog_col * smog_ext * smog_alt * local_weather;
    }

    // Regime 2: Desert dust / haboob wall (base_h + 750..1900 m, 120 m softness).
    var tau_dust = 0.0;
    if dust > 0.001 && local_weather > 0.001 && air_distance > 0.0 {
        let wind_speed = length(g.wind.xy);
        let dust_height = mix(750.0, 1900.0, clamp(dust + wind_speed / 22.0, 0.0, 1.0));
        let dust_ceiling = valley_base + dust_height;
        let dust_col = aerial_inversion_column(
            observer_height, surface_height, air_distance, dust_ceiling, 120.0,
        );
        let dust_alt = exp(-valley_base / 3800.0);
        let dust_ext = dust * 5.2e-4 + slab_visibility_extinction * dust_share * 0.60;
        tau_dust = dust_col * dust_ext * dust_alt * local_weather;
    }

    // Regime 3: Cool valley / coastal mist blanket + mid-valley stratification.
    var valley_mist = 0.0;
    let mist_density = max(ld.fog_away.w, 0.0);
    let mist_vis_gate = 1.0 - smoothstep(18000.0, 50000.0, visibility);
    if (mist_density > 1e-6 && distance_m > 320.0 && observer_height < 6500.0) {
        let mist_scale_h = max(ld.hemi_sky.w, 40.0);
        // Zero extra basin boost in dry/arid midday air (mist_density <= 0.00012).
        let basin_richness = smoothstep(0.00012, 0.00036, mist_density) * (0.25 + 0.75 * mist_vis_gate);
        let dry_midday = max(clear_day_air * (1.0 - basin_richness), clear_vis * 0.85 * (1.0 - mist_vis_gate));
        let blanket_start = mix(320.0, 1400.0, dry_midday);
        let blanket_end = mix(2000.0, 5400.0, dry_midday);
        let blanket_t = smoothstep(blanket_start, blanket_end, distance_m);
        let needs_veil = basin_richness > 0.001 && mist_vis_gate > 0.001 && distance_m > 700.0;
        if (blanket_t > 0.0 || needs_veil) {
            let rel_obs = max(observer_height - valley_base, 0.0);
            let rel_surf = max(surface_height - valley_base, 0.0);
            let low_basin_gate = select(0.0, exp(-valley_base / 1400.0), basin_richness > 0.001);

            // Layer 1: tight ground-hugging river-valley / coastal mist blanket,
            // sharpened by a 110..220 m inversion lid only in genuine low-visibility
            // valley-fog basins (`mist_vis_gate > 0`).
            var blanket_mist = 0.0;
            if (blanket_t > 0.0) {
                let blanket_column = aerial_layer_column(rel_obs, rel_surf, air_distance, mist_scale_h * 0.72);
                let cliff_clear = exp(-rel_surf / (mist_scale_h * 1.35));
                blanket_mist = blanket_column * mist_density
                    * (0.20 + 0.80 * cliff_clear)
                    * (1.0 + 0.42 * basin_richness * low_basin_gate)
                    * blanket_t;
                if basin_richness > 0.001 && regimes.z > 0.001 && mist_vis_gate > 0.001 {
                    let fog_lid = valley_base + mix(110.0, 220.0, regimes.z);
                    let lid_col = aerial_inversion_column(
                        observer_height, surface_height, air_distance, fog_lid, 42.0,
                    );
                    blanket_mist += lid_col * mist_density * 0.34 * regimes.z * mist_vis_gate
                        * (0.35 + 0.65 * low_basin_gate) * blanket_t;
                }
            }

            // Layer 2: translucent mid-valley stratification separating receding
            // mountain ridges while keeping upper summits sharp.
            var stratified_veil = 0.0;
            if (needs_veil) {
                let upper_scale_h = mist_scale_h * 2.15;
                let upper_column = aerial_layer_column(rel_obs, rel_surf, air_distance, upper_scale_h);
                let summit_clear = exp(-rel_surf / (upper_scale_h * 1.45));
                stratified_veil = upper_column * mist_density * 0.24 * basin_richness * mist_vis_gate
                    * (0.18 + 0.82 * summit_clear) * (0.45 + 0.55 * low_basin_gate)
                    * smoothstep(700.0, 4200.0, distance_m);
            }

            valley_mist = (blanket_mist + stratified_veil)
                * (1.0 - smoothstep(2600.0, 6500.0, observer_height))
                * local_weather;
        }
    }

    // Distant rain/snow curtains below cloud base when precipitation > 1.5 mm/h.
    var precip_curtain = 0.0;
    if curtain > 0.001 && local_weather > 0.001 && distance_m > 240.0 {
        let cloud_base = clamp(g.weather3.x, 300.0, 9000.0);
        let curtain_col = aerial_inversion_column(
            observer_height, surface_height, air_distance, cloud_base, 140.0,
        );
        let shaft_wave = 0.80 + 0.20 * sin(
            dot(position.xy, vec2<f32>(0.0013, 0.0019)) + g.weather2.x * 0.12,
        );
        precip_curtain = curtain_col * curtain * mix(4.2e-5, 1.1e-4, snow)
            * shaft_wave * local_weather * smoothstep(240.0, 2200.0, distance_m);
    }

    // Long-range grazing horizon extinction blends distant ridges and sea
    // horizons seamlessly into the sky dome rather than terminating sharply.
    var far_horizon_depth = 0.0;
    if distance_m > 18000.0 {
        let slant_factor = 1.0 - smoothstep(
            0.0,
            0.14,
            abs(dot(position / max(distance_m, 1.0), observer_up)),
        );
        far_horizon_depth = smoothstep(22000.0, 180000.0, distance_m)
            * (0.35 + 0.85 * slant_factor)
            * (1.0 - smoothstep(18000.0, 50000.0, observer_height));
    }

    let tau_upper = max(
        molecular_column * base_density
            + aerosol_column * (upper_visibility_extinction + weather_extinction) * local_weather
            + precip_curtain
            + far_horizon_depth,
        0.0,
    );
    return AerialLayers(tau_upper, max(tau_smog, 0.0), max(tau_dust, 0.0), max(valley_mist, 0.0));
}

fn aerial_optical_depth_with(
    position: vec3<f32>,
    distance_m: f32,
    observer_height: f32,
    observer_up: vec3<f32>,
) -> f32 {
    let layers = aerial_layers_with(position, distance_m, observer_height, observer_up);
    return max(layers.tau_upper + layers.tau_smog + layers.tau_dust + layers.tau_mist, 0.0);
}

fn aerial_optical_depth(position: vec3<f32>) -> f32 {
    let distance_m = length(position);
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    let observer_up = -g.planet_center.xyz / max(planet_r, 1.0);
    return aerial_optical_depth_with(position, distance_m, observer_height, observer_up);
}

fn aerial_regime_palette(
    rd: vec3<f32>,
    up: vec3<f32>,
    sun_dir: vec3<f32>,
) -> AerialPalette {
    let solar_sine = dot(up, sun_dir);
    let rd_h = rd - up * dot(rd, up);
    let sun_h = sun_dir - up * solar_sine;
    let heading_cos = clamp(
        dot(rd_h, sun_h) / max(length(rd_h) * length(sun_h), 0.01),
        -1.0,
        1.0,
    );
    let toward = smoothstep(-0.35, 0.85, heading_cos);
    let base_haze = mix(ld.fog_away.rgb, ld.fog_sun.rgb, toward);

    // Tight directional Mie forward solar scatter + golden-hour backlit ridge
    // veiling; zero contribution at night (`sun_vis == 0`).
    let mu = max(dot(rd, sun_dir), 0.0);
    let sun_vis = ld.sun_color_intensity.w;
    let glow_str = ld.sky_mid.w;
    let low_sun = 1.0 - smoothstep(0.06, 0.40, max(solar_sine, 0.0));
    let m2 = mu * mu;
    let m3 = m2 * mu;
    let m6 = m3 * m3;
    let m12 = m6 * m6;
    let m24 = m12 * m12;
    let warm_mist_bloom = (0.09 + 0.14 * low_sun) * m3;
    let mie = (warm_mist_bloom + 0.16 * m6 + 0.32 * m24) * glow_str * sun_vis;
    let fog_luma = max(dot(base_haze, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.004);
    let night_city = vec3<f32>(0.048, 0.026, 0.012) * clamp(g.sky.w, 0.0, 1.0)
        * (1.0 - smoothstep(-0.12, 0.06, solar_sine));
    let city_horizon_w = 1.0 - smoothstep(0.02, 0.28, max(dot(rd, up), 0.0));
    let upper = max(
        base_haze + ld.sky_glow.rgb * mie + night_city * (0.28 + 0.32 * city_horizon_w),
        vec3<f32>(0.0),
    );

    // Urban smog: warm brownish-amber sunward and warm tawny-amber away so
    // basin haze matches the LookDev aerosol horizon palette in every heading.
    let smog_away = vec3<f32>(1.04, 0.80, 0.54) * (fog_luma * 0.96);
    let smog_sun = vec3<f32>(1.26, 0.78, 0.38) * (fog_luma * 1.14);
    let smog_mie = (0.18 * m3 + 0.24 * m6 + 0.30 * m12) * sun_vis * max(fog_luma, 0.14);
    let smog = max(
        mix(smog_away, smog_sun, toward)
            + vec3<f32>(1.32, 0.80, 0.34) * smog_mie
            + night_city,
        vec3<f32>(0.0),
    );

    // Desert dust / haboob: sunlit ochre & terracotta-gold + boosted forward Mie.
    let dust_away = vec3<f32>(1.18, 0.70, 0.32) * (fog_luma * 1.00);
    let dust_sun = vec3<f32>(1.36, 0.78, 0.32) * (fog_luma * 1.20);
    let dust_mie = (0.28 * m3 + 0.36 * m6 + 0.40 * m12) * sun_vis * max(fog_luma, 0.16);
    let dust = max(
        mix(dust_away, dust_sun, toward)
            + vec3<f32>(1.40, 0.78, 0.30) * dust_mie
            + night_city * 0.5,
        vec3<f32>(0.0),
    );

    // Cool valley / coastal mist: luminous silver-pearl floor blanket, kissing warm
    // urban skyglow at night above dense cities and harbours.
    let mist_away = mix(ld.fog_away.rgb, vec3<f32>(0.92, 0.96, 1.03) * (fog_luma * 1.14), 0.58);
    let mist_sun = mix(ld.fog_sun.rgb, vec3<f32>(1.08, 1.02, 0.95) * (fog_luma * 1.18), 0.48);
    let mist = max(
        mix(mist_away, mist_sun, toward) + ld.sky_glow.rgb * (mie * 0.85) + night_city * 0.45,
        vec3<f32>(0.0),
    );

    return AerialPalette(upper, smog, dust, mist);
}

// Unified chromatic aerial haze color shared identically between distant terrain
// and the sky dome horizon seam lock (`atmosphere.wgsl` and `sky_environment.wgsl`).
fn aerial_haze_color(rd: vec3<f32>, up: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let regimes = aerial_regime_weights();
    let pal = aerial_regime_palette(rd, up, sun_dir);
    if regimes.x <= 0.001 && regimes.y <= 0.001 && regimes.z <= 0.001 {
        return pal.upper;
    }
    let up_el = max(dot(rd, up), 0.0);
    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    let smog_ang = regimes.x * (1.0 - smoothstep(0.015, 0.16, up_el));
    let dust_ang = regimes.y * (1.0 - smoothstep(0.04, 0.36, up_el));
    // Only bias horizon lock toward luminous silver-pearl mist when upper-air
    // visibility is clear (valley fog), not during low-visibility storm whiteouts.
    let mist_vis_gate = smoothstep(3000.0, 10000.0, visibility);
    let mist_ang = regimes.z * mist_vis_gate * (1.0 - smoothstep(0.01, 0.08, up_el)) * 0.65;
    let layer_sum = smog_ang + dust_ang + mist_ang;
    if layer_sum <= 0.001 {
        return pal.upper;
    }
    let layer_col = (pal.smog * smog_ang + pal.dust * dust_ang + pal.mist * mist_ang) / layer_sum;
    return max(mix(pal.upper, layer_col, clamp(layer_sum, 0.0, 1.0)), vec3<f32>(0.0));
}

// Projects the exact same closed-form inversion slab onto the lower sky dome so
// distant terrain and the sky horizon lock seamlessly with zero seam.
fn apply_sky_inversion_dome(
    sky_col: vec3<f32>,
    rd: vec3<f32>,
    up: vec3<f32>,
    sun_dir: vec3<f32>,
) -> vec3<f32> {
    let regimes = aerial_regime_weights();
    let smog = regimes.x;
    let dust = regimes.y;
    let mist = regimes.z;
    if smog <= 0.001 && dust <= 0.001 && mist <= 0.001 {
        return sky_col;
    }
    let observer_alt = max(length(g.planet_center.xyz) - g.planet_center.w, 0.0);
    let local_weather = 1.0 - smoothstep(25000.0, 120000.0, observer_alt);
    if local_weather <= 0.001 {
        return sky_col;
    }

    let signed_el = clamp(dot(rd, up), -0.25, 1.0);
    let up_el = max(signed_el, 0.0);
    let sky_range = 32000.0;
    let h0 = observer_alt;
    let h1 = max(observer_alt + signed_el * sky_range, 0.0);
    // Share the identical smooth `valley_base` and `tau_upper` / slab routing
    // used by `aerial_layers_with` so `depth == 0` sky pixels and `depth > 0`
    // mountain silhouettes agree smoothly with zero ridge halo.
    let dh = h0 - h1;
    let valley_base = max(0.5 * (h0 + h1 - sqrt(dh * dh + 160.0 * 160.0)), 0.0);

    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    let base_density = max(ld.fog_sun.w, 0.8e-5);
    let clear_vis = smoothstep(10000.0, 26000.0, visibility);
    let clear_day_air = smoothstep(0.18, 0.42, ld.sky_glow.w)
        * (1.0 - clamp(ld.sky_horizon_away.w, 0.0, 1.0) * 0.85);
    let near_clear_relief = mix(1.0, 0.76, clear_vis * clear_day_air);
    let raw_visibility_extinction = max(3.912 / visibility - 1.6e-5, 0.0) * near_clear_relief;
    let regime_sum = clamp(smog + dust, 0.0, 1.0);
    let slab_vis_share = regime_sum * 0.92;
    let upper_visibility_extinction = raw_visibility_extinction * (1.0 - slab_vis_share);
    let slab_visibility_extinction = raw_visibility_extinction * slab_vis_share;
    let regime_denom = max(smog + dust, 1e-4);
    let smog_share = select(0.0, smog / regime_denom, regime_sum > 0.001);
    let dust_share = select(0.0, dust / regime_denom, regime_sum > 0.001);

    let molecular_column = aerial_layer_column(h0, h1, sky_range, 8000.0);
    let aerosol_column = aerial_layer_column(h0, h1, sky_range, 1800.0);
    let tau_upper = max(
        molecular_column * base_density
            + aerosol_column * upper_visibility_extinction * local_weather,
        0.0,
    );

    // Smooth horizon elevation ramps prevent any hard angular step along
    // distant mountain skylines while preserving a rich low-horizon slab.
    let smog_el_ramp = 1.0 - smoothstep(0.012, 0.18, up_el);
    let dust_el_ramp = 1.0 - smoothstep(0.035, 0.38, up_el);
    let mist_el_ramp = 1.0 - smoothstep(0.008, 0.095, up_el);

    var tau_smog = 0.0;
    if smog > 0.001 && smog_el_ramp > 0.001 {
        let smog_ceiling = valley_base + mix(520.0, 280.0, smog);
        let smog_col_m = aerial_inversion_column(h0, h1, sky_range, smog_ceiling, 90.0);
        let smog_alt = exp(-valley_base / 2600.0);
        let smog_ext = smog * 2.8e-4 + slab_visibility_extinction * smog_share * 0.60;
        tau_smog = smog_col_m * smog_ext * smog_alt * local_weather * smog_el_ramp;
    }
    var tau_dust = 0.0;
    if dust > 0.001 && dust_el_ramp > 0.001 {
        let wind_speed = length(g.wind.xy);
        let dust_height = mix(750.0, 1900.0, clamp(dust + wind_speed / 22.0, 0.0, 1.0));
        let dust_ceiling = valley_base + dust_height;
        let dust_col_m = aerial_inversion_column(h0, h1, sky_range, dust_ceiling, 160.0);
        let dust_alt = exp(-valley_base / 3800.0);
        let dust_ext = dust * 5.2e-4 + slab_visibility_extinction * dust_share * 0.60;
        tau_dust = dust_col_m * dust_ext * dust_alt * local_weather * dust_el_ramp;
    }
    let sky_mist_vis_gate = 1.0 - smoothstep(18000.0, 50000.0, visibility);
    var tau_mist = 0.0;
    if mist > 0.001 && mist_el_ramp > 0.001 && sky_mist_vis_gate > 0.001 {
        let mist_ceiling = valley_base + mix(110.0, 220.0, mist);
        let mist_col_m = aerial_inversion_column(h0, h1, sky_range, mist_ceiling, 95.0);
        tau_mist = mist_col_m * mist * sky_mist_vis_gate * exp(-valley_base / 1800.0) * 1.2e-4
            * local_weather * mist_el_ramp;
    }

    let tau_slab = tau_smog + tau_dust + tau_mist;
    if tau_slab <= 0.001 {
        return sky_col;
    }
    let pal = aerial_regime_palette(rd, up, sun_dir);
    let sun_vis = ld.sun_color_intensity.w;
    let k_smog = mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.96, 1.58), sun_vis);
    let k_dust = mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.94, 1.72), sun_vis);
    let k_mist = mix(vec3<f32>(1.0), vec3<f32>(0.96, 1.00, 1.04), sun_vis);
    let trans = exp(-min(k_smog * tau_smog + k_dust * tau_dust + k_mist * tau_mist, vec3<f32>(24.0)));
    let tau_total = tau_upper + tau_slab;
    let slab_col = (pal.upper * tau_upper
        + pal.smog * tau_smog
        + pal.dust * tau_dust
        + pal.mist * tau_mist) / tau_total;
    return max(sky_col * trans + slab_col * (vec3<f32>(1.0) - trans), vec3<f32>(0.0));
}

fn aerial_horizon_radiance(direction: vec3<f32>) -> vec3<f32> {
    let up = normalize(-g.planet_center.xyz);
    let sun = normalize(g.sun_dir.xyz);
    return aerial_haze_color(direction, up, sun);
}

fn apply_aerial_perspective(color: vec3<f32>, position: vec3<f32>, sample_pitch_m: f32) -> vec3<f32> {
    let distance_m = length(position);
    if distance_m < 0.001 {
        return color;
    }
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    let orbital_fade = 1.0 - smoothstep(250000.0, 420000.0, observer_height);
    // Low-altitude L6/L7 horizon cells must always receive full aerial
    // perspective; only apply the coarse-pitch limb guard at high/orbital altitude.
    let high_alt_pitch_guard = mix(
        1.0,
        clamp((4000.0 - sample_pitch_m) / 3000.0, 0.0, 1.0),
        smoothstep(25000.0, 60000.0, observer_height),
    );
    let coarse_fade = high_alt_pitch_guard * orbital_fade;
    if coarse_fade <= 0.0 {
        return color;
    }
    let observer_up = -g.planet_center.xyz / max(planet_r, 1.0);
    let layers = aerial_layers_with(position, distance_m, observer_height, observer_up);
    let tau_total = layers.tau_upper + layers.tau_smog + layers.tau_dust + layers.tau_mist;
    if tau_total <= 1e-6 {
        return color;
    }
    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    let sun_vis = ld.sun_color_intensity.w;
    // Separate spectral extinction for clean upper Rayleigh air vs blue-absorbing
    // urban smog, mineral dust haboob, and neutral silver-pearl valley mist.
    let spectral_w = smoothstep(3500.0, 14000.0, visibility) * sun_vis;
    let k_upper = mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.84, 0.98, 1.24), spectral_w);
    let k_smog = mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.96, 1.58), sun_vis);
    let k_dust = mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.94, 1.72), sun_vis);
    let k_mist = mix(vec3<f32>(1.0), vec3<f32>(0.96, 1.00, 1.04), sun_vis);
    let tau_rgb = min(
        k_upper * layers.tau_upper
            + k_smog * layers.tau_smog
            + k_dust * layers.tau_dust
            + k_mist * layers.tau_mist,
        vec3<f32>(40.0),
    );
    let transmittance = mix(vec3<f32>(1.0), exp(-tau_rgb), coarse_fade);

    let rd = position / distance_m;
    let sun_dir = normalize(g.sun_dir.xyz);
    let regimes = aerial_regime_weights();
    let pal = aerial_regime_palette(rd, observer_up, sun_dir);
    let inv_total = 1.0 / tau_total;
    let w_smog = layers.tau_smog * inv_total;
    let w_dust = layers.tau_dust * inv_total;
    let w_mist = layers.tau_mist * inv_total;
    let w_upper = max(1.0 - w_smog - w_dust - w_mist, 0.0);
    let inscatter = pal.upper * w_upper
        + pal.smog * w_smog
        + pal.dust * w_dust
        + pal.mist * w_mist;
    return color * transmittance + inscatter * (vec3<f32>(1.0) - transmittance);
}

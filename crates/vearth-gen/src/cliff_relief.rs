//! Deterministic 3D biome-aware geometric cliff relief for steep mountain,
//! coastal headland, and canyon slopes.
//!
//! Evaluates a pure function of ECEF world coordinates, slope, elevation, and
//! grid pitch so shared vertices on adjacent terrain cells displace identically
//! with zero cracks. Combines fractured gneiss blocks, jagged coastal headland
//! crags (`elev = 6..400 m && slope_tan > 0.36`), mid-slope rocky ridge spurs,
//! alpine ridged-multifractal arête sharpening (`elev > 1300 m && slope_tan > 0.52`),
//! and horizontal sedimentary bench stepping on warm/dry canyon walls
//! (`slope_tan > 0.55`). Returns 0 on flat/gentle ground, shorelines (`<= 2.5 m`),
//! or coarse regional cells.

use glam::DVec3;
use vearth_data::climate::ClimateAtlas;

#[inline]
fn cell_hash(i: i32, j: i32, k: i32, salt: u32) -> u32 {
    let mut h = (i as u32).wrapping_mul(0x27d4_eb2d)
        ^ (j as u32).wrapping_mul(0x1656_67b1)
        ^ (k as u32).wrapping_mul(0x9e37_79b1)
        ^ salt;
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth 3D value noise in `[-1, 1]` using C1 Hermite interpolation evaluated
/// directly on planetary `f64` ECEF lattice coordinates (no periodic wrap seams).
#[inline]
fn value_noise3_ecef(ecef_pos: DVec3, cell_m: f64, ox: f64, oy: f64, oz: f64, salt: u32) -> f32 {
    let x = ecef_pos.x / cell_m + ox;
    let y = ecef_pos.y / cell_m + oy;
    let z = ecef_pos.z / cell_m + oz;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = (x - f64::from(ix)) as f32;
    let fy = (y - f64::from(iy)) as f32;
    let fz = (z - f64::from(iz)) as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let corner = |dx: i32, dy: i32, dz: i32| -> f32 {
        let h = cell_hash(ix + dx, iy + dy, iz + dz, salt);
        ((h >> 8) as f32 / 8_388_607.5) - 1.0
    };

    let c000 = corner(0, 0, 0);
    let c100 = corner(1, 0, 0);
    let c010 = corner(0, 1, 0);
    let c110 = corner(1, 1, 0);
    let c001 = corner(0, 0, 1);
    let c101 = corner(1, 0, 1);
    let c011 = corner(0, 1, 1);
    let c111 = corner(1, 1, 1);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

/// C1-continuous periodic terrace wave in `[-1, 1]`: steep resistant caprock
/// riser (`0.0..0.20`), flat protruding ledge (`0.20..0.64`), and softer talus
/// recess (`0.64..1.0`).
#[inline]
fn sedimentary_bench_wave(phase: f32) -> f32 {
    let p = phase.rem_euclid(1.0);
    let riser = smoothstep(0.0, 0.20, p);
    let recess = 1.0 - smoothstep(0.64, 1.0, p);
    riser * recess * 2.0 - 1.0
}

#[inline]
fn warm_dry_canyon_factor(ecef_pos: DVec3) -> f32 {
    let r = ecef_pos.length().max(1.0);
    let lat = (ecef_pos.z / r).clamp(-1.0, 1.0).asin();
    let lon = ecef_pos.y.atan2(ecef_pos.x);
    let climate = ClimateAtlas::bundled().annual_surface(lat, lon);
    let arid_precip = 1.0 - smoothstep(0.75, 1.85, climate.precipitation_mm_day);
    let arid_humid = 1.0 - smoothstep(0.42, 0.62, climate.relative_humidity);
    let warm = smoothstep(5.5, 12.5, climate.mean_temperature_c);
    (arid_precip * arid_humid).clamp(0.0, 1.0) * warm
}

#[inline]
fn facet(h: u32, dx: f32, dy: f32, dz: f32) -> f32 {
    let r = (h ^ 0x5bd1_e995).wrapping_mul(0x2c1b_3c6d);
    let base = ((r & 255) as f32 / 127.5 - 1.0) * 0.72;
    let tx = (((r >> 8) & 255) as f32 / 127.5 - 1.0) * dx;
    let ty = (((r >> 16) & 255) as f32 / 127.5 - 1.0) * dy;
    let tz = (((r >> 24) & 255) as f32 / 127.5 - 1.0) * dz;
    base - (tx + ty + tz) * 0.58
}

/// 3D Voronoi-like jointed rock block field: flat tilted facets separated by
/// sharp-but-mesh-resolvable fracture joints, evaluated directly on planetary
/// `f64` ECEF coordinates without periodic wrap seams.
fn block_field_ecef(
    ecef_pos: DVec3,
    cell_m: f64,
    ox: f64,
    oy: f64,
    oz: f64,
    salt: u32,
    soft: f32,
) -> (f32, f32) {
    let x = ecef_pos.x / cell_m + ox;
    let y = ecef_pos.y / cell_m + oy;
    let z = ecef_pos.z / cell_m + oz;
    let ix = (x - 0.5).floor() as i32;
    let iy = (y - 0.5).floor() as i32;
    let iz = (z - 0.5).floor() as i32;
    let rx = (x - f64::from(ix)) as f32;
    let ry = (y - f64::from(iy)) as f32;
    let rz = (z - f64::from(iz)) as f32;

    let mut a = f32::MAX;
    let mut b = f32::MAX;
    let (mut ha, mut hb) = (0u32, 0u32);
    let (mut ax, mut ay, mut az) = (0.0f32, 0.0f32, 0.0f32);
    let (mut bx, mut by, mut bz) = (0.0f32, 0.0f32, 0.0f32);

    for dk in 0..=1i32 {
        for dj in 0..=1i32 {
            for di in 0..=1i32 {
                let h = cell_hash(ix + di, iy + dj, iz + dk, salt);
                let dx = rx - (di as f32 + 0.22 + (h & 1023) as f32 * 0.000_547);
                let dy = ry - (dj as f32 + 0.22 + ((h >> 10) & 1023) as f32 * 0.000_547);
                let dz = rz - (dk as f32 + 0.22 + ((h >> 20) & 1023) as f32 * 0.000_547);
                let d = dx * dx + dy * dy + dz * dz;
                if d < a {
                    b = a;
                    hb = ha;
                    bx = ax;
                    by = ay;
                    bz = az;
                    a = d;
                    ha = h;
                    ax = dx;
                    ay = dy;
                    az = dz;
                } else if d < b {
                    b = d;
                    hb = h;
                    bx = dx;
                    by = dy;
                    bz = dz;
                }
            }
        }
    }

    let edge = b.sqrt() - a.sqrt();
    let va = facet(ha, ax, ay, az);
    let v = if edge < soft {
        let w = 0.5 + 0.5 * smoothstep(0.0, soft, edge);
        va * w + facet(hb, bx, by, bz) * (1.0 - w)
    } else {
        va
    };
    (v, edge)
}

/// Computes crack-free vertical/normal rock relief in metres for a steep terrain
/// corner at `ecef_pos`. Returns 0.0 on gentle slopes, lowlands near sea level,
/// or coarse regional cells.
pub(crate) fn displacement_m(
    ecef_pos: DVec3,
    raw_slope_tan: f32,
    elev_m: f32,
    spacing_m: f32,
) -> f32 {
    if raw_slope_tan <= 0.36 || elev_m <= 6.0 || spacing_m >= 48.0 {
        return 0.0;
    }
    let steep = smoothstep(0.36, 0.88, raw_slope_tan);
    let above_water = smoothstep(6.0, 16.0, elev_m);
    let macro_lod = 1.0 - smoothstep(18.0, 46.0, spacing_m);
    let mask = steep * above_water * macro_lod;
    if mask <= 1e-4 {
        return 0.0;
    }

    let warm_dry = warm_dry_canyon_factor(ecef_pos);
    let canyon_weight = if raw_slope_tan > 0.55 && warm_dry > 1e-3 {
        warm_dry * smoothstep(0.55, 1.05, raw_slope_tan)
    } else {
        0.0
    };

    // Great jointed mountain slabs (~42 m scale) with stepped fracture seams.
    // Slightly damped on warm/dry canyon cliffs so sedimentary benches read cleanly.
    let block_scale = 1.0 - 0.35 * canyon_weight;
    let (v_great, edge_great) = block_field_ecef(ecef_pos, 42.0, 0.0, 0.0, 0.0, 0x3f17_a129, 0.15);
    let crack_great = (1.0 - smoothstep(0.0, 0.14, edge_great)) * 0.48;
    let mut disp = (v_great * 4.8 - crack_great * 2.6) * macro_lod * block_scale;

    // Secondary angular rock blocks (~16 m scale) on detailed hillside cells.
    let mid_lod = 1.0 - smoothstep(4.5, 14.0, spacing_m);
    if mid_lod > 1e-4 {
        let (v_mid, edge_mid) =
            block_field_ecef(ecef_pos, 16.0, 13.7, -7.3, 5.1, 0x08a7_c41d, 0.18);
        let crack_mid = (1.0 - smoothstep(0.0, 0.16, edge_mid)) * 0.40;
        disp += (v_mid * 1.85 - crack_mid * 1.05) * mid_lod * block_scale;
    }

    // Coastal sea-cliff & headland fractured faceting (`elev = 6..420 m`,
    // `slope_tan > 0.36`): adds crisp angular crags and buttress joints so
    // steep ocean bluffs and headlands break up smooth 30 m DEM silhouettes.
    if elev_m < 420.0 {
        let coastal_band = smoothstep(6.0, 18.0, elev_m) * (1.0 - smoothstep(260.0, 420.0, elev_m));
        let headland_w = coastal_band * (1.0 - 0.55 * warm_dry);
        if headland_w > 1e-4 {
            let (v_head, edge_head) =
                block_field_ecef(ecef_pos, 24.0, -9.1, 4.7, -6.3, 0x4845_4144, 0.13);
            let seam_head = (1.0 - smoothstep(0.0, 0.13, edge_head)) * 0.52;
            let mut coast_crag = (v_head * 2.5 - seam_head * 1.4) * macro_lod;
            if mid_lod > 1e-4 {
                let (v_fine, edge_fine) =
                    block_field_ecef(ecef_pos, 10.5, 3.2, -8.4, 11.9, 0x4352_4147, 0.16);
                let seam_fine = (1.0 - smoothstep(0.0, 0.15, edge_fine)) * 0.38;
                coast_crag += (v_fine * 1.15 - seam_fine * 0.65) * mid_lod;
            }
            disp += coast_crag * headland_w;
        }
    }

    // Mid-mountain rocky ridge spur sharpening (`elev > 80 m && slope_tan > 0.38`):
    // carves sharper rocky spurs along steep flanks below the high-alpine arête belt.
    if elev_m > 80.0 && raw_slope_tan > 0.38 {
        let spur_elev =
            smoothstep(80.0, 260.0, elev_m) * (1.0 - 0.55 * smoothstep(1300.0, 2100.0, elev_m));
        let spur_slope = smoothstep(0.38, 0.78, raw_slope_tan);
        let spur_w = spur_elev * spur_slope * (1.0 - 0.65 * warm_dry);
        if spur_w > 1e-4 {
            let n1 = value_noise3_ecef(ecef_pos, 76.0, 5.4, -3.1, 8.7, 0x5350_5552);
            let r1 = (1.0 - n1.abs()).powi(2);
            let r2 = if mid_lod > 1e-4 {
                let n2 = value_noise3_ecef(ecef_pos, 28.0, -11.2, 6.8, -4.9, 0x5350_5553);
                (1.0 - n2.abs()).powi(2) * (0.45 + 0.55 * r1) * mid_lod
            } else {
                0.0
            };
            let spur = (r1 * 0.70 + r2 * 0.30) - 0.34;
            disp += spur * 2.8 * spur_w * macro_lod;
        }
    }

    // Alpine ridge-sharpening / arête crest term (`elev > 1300 m && slope_tan > 0.52`):
    // two-octave ridged multifractal `(1 - |noise|)^2` sharpens coarse 30 m DEM
    // slopes in the Alps, Rockies, and Patagonia into sculpted glacial arêtes.
    if elev_m > 1300.0 && raw_slope_tan > 0.52 {
        let alpine_elev = smoothstep(1300.0, 2100.0, elev_m);
        let alpine_slope = smoothstep(0.52, 0.92, raw_slope_tan);
        let alpine_weight = alpine_elev * alpine_slope * (1.0 - 0.65 * warm_dry);
        if alpine_weight > 1e-4 {
            let n1 = value_noise3_ecef(ecef_pos, 108.0, 0.0, 0.0, 0.0, 0x51a7_29c3);
            let r1 = (1.0 - n1.abs()).powi(2);
            let n2 = value_noise3_ecef(ecef_pos, 44.0, 19.3, -11.7, 27.1, 0x9c4e_71b5);
            let r2 = (1.0 - n2.abs()).powi(2) * (0.42 + 0.58 * r1);
            let ridge = (r1 * 0.68 + r2 * 0.32) - 0.34;
            disp += ridge * 5.6 * alpine_weight * macro_lod;
        }
    }

    // Horizontal sedimentary bench stepping on warm/dry steep canyon faces
    // (`slope_tan > 0.55`): carves resistant caprock ledges and softer shale
    // recesses into Grand Canyon and Monument Valley silhouettes.
    if canyon_weight > 1e-4 {
        let bed_warp = value_noise3_ecef(ecef_pos, 240.0, 0.0, 0.0, 0.0, 0x6b21_d347) * 5.8;
        let strat_h = elev_m + bed_warp;
        let major_bench = sedimentary_bench_wave(strat_h / 28.0) * 2.85;
        let minor_bench = sedimentary_bench_wave((strat_h + 4.2) / 11.0) * 1.10 * mid_lod;
        disp += (major_bench + minor_bench) * canyon_weight * macro_lod;
    }

    // Bounded to ±9.5 m so coarse DEM skylines stay monumental without breaking
    // roads, water levels, terrain relief bounds, or flattened landmark pads.
    (disp * mask).clamp(-9.5, 9.5)
}

/// Per-corner procedural geomorphology synthesis output.
/// Total `disp_m` is clamped to `[-22.0, +22.0] m` (flat-plain erg megadunes up
/// to `±22.0 m`, steep-DEM erg ridges `[-12.0, +12.0] m`, non-dune cliff relief
/// `[-10.0, +10.0] m`) and masked to `0.0` on protected zones (roads, buildings,
/// water, flattened landmarks, coarse cells).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GeomorphSample {
    pub disp_m: f32,
    pub gully: f32,
    pub talus: f32,
    pub coastal_cliff: f32,
    pub gravel_bar: f32,
    pub erg_dune: f32,
}

/// Pure-ECEF input for crack-free geomorphology evaluation at a terrain corner.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GeomorphInput {
    pub ecef_pos: DVec3,
    pub up: DVec3,
    pub downhill: DVec3,
    pub raw_slope_tan: f32,
    pub elev_m: f32,
    pub spacing_m: f32,
    pub laplacian_m: f32,
    pub uphill_steep_tan: f32,
    pub min_5x5_m: f32,
    pub river_dist_m: f32,
    pub protect_mask: f32,
    pub erg_protect_mask: f32,
    pub erg_dune_strength: f32,
}

/// Exact C1-continuous piecewise quadratic-linear-quadratic ramp on `[0, 1]`
/// with zero derivatives at both endpoints, start rounding width `r0`, end
/// rounding width `r1`, and constant planar slope `1 / (1 - 0.5 * (r0 + r1))`
/// across `[r0, 1 - r1]`.
#[inline]
pub(crate) fn planar_ramp_asym(u: f32, r0: f32, r1: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    let r0 = r0.clamp(0.02, 0.45);
    let r1 = r1.clamp(0.02, 0.45);
    let slope = 1.0 / (1.0 - 0.5 * (r0 + r1));
    if u < r0 {
        0.5 * slope * u * u / r0
    } else if u <= 1.0 - r1 {
        slope * (u - 0.5 * r0)
    } else {
        let v = 1.0 - u;
        1.0 - 0.5 * slope * v * v / r1
    }
}

/// C1-continuous, zero-mean asymmetric aerodynamic dune wave in `[-1, +1]`:
/// ~72% gently convex windward stoss ramp rising out of a broad sweeping trough
/// to a crisp knife-edge crest, followed by a ~28% smooth planar leeward slip
/// face flaring softly back into the next interdune trough.
#[inline]
fn dune_ridge_profile(phase: f32) -> f32 {
    const STOSS_FRAC: f32 = 0.72;
    let p = phase.rem_euclid(1.0);
    if p < STOSS_FRAC {
        let u = p / STOSS_FRAC;
        let s = planar_ramp_asym(u, 0.30, 0.04);
        let convex = s + 0.12 * s * (1.0 - s);
        convex * 2.0 - 1.0
    } else {
        let u = (p - STOSS_FRAC) / (1.0 - STOSS_FRAC);
        1.0 - planar_ramp_asym(u, 0.05, 0.28) * 2.0
    }
}

/// Pure-ECEF, halo-identical erg dune mask strength in `[0, 1]`.
/// Strictly `0.0` below `8.0 m` elevation, on sheer bedrock (`raw_slope_tan >= 0.85`),
/// in rocky canyon deserts (Monument Valley, Wadi Rum), or outside sandy ergs.
pub(crate) fn erg_dune_region_strength(
    ecef_pos: DVec3,
    elev_m: f32,
    raw_slope_tan: f32,
    sand_poly_interior: f32,
) -> f32 {
    if !elev_m.is_finite() || elev_m <= 8.0 || raw_slope_tan >= 0.85 {
        return 0.0;
    }
    let (lat_rad, lon_rad, _) = vearth_core::ellipsoid::ecef_to_geodetic(ecef_pos);
    let lat_deg = lat_rad.to_degrees();
    let lon_deg = lon_rad.to_degrees();
    let desert = crate::desert_weights(lat_deg, lon_deg);
    let canyon_suppress = 1.0 - smoothstep(0.10, 0.40, desert.canyon_weight());
    if canyon_suppress <= 1e-4 {
        return 0.0;
    }
    let poly_w = sand_poly_interior.clamp(0.0, 1.0);
    let climate = crate::climate_at(lat_rad, lon_rad, elev_m);
    let arid_gate = smoothstep(0.42, 0.62, climate.arid) * smoothstep(3.0, 8.5, climate.temp_c);
    if arid_gate <= 1e-4 {
        return 0.0;
    }
    let hyper_arid_w = smoothstep(0.74, 0.88, climate.arid) * smoothstep(9.5, 15.5, climate.temp_c);
    if desert.erg_dune <= 1e-4 && poly_w <= 1e-4 && hyper_arid_w <= 1e-4 {
        return 0.0;
    }
    let poly_erg = if poly_w > 1e-4 {
        poly_w * smoothstep(0.65, 0.80, climate.arid) * smoothstep(7.0, 12.0, climate.temp_c) * 0.78
    } else {
        0.0
    };
    // Generalized hyper-arid sand-sea envelope (Sahara, Arabia, Central Asia,
    // Australia, Namib) so unmapped desert interiors synthesize organic
    // sweeping erg dune fields rather than flat plains, while rocky canyons
    // stay strictly suppressed via `canyon_suppress`.
    let global_erg = if hyper_arid_w > 1e-4 {
        let sea_macro =
            0.5 + 0.5 * value_noise3_ecef(ecef_pos, 48_000.0, 3.1, -7.4, 5.9, 0x4745_5247);
        let sea_meso =
            0.5 + 0.5 * value_noise3_ecef(ecef_pos, 14_000.0, -8.3, 4.7, -2.1, 0x4745_5232);
        let erg_field =
            (0.48 + 0.52 * smoothstep(0.18, 0.72, sea_macro * 0.62 + sea_meso * 0.38)) * 0.94;
        hyper_arid_w * erg_field
    } else {
        0.0
    };
    let elev_gate = smoothstep(8.0, 22.0, elev_m);
    let slope_gate = 1.0 - smoothstep(0.62, 0.85, raw_slope_tan);
    (desert.erg_dune.max(poly_erg).max(global_erg)
        * arid_gate
        * canyon_suppress
        * elev_gate
        * slope_gate)
        .clamp(0.0, 1.0)
}

/// Pure-ECEF, crack-free, band-limited asymmetric sinuous aerodynamic dune
/// displacement in metres. Evaluated identically from ECEF position alone so
/// shared chunk edges and 1-ring central-difference shading normals match
/// bit-for-bit across adjacent cells.
pub(crate) fn erg_dune_displacement_m(
    ecef_pos: DVec3,
    elev_m: f32,
    raw_slope_tan: f32,
    spacing_m: f32,
    erg_dune_strength: f32,
) -> f32 {
    let strength = erg_dune_strength.clamp(0.0, 1.0);
    if strength <= 1e-4 || elev_m <= 8.0 || raw_slope_tan >= 0.85 || spacing_m >= 145.0 {
        return 0.0;
    }
    let lod0 = 1.0 - smoothstep(75.0, 145.0, spacing_m);
    let lod1 = 1.0 - smoothstep(40.0, 96.0, spacing_m);
    if lod0 <= 1e-4 && lod1 <= 1e-4 {
        return 0.0;
    }
    const EARTH_R_M: f64 = vearth_core::ellipsoid::MEAN_RADIUS;
    let (lat_rad, lon_rad, _) = vearth_core::ellipsoid::ecef_to_geodetic(ecef_pos);
    let desert = crate::desert_weights(lat_rad.to_degrees(), lon_rad.to_degrees());

    // Gentle single slope damping (never double-squared against `erg_dune_region_strength`)
    // plus gypsum LiDAR damping so White Sands' native 4 m LiDAR dunes stay crisp
    // without synthetic waves punching steep craters into real slip faces.
    let elev_gate = smoothstep(8.0, 22.0, elev_m);
    let disp_slope_damp = 1.0 - 0.85 * smoothstep(0.45, 0.78, raw_slope_tan);
    let gypsum_damp = 1.0 - 0.72 * desert.white_gypsum;
    let mask = strength * elev_gate * disp_slope_damp * gypsum_damp;
    if mask <= 1e-4 {
        return 0.0;
    }

    // 0th-order Saharan draa / megadune carrier (λ₀ ≈ 620 m): builds sweeping
    // 25–42 m peak-to-trough megadunes on flat DEM sand sheets where 30 m DEM
    // data lacks resolved megadunes, while smoothly damping to 0 on steep real
    // DEM dune flanks (e.g. Erg Chebbi, Namib) so real geography is preserved.
    let flat_draa = 1.0 - smoothstep(0.06, 0.22, raw_slope_tan);
    let mut disp = 0.0f32;
    if lod0 > 1e-4 && flat_draa > 1e-4 {
        let warp_draa_slow = value_noise3_ecef(ecef_pos, 2200.0, 5.4, -9.1, 3.7, 0x4452_4141);
        let warp_draa_mid = value_noise3_ecef(ecef_pos, 920.0, -4.8, 6.2, -11.3, 0x4452_4132);
        let phase_warp_0 = f64::from(warp_draa_slow * 1.25 + warp_draa_mid * 0.32);
        const LAMBDA0_M: f64 = 620.0;
        const ALPHA0_RAD: f64 = 0.366_519_14; // ~21 deg
        let k0_lat = EARTH_R_M * ALPHA0_RAD.cos() / LAMBDA0_M;
        let k0_lon_cycles =
            (EARTH_R_M * ALPHA0_RAD.sin() * std::f64::consts::TAU / LAMBDA0_M).round();
        let phase0 =
            (lat_rad * k0_lat + lon_rad * (k0_lon_cycles / std::f64::consts::TAU) + phase_warp_0)
                .rem_euclid(1.0) as f32;
        let w0 = dune_ridge_profile(phase0);
        let env0_broad =
            0.5 + 0.5 * value_noise3_ecef(ecef_pos, 2400.0, -7.2, 4.3, 8.9, 0x4452_4133);
        let env0_meso =
            0.5 + 0.5 * value_noise3_ecef(ecef_pos, 880.0, 9.6, -3.4, -6.1, 0x4452_4134);
        let env0 = (env0_broad * 0.62 + env0_meso * 0.38).clamp(0.0, 1.0);
        let amp0 = (6.5 + 11.5 * env0) * flat_draa * lod0;
        disp += w0 * amp0;
    }

    // Large-scale meandering + crescentic domain warps so mega-dune crests sweep
    // in natural interlocking S-curves and scalloped crescents without wrap seams.
    if lod1 > 1e-4 {
        let warp_slow_1 = value_noise3_ecef(ecef_pos, 1050.0, 0.0, 0.0, 0.0, 0x4455_4e45);
        let warp_mid_1 = value_noise3_ecef(ecef_pos, 420.0, 7.3, -4.1, 11.7, 0x4552_4731);
        let warp_crescent = value_noise3_ecef(ecef_pos, 240.0, -5.2, 8.6, -3.4, 0x4552_4734);
        let phase_warp_1 = f64::from(warp_slow_1 * 1.38 + warp_mid_1 * 0.34 + warp_crescent * 0.11);

        // Primary mega-dune carrier: λ₁ ≈ 240–256 m across 0°–40° latitude, oblique
        // ~28° wind angle, integer longitude cycle count for antimeridian continuity.
        const LAMBDA1_M: f64 = 256.0;
        const ALPHA1_RAD: f64 = 0.488_692_19; // ~28 deg
        let k1_lat = EARTH_R_M * ALPHA1_RAD.cos() / LAMBDA1_M;
        let k1_lon_cycles =
            (EARTH_R_M * ALPHA1_RAD.sin() * std::f64::consts::TAU / LAMBDA1_M).round();
        let phase1 =
            (lat_rad * k1_lat + lon_rad * (k1_lon_cycles / std::f64::consts::TAU) + phase_warp_1)
                .rem_euclid(1.0) as f32;
        let w1 = dune_ridge_profile(phase1);
        // Multi-scale crest height modulation so ridges naturally swell to towering
        // summits and taper through low saddles instead of uniform parallel ribbons.
        let env_broad = 0.5 + 0.5 * value_noise3_ecef(ecef_pos, 920.0, -3.7, 9.2, 0.0, 0x444e_4531);
        let env_saddle =
            0.5 + 0.5 * value_noise3_ecef(ecef_pos, 380.0, 6.1, -2.8, 4.5, 0x444e_4535);
        let env1 = (env_broad * 0.62 + env_saddle * 0.38).clamp(0.0, 1.0);
        let amp1 = 3.2 + 7.4 * env1; // ±3.2..10.6 m
        disp += w1 * amp1 * lod1;

        // Localized star/barchanoid cross-arm spurs: λ₂ ≈ 128–136 m (~60° cross
        // angle), gated by broad noise so organic Y-junctions and star arms branch
        // off summits without creating a uniform waffle grid.
        let lod2 = 1.0 - smoothstep(8.0, 20.0, spacing_m);
        if lod2 > 1e-4 {
            let spur_patch = smoothstep(
                -0.08,
                0.68,
                value_noise3_ecef(ecef_pos, 560.0, 4.9, -7.1, 2.3, 0x444e_4532),
            );
            if spur_patch > 1e-4 {
                let warp_slow_2 = value_noise3_ecef(ecef_pos, 820.0, 13.1, -8.9, 5.3, 0x4552_4732);
                let warp_mid_2 = value_noise3_ecef(ecef_pos, 340.0, -6.4, 12.2, -9.1, 0x4552_4733);
                let phase_warp_2 = f64::from(warp_slow_2 * 0.98 + warp_mid_2 * 0.26 + w1 * 0.16);
                const LAMBDA2_M: f64 = 136.0;
                const ALPHA2_RAD: f64 = -0.558_505_36; // ~-32 deg (~60 deg cross angle)
                let k2_lat = EARTH_R_M * ALPHA2_RAD.cos() / LAMBDA2_M;
                let k2_lon_cycles =
                    (EARTH_R_M * ALPHA2_RAD.sin() * std::f64::consts::TAU / LAMBDA2_M).round();
                let phase2 = (lat_rad * k2_lat
                    + lon_rad * (k2_lon_cycles / std::f64::consts::TAU)
                    + phase_warp_2)
                    .rem_euclid(1.0) as f32;
                let w2 = dune_ridge_profile(phase2);
                let crest_affinity = 0.18 + 0.82 * smoothstep(-0.25, 0.85, w1);
                let amp2 = amp1 * 0.36 * spur_patch;
                disp += w2 * amp2 * crest_affinity * lod2;
            }
        }
    }

    let max_amp = 12.0 + 10.0 * flat_draa;
    (disp * mask).clamp(-max_amp, max_amp)
}

#[inline]
fn fall_line_noise_ecef(
    ecef_pos: DVec3,
    up: DVec3,
    downhill: DVec3,
    elev_m: f32,
    cell_m: f32,
    salt: u32,
) -> f32 {
    const PHASE_M: f32 = 128.0;
    let t = (elev_m / PHASE_M).rem_euclid(1.0);
    let a = f64::from(t * PHASE_M);
    let b = f64::from((t + 0.5).rem_euclid(1.0) * PHASE_M);
    let wa = 1.0 - (2.0 * t - 1.0).abs();
    let pa = ecef_pos - up * a + downhill * a;
    let pb = ecef_pos - up * b + downhill * b;
    let cell = f64::from(cell_m);
    let na = value_noise3_ecef(pa, cell, 0.0, 0.0, 0.0, salt);
    let nb = value_noise3_ecef(pb, cell, 0.0, 0.0, 0.0, salt ^ 0x5bd1_e995);
    let norm = (wa * wa + (1.0 - wa) * (1.0 - wa)).sqrt().max(1e-4);
    (na * wa + nb * (1.0 - wa)) / norm
}

/// Pure-ECEF shallow riverbed braiding depth offset in `[-0.38, +0.38] m`
/// for inland rivers with optical depth `< 2.2 m`.
pub(crate) fn riverbed_braid_offset_m(ecef_pos: DVec3) -> f32 {
    let broad = value_noise3_ecef(ecef_pos, 24.0, 0.0, 0.0, 0.0, 0x2b7e_1516);
    let fine = value_noise3_ecef(ecef_pos, 8.5, 11.3, -5.7, 17.1, 0x243f_6a88);
    ((broad * 0.68 + fine * 0.32) * 0.38).clamp(-0.38, 0.38)
}

/// Evaluates all four crack-free micro-hydrology & geomorphology synthesizers
/// (eroded mountain gullies/couloirs, cliff-base scree/talus aprons, rocky
/// coastal sea-cliffs/headlands, and emergent riparian gravel/cobble bars)
/// combined with base cliff relief under a strict deterministic protection mask.
pub(crate) fn geomorph_sample(input: GeomorphInput) -> GeomorphSample {
    let protect = input.protect_mask.clamp(0.0, 1.0);
    let erg_protect = input.erg_protect_mask.clamp(0.0, 1.0).min(protect);
    if protect <= 1e-4
        || input.spacing_m >= 48.0
        || !input.elev_m.is_finite()
        || input.elev_m <= 0.5
    {
        return GeomorphSample::default();
    }

    let macro_lod = 1.0 - smoothstep(18.0, 46.0, input.spacing_m);
    let mid_lod = 1.0 - smoothstep(4.5, 14.0, input.spacing_m);
    let erg_strength = input.erg_dune_strength.clamp(0.0, 1.0);
    let erg_eff = if input.elev_m > 8.0 && input.raw_slope_tan < 0.85 {
        erg_strength
            * smoothstep(8.0, 22.0, input.elev_m)
            * (1.0 - smoothstep(0.62, 0.85, input.raw_slope_tan))
    } else {
        0.0
    };
    let rock_suppress = 1.0 - smoothstep(0.15, 0.55, erg_eff);

    // 0. Existing steep cliff relief (jointed slabs, alpine arêtes, canyon benches),
    //    suppressed on active sandy erg dunes.
    let base_cliff = if rock_suppress > 1e-4 {
        displacement_m(
            input.ecef_pos,
            input.raw_slope_tan,
            input.elev_m,
            input.spacing_m,
        ) * rock_suppress
    } else {
        0.0
    };

    // 1. Eroded hillside & mountain gullies / couloirs: multi-scale altitude-blended
    //    fall-line noise at 96 m + 34 m + 20 m carves V-shaped erosional chutes and
    //    sharper intervening ridge spurs on coastal hills and mountain flanks
    //    (`slope_tan > 0.28`, `elev_m > 18 m`), suppressed on active sandy ergs.
    let mut disp_gully = 0.0f32;
    let mut gully = 0.0f32;
    if input.raw_slope_tan > 0.28 && input.elev_m > 18.0 && macro_lod > 1e-4 && rock_suppress > 1e-4
    {
        let gully_gate = smoothstep(0.28, 0.56, input.raw_slope_tan)
            * smoothstep(18.0, 95.0, input.elev_m)
            * macro_lod
            * rock_suppress;
        let f96 = fall_line_noise_ecef(
            input.ecef_pos,
            input.up,
            input.downhill,
            input.elev_m,
            96.0,
            0x3141_5926,
        );
        let (f34, f20) = if mid_lod > 1e-4 {
            (
                fall_line_noise_ecef(
                    input.ecef_pos,
                    input.up,
                    input.downhill,
                    input.elev_m,
                    34.0,
                    0x2718_2818,
                ) * mid_lod,
                fall_line_noise_ecef(
                    input.ecef_pos,
                    input.up,
                    input.downhill,
                    input.elev_m,
                    20.0,
                    0x1618_0339,
                ) * mid_lod,
            )
        } else {
            (0.0, 0.0)
        };
        let flow = (f96 * 0.62 + f34 * 0.26 + f20 * 0.12).clamp(-1.0, 1.0);
        let v_chute = (1.0 - smoothstep(0.0, 0.34, flow.abs())).powf(1.75);
        let spur_rib = smoothstep(0.26, 0.74, flow.abs()).powf(1.2);
        let high_boost = 1.0 + 0.32 * smoothstep(140.0, 520.0, input.elev_m);
        disp_gully = (-2.7 * v_chute + 1.3 * spur_rib) * high_boost * gully_gate;
        gully = (v_chute * gully_gate).clamp(0.0, 1.0);
    }

    // 2. Cliff-base scree & talus apron fans: positive discrete 5-pt Laplacian
    //    below steep uphill cliffs deposits lobate conical talus fans that
    //    naturally bury and fill underlying erosional gullies (suppressed on ergs).
    let mut disp_talus = 0.0f32;
    let mut talus = 0.0f32;
    if input.uphill_steep_tan > 0.48
        && input.laplacian_m > 0.0
        && input.elev_m > 20.0
        && macro_lod > 1e-4
        && rock_suppress > 1e-4
    {
        let concavity = smoothstep(0.03, 0.22, input.laplacian_m / input.spacing_m.max(1.0));
        let uphill_cliff = smoothstep(0.48, 0.92, input.uphill_steep_tan);
        let repose = smoothstep(0.14, 0.28, input.raw_slope_tan)
            * (1.0 - smoothstep(0.58, 0.88, input.raw_slope_tan));
        let talus_mask = (concavity
            * uphill_cliff
            * repose
            * smoothstep(20.0, 120.0, input.elev_m)
            * macro_lod
            * rock_suppress)
            .clamp(0.0, 1.0);
        if talus_mask > 1e-4 {
            let fan_n = 0.55
                + 0.45 * value_noise3_ecef(input.ecef_pos, 58.0, 0.0, 0.0, 0.0, 0x7a10_5fa0).abs();
            disp_talus = 2.6 * talus_mask * fan_n;
            talus = talus_mask;
            disp_gully *= 1.0 - 0.85 * talus_mask;
        }
    }

    // 3. Rocky coastal sea-cliffs & headlands: wave-cut basal notch + jagged
    //    fractured headland buttresses where steep terrain rises directly above
    //    the coast (`elev > 2.5 m`, `slope_tan >= 0.36`; strictly 0 at shoreline).
    let mut disp_coast = 0.0f32;
    let mut coastal_cliff = 0.0f32;
    if input.min_5x5_m <= 6.0
        && (2.5..=260.0).contains(&input.elev_m)
        && input.raw_slope_tan >= 0.36
        && macro_lod > 1e-4
    {
        let coast_near = 1.0 - smoothstep(1.0, 6.0, input.min_5x5_m);
        let coast_elev =
            smoothstep(2.5, 6.0, input.elev_m) * (1.0 - smoothstep(180.0, 260.0, input.elev_m));
        let coast_slope = smoothstep(0.36, 0.74, input.raw_slope_tan);
        let coast_gate = (coast_near * coast_elev * coast_slope * macro_lod).clamp(0.0, 1.0);
        if coast_gate > 1e-4 {
            let notch = smoothstep(2.6, 4.2, input.elev_m)
                * (1.0 - smoothstep(4.8, 9.5, input.elev_m))
                * (-2.2);
            let (col_macro, edge_macro) =
                block_field_ecef(input.ecef_pos, 22.0, 0.0, 0.0, 0.0, 0x0c0a_5711, 0.14);
            let seam_macro = (1.0 - smoothstep(0.0, 0.14, edge_macro)) * 0.46;
            let col_fine = if mid_lod > 1e-4 {
                value_noise3_ecef(input.ecef_pos, 10.0, 0.0, 0.0, 0.0, 0x0c0a_5712) * 0.85 * mid_lod
            } else {
                0.0
            };
            let buttress = ((col_macro * 2.5 - seam_macro * 1.4) + col_fine).clamp(-3.4, 3.4);
            disp_coast = (notch + buttress).clamp(-3.4, 3.4) * coast_gate;
            coastal_cliff = coast_gate;
        }
    }

    // 4. Emergent riparian gravel/cobble bars beside low-gradient riverbanks.
    let mut disp_gravel = 0.0f32;
    let mut gravel_bar = 0.0f32;
    if (2.5..=26.0).contains(&input.river_dist_m)
        && input.raw_slope_tan < 0.14
        && input.elev_m > 0.5
    {
        let bar_lod = 1.0 - smoothstep(10.0, 28.0, input.spacing_m);
        if bar_lod > 1e-4 {
            let bar_dist = smoothstep(2.5, 5.5, input.river_dist_m)
                * (1.0 - smoothstep(14.0, 26.0, input.river_dist_m));
            let bar_slope = 1.0 - smoothstep(0.06, 0.14, input.raw_slope_tan);
            let bar_patch = smoothstep(
                -0.15,
                0.45,
                value_noise3_ecef(input.ecef_pos, 18.0, 0.0, 0.0, 0.0, 0x62a7_e1ba),
            );
            gravel_bar = (bar_dist * bar_slope * bar_lod * bar_patch).clamp(0.0, 1.0);
            if gravel_bar > 1e-4 {
                let cobble = value_noise3_ecef(input.ecef_pos, 7.5, 0.0, 0.0, 0.0, 0x62a7_e1bb);
                disp_gravel = ((0.24 + 0.18 * cobble) * gravel_bar).clamp(-0.42, 0.42);
            }
        }
    }

    // 5. Crack-free aerodynamic sinuous erg sand dunes, feathered gently around
    //    roads, buildings, and water via `erg_protect`.
    let disp_dune = if erg_protect > 1e-4 {
        erg_dune_displacement_m(
            input.ecef_pos,
            input.elev_m,
            input.raw_slope_tan,
            input.spacing_m,
            erg_strength,
        )
    } else {
        0.0
    };

    let non_dune = ((base_cliff + disp_gully + disp_talus + disp_coast + disp_gravel) * protect)
        .clamp(-10.0, 10.0);
    let total_disp = (non_dune + disp_dune * erg_protect).clamp(-22.0, 22.0);

    GeomorphSample {
        disp_m: total_disp,
        gully: gully * protect,
        talus: talus * protect,
        coastal_cliff: coastal_cliff * protect,
        gravel_bar: gravel_bar * protect,
        erg_dune: erg_eff * protect,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::ellipsoid;

    #[test]
    fn displacement_is_zero_on_gentle_lowland_or_coarse_cells_and_bounded() {
        let matterhorn =
            ellipsoid::geodetic_to_ecef(45.9763_f64.to_radians(), 7.6586_f64.to_radians(), 3800.0);
        assert_eq!(displacement_m(matterhorn, 0.35, 3800.0, 8.0), 0.0);
        assert_eq!(displacement_m(matterhorn, 1.2, 5.0, 8.0), 0.0);
        assert_eq!(displacement_m(matterhorn, 1.2, 3800.0, 52.0), 0.0);
        for k in 0..64 {
            let p = matterhorn + DVec3::new(k as f64 * 17.3, k as f64 * -11.7, k as f64 * 23.1);
            let d = displacement_m(p, 1.8, 3800.0, 4.0);
            assert!(d.is_finite() && (-11.0..=11.0).contains(&d));
        }
    }

    #[test]
    fn alpine_arete_and_warm_dry_canyon_benches_activate_in_their_biomes() {
        let matterhorn =
            ellipsoid::geodetic_to_ecef(45.9763_f64.to_radians(), 7.6586_f64.to_radians(), 3600.0);
        let grand_canyon = ellipsoid::geodetic_to_ecef(
            36.1069_f64.to_radians(),
            (-112.1129_f64).to_radians(),
            1650.0,
        );
        assert!(warm_dry_canyon_factor(grand_canyon) > 0.35);
        assert!(warm_dry_canyon_factor(matterhorn) < 0.10);

        // Verify alpine ridge term produces meaningful relief variation across a crest.
        let mut alpine_min = f32::MAX;
        let mut alpine_max = f32::MIN;
        for step in 0..48 {
            let p = matterhorn + DVec3::new(step as f64 * 11.0, step as f64 * 7.0, 0.0);
            let d = displacement_m(p, 1.15, 3400.0, 8.0);
            alpine_min = alpine_min.min(d);
            alpine_max = alpine_max.max(d);
        }
        assert!(alpine_max - alpine_min > 3.5);

        // Verify sedimentary bench stepping creates distinct vertical ledge strata.
        let mut canyon_min = f32::MAX;
        let mut canyon_max = f32::MIN;
        for step in 0..28 {
            let elev = 1400.0 + step as f32 * 2.0;
            let d = displacement_m(grand_canyon, 1.15, elev, 6.0);
            canyon_min = canyon_min.min(d);
            canyon_max = canyon_max.max(d);
        }
        assert!(canyon_max - canyon_min > 2.5);
    }

    #[test]
    fn geomorph_protection_mask_and_synthesizers_are_bounded_and_seam_identical() {
        let alps =
            ellipsoid::geodetic_to_ecef(45.9763_f64.to_radians(), 7.6586_f64.to_radians(), 2400.0);
        let up = ellipsoid::geodetic_normal(alps);
        let downhill = up.cross(DVec3::Z).normalize();

        // Protection mask = 0.0 (roads/buildings/water/landmarks) zeroes all outputs.
        let protected = geomorph_sample(GeomorphInput {
            ecef_pos: alps,
            up,
            downhill,
            raw_slope_tan: 0.9,
            elev_m: 2400.0,
            spacing_m: 6.0,
            laplacian_m: 1.5,
            uphill_steep_tan: 1.1,
            min_5x5_m: 2380.0,
            river_dist_m: 8.0,
            protect_mask: 0.0,
            erg_protect_mask: 0.0,
            erg_dune_strength: 1.0,
        });
        assert_eq!(protected.disp_m, 0.0);
        assert_eq!(protected.gully, 0.0);
        assert_eq!(protected.talus, 0.0);
        assert_eq!(protected.coastal_cliff, 0.0);
        assert_eq!(protected.gravel_bar, 0.0);
        assert_eq!(protected.erg_dune, 0.0);

        // Coarse spacing >= 46 m returns zero for non-erg geomorphology.
        let coarse = geomorph_sample(GeomorphInput {
            ecef_pos: alps,
            up,
            downhill,
            raw_slope_tan: 0.9,
            elev_m: 2400.0,
            spacing_m: 46.0,
            laplacian_m: 1.5,
            uphill_steep_tan: 1.1,
            min_5x5_m: 2380.0,
            river_dist_m: f32::INFINITY,
            protect_mask: 1.0,
            erg_protect_mask: 1.0,
            erg_dune_strength: 0.0,
        });
        assert_eq!(coarse.disp_m, 0.0);

        // 1. Mountain gullies activate on high sloped walls & are bit-identical across calls.
        let mut max_gully = 0.0f32;
        for step in 0..48 {
            let p = alps + downhill.cross(up) * (step as f64 * 9.0);
            let input = GeomorphInput {
                ecef_pos: p,
                up,
                downhill,
                raw_slope_tan: 0.65,
                elev_m: 2400.0,
                spacing_m: 6.0,
                laplacian_m: 0.0,
                uphill_steep_tan: 0.65,
                min_5x5_m: 2350.0,
                river_dist_m: f32::INFINITY,
                protect_mask: 1.0,
                erg_protect_mask: 1.0,
                erg_dune_strength: 0.0,
            };
            let a = geomorph_sample(input);
            let b = geomorph_sample(input);
            assert_eq!(a.disp_m.to_bits(), b.disp_m.to_bits());
            assert!((-11.0..=11.0).contains(&a.disp_m));
            max_gully = max_gully.max(a.gully);
        }
        assert!(max_gully > 0.35, "gullies must activate: {max_gully}");

        // 2. Cliff-base talus fan activates on concave foot-of-cliff slopes.
        let talus = geomorph_sample(GeomorphInput {
            ecef_pos: alps,
            up,
            downhill,
            raw_slope_tan: 0.38,
            elev_m: 1800.0,
            spacing_m: 6.0,
            laplacian_m: 1.6,
            uphill_steep_tan: 1.05,
            min_5x5_m: 1750.0,
            river_dist_m: f32::INFINITY,
            protect_mask: 1.0,
            erg_protect_mask: 1.0,
            erg_dune_strength: 0.0,
        });
        assert!(talus.talus > 0.5 && talus.disp_m > 0.5);

        // 3. Rocky coastal sea-cliff activates where min_5x5 <= 2.5 and steep.
        let coast =
            ellipsoid::geodetic_to_ecef(51.12_f64.to_radians(), 1.32_f64.to_radians(), 18.0);
        let coast_s = geomorph_sample(GeomorphInput {
            ecef_pos: coast,
            up: ellipsoid::geodetic_normal(coast),
            downhill,
            raw_slope_tan: 0.85,
            elev_m: 18.0,
            spacing_m: 6.0,
            laplacian_m: 0.0,
            uphill_steep_tan: 0.85,
            min_5x5_m: 0.0,
            river_dist_m: f32::INFINITY,
            protect_mask: 1.0,
            erg_protect_mask: 1.0,
            erg_dune_strength: 0.0,
        });
        assert!(coast_s.coastal_cliff > 0.5);

        // 4. Emergent riparian gravel bar activates in [2.5, 26 m] on low slope.
        let mut max_bar = 0.0f32;
        for step in 0..32 {
            let p = coast + DVec3::new(step as f64 * 5.0, 0.0, step as f64 * 3.0);
            let s = geomorph_sample(GeomorphInput {
                ecef_pos: p,
                up: ellipsoid::geodetic_normal(p),
                downhill: DVec3::ZERO,
                raw_slope_tan: 0.04,
                elev_m: 12.0,
                spacing_m: 4.0,
                laplacian_m: 0.0,
                uphill_steep_tan: 0.04,
                min_5x5_m: 10.0,
                river_dist_m: 9.0,
                protect_mask: 1.0,
                erg_protect_mask: 1.0,
                erg_dune_strength: 0.0,
            });
            max_bar = max_bar.max(s.gravel_bar);
            assert!(s.disp_m.abs() <= 0.45);
        }
        assert!(max_bar > 0.3, "gravel bar must activate: {max_bar}");

        // 5. Submerged riverbed braiding offset is bounded to [-0.38, +0.38].
        for step in 0..32 {
            let off = riverbed_braid_offset_m(coast + DVec3::new(step as f64 * 7.0, 0.0, 0.0));
            assert!((-0.38..=0.38).contains(&off));
        }

        // 6. Coastal headlands (elev 6..400 m, slope >= 0.36) and coastal hillside
        //    gullies activate with jagged relief, while shoreline (<= 2.5 m) and
        //    gentle ground (< 0.28) remain strictly zero.
        let big_sur =
            ellipsoid::geodetic_to_ecef(36.37_f64.to_radians(), (-121.90_f64).to_radians(), 120.0);
        let big_sur_up = ellipsoid::geodetic_normal(big_sur);
        let big_sur_down = big_sur_up.cross(DVec3::Z).normalize();
        let shore = geomorph_sample(GeomorphInput {
            ecef_pos: big_sur,
            up: big_sur_up,
            downhill: big_sur_down,
            raw_slope_tan: 0.90,
            elev_m: 2.5,
            spacing_m: 6.0,
            laplacian_m: 0.0,
            uphill_steep_tan: 0.90,
            min_5x5_m: 0.0,
            river_dist_m: f32::INFINITY,
            protect_mask: 1.0,
            erg_protect_mask: 1.0,
            erg_dune_strength: 0.0,
        });
        assert_eq!(shore.disp_m, 0.0);
        assert_eq!(shore.coastal_cliff, 0.0);
        let gentle = geomorph_sample(GeomorphInput {
            ecef_pos: big_sur,
            up: big_sur_up,
            downhill: big_sur_down,
            raw_slope_tan: 0.24,
            elev_m: 120.0,
            spacing_m: 6.0,
            laplacian_m: 0.0,
            uphill_steep_tan: 0.24,
            min_5x5_m: 80.0,
            river_dist_m: f32::INFINITY,
            protect_mask: 1.0,
            erg_protect_mask: 1.0,
            erg_dune_strength: 0.0,
        });
        assert_eq!(gentle.disp_m, 0.0);
        assert_eq!(gentle.gully, 0.0);

        let mut headland_min = f32::MAX;
        let mut headland_max = f32::MIN;
        let mut coast_gully = 0.0f32;
        for step in 0..48 {
            let p = big_sur + big_sur_down.cross(big_sur_up) * (step as f64 * 8.0);
            let s = geomorph_sample(GeomorphInput {
                ecef_pos: p,
                up: big_sur_up,
                downhill: big_sur_down,
                raw_slope_tan: 0.56,
                elev_m: 120.0,
                spacing_m: 6.0,
                laplacian_m: 0.0,
                uphill_steep_tan: 0.56,
                min_5x5_m: 60.0,
                river_dist_m: f32::INFINITY,
                protect_mask: 1.0,
                erg_protect_mask: 1.0,
                erg_dune_strength: 0.0,
            });
            headland_min = headland_min.min(s.disp_m);
            headland_max = headland_max.max(s.disp_m);
            coast_gully = coast_gully.max(s.gully);
        }
        assert!(
            headland_max - headland_min > 2.0,
            "coastal headland must show crisp fractured relief: min={headland_min} max={headland_max}"
        );
        assert!(
            coast_gully > 0.30,
            "coastal hillsides must carve erosion gullies: max={coast_gully}"
        );
    }

    #[test]
    fn aerodynamic_erg_dunes_are_asymmetric_bounded_seam_identical_and_gated() {
        // 1. Erg strength activates strongly in major sand seas and stays zero in
        //    rocky canyon deserts, lowlands <= 8 m, and steep bedrock >= 0.68.
        let erg_chebbi =
            ellipsoid::geodetic_to_ecef(31.16_f64.to_radians(), (-3.97_f64).to_radians(), 720.0);
        let namib =
            ellipsoid::geodetic_to_ecef((-24.736_f64).to_radians(), 15.294_f64.to_radians(), 650.0);
        let rub_al_khali =
            ellipsoid::geodetic_to_ecef(20.5_f64.to_radians(), 50.5_f64.to_radians(), 240.0);
        let white_sands =
            ellipsoid::geodetic_to_ecef(32.78_f64.to_radians(), (-106.33_f64).to_radians(), 1200.0);
        let monument_valley =
            ellipsoid::geodetic_to_ecef(36.99_f64.to_radians(), (-110.10_f64).to_radians(), 1600.0);
        let wadi_rum =
            ellipsoid::geodetic_to_ecef(29.58_f64.to_radians(), 35.42_f64.to_radians(), 950.0);

        for (name, p, elev) in [
            ("Erg Chebbi", erg_chebbi, 720.0),
            ("Namib", namib, 650.0),
            ("Rub' al Khali", rub_al_khali, 240.0),
            ("White Sands", white_sands, 1200.0),
        ] {
            let s = erg_dune_region_strength(p, elev, 0.12, 0.0);
            assert!(s > 0.75, "{name} must have strong erg strength: {s}");
        }
        assert_eq!(
            erg_dune_region_strength(monument_valley, 1600.0, 0.05, 0.0),
            0.0
        );
        assert_eq!(erg_dune_region_strength(wadi_rum, 950.0, 0.05, 0.0), 0.0);
        assert_eq!(erg_dune_region_strength(erg_chebbi, 8.0, 0.10, 0.0), 0.0);
        assert_eq!(erg_dune_region_strength(erg_chebbi, 720.0, 0.85, 0.0), 0.0);

        // 2. Asymmetric dune ridge profile is C1 continuous with steeper leeward slip
        //    face than windward stoss ramp.
        let mut max_stoss_slope = 0.0f32;
        let mut max_lee_slope = 0.0f32;
        let mut max_jump = 0.0f32;
        let steps = 1000;
        for i in 0..steps {
            let p0 = i as f32 / steps as f32;
            let p1 = (i + 1) as f32 / steps as f32;
            let d = (dune_ridge_profile(p1) - dune_ridge_profile(p0)).abs();
            max_jump = max_jump.max(d);
            let slope = d * steps as f32;
            if p0 < 0.72 {
                max_stoss_slope = max_stoss_slope.max(slope);
            } else {
                max_lee_slope = max_lee_slope.max(slope);
            }
        }
        assert!(
            max_jump < 0.02,
            "dune profile must be continuous: {max_jump}"
        );
        assert!(
            max_lee_slope > max_stoss_slope * 2.0,
            "leeward slip face must be noticeably steeper than windward stoss: lee={max_lee_slope} stoss={max_stoss_slope}"
        );

        // 3. Band-limited LOD scaling, strict [-12, +12] m bounds, bit-exactness,
        //    and suppression of rock gullies / cliff blocks inside ergs.
        let up = ellipsoid::geodetic_normal(erg_chebbi);
        let east = DVec3::Z.cross(up).normalize();
        let north = up.cross(east).normalize();
        let mut min_d = f32::MAX;
        let mut max_d = f32::MIN;
        let mut max_step_slope = 0.0f32;
        let mut prev: Option<f32> = None;
        for step in 0..160 {
            let p = erg_chebbi + (east * 0.5 + north * 0.866) * (step as f64 * 4.0);
            let s_erg = erg_dune_region_strength(p, 720.0, 0.36, 0.0);
            let input = GeomorphInput {
                ecef_pos: p,
                up: ellipsoid::geodetic_normal(p),
                downhill: east,
                raw_slope_tan: 0.36,
                elev_m: 720.0,
                spacing_m: 4.0,
                laplacian_m: 0.8,
                uphill_steep_tan: 0.55,
                min_5x5_m: 690.0,
                river_dist_m: f32::INFINITY,
                protect_mask: 1.0,
                erg_protect_mask: 1.0,
                erg_dune_strength: s_erg,
            };
            let a = geomorph_sample(input);
            let b = geomorph_sample(input);
            assert_eq!(a.disp_m.to_bits(), b.disp_m.to_bits());
            assert!((-12.0..=12.0).contains(&a.disp_m));
            assert_eq!(a.gully, 0.0, "erg dunes must suppress rock gullies");
            assert_eq!(a.talus, 0.0, "erg dunes must suppress grey scree talus");
            min_d = min_d.min(a.disp_m);
            max_d = max_d.max(a.disp_m);
            if let Some(p_d) = prev {
                max_step_slope = max_step_slope.max((a.disp_m - p_d).abs() / 4.0);
            }
            prev = Some(a.disp_m);
        }
        assert!(
            max_d - min_d > 12.0,
            "mega-dunes must build sweeping ridge relief: {min_d}..{max_d}"
        );
        assert!(
            max_step_slope < 0.72,
            "dune slope must stay cleanly bounded below angle of repose: {max_step_slope}"
        );
        // Coarse fade-out at spacing >= 145 m returns strictly 0 while L12 (~62 m)
        // retains real 3D draa megadune relief for mid-altitude desert views.
        assert_eq!(
            erg_dune_displacement_m(erg_chebbi, 720.0, 0.10, 145.0, 1.0),
            0.0
        );
        // Unmapped hyper-arid Sahara interior (e.g. Chad/Niger, outside curated
        // erg ellipses) synthesizes sweeping towering draa megadunes on flat DEM
        // plains while staying cleanly below dry sand's angle of repose.
        let sahara_interior =
            ellipsoid::geodetic_to_ecef(19.7858_f64.to_radians(), 16.9980_f64.to_radians(), 650.0);
        let s_interior = erg_dune_region_strength(sahara_interior, 650.0, 0.02, 0.0);
        assert!(
            s_interior > 0.35,
            "hyper-arid Sahara interior must activate generalized erg dunes: {s_interior}"
        );
        let s_up = ellipsoid::geodetic_normal(sahara_interior);
        let s_east = DVec3::Z.cross(s_up).normalize();
        let s_north = s_up.cross(s_east).normalize();
        let mut s_min = f32::MAX;
        let mut s_max = f32::MIN;
        let mut s_max_slope = 0.0f32;
        let mut s_prev: Option<f32> = None;
        for step in 0..240 {
            let p = sahara_interior + (s_east * 0.4 + s_north * 0.9165) * (step as f64 * 6.0);
            let s = erg_dune_region_strength(p, 650.0, 0.01, 0.0);
            let d = erg_dune_displacement_m(p, 650.0, 0.01, 6.0, s);
            assert!((-22.0..=22.0).contains(&d));
            s_min = s_min.min(d);
            s_max = s_max.max(d);
            if let Some(pd) = s_prev {
                s_max_slope = s_max_slope.max((d - pd).abs() / 6.0);
            }
            s_prev = Some(d);
        }
        assert!(
            s_max - s_min > 22.0,
            "flat hyper-arid Sahara interior must build tall draa megadunes: {s_min}..{s_max}"
        );
        assert!(
            s_max_slope < 0.72,
            "flat-plain draa megadunes must stay below angle of repose: {s_max_slope}"
        );
    }

    #[test]
    fn white_sands_has_no_ecef_wrap_seam_and_protects_steep_lidar_slip_faces() {
        // White Sands plane x = -23 * 65_536.0 m previously snapped dune height by >13 m.
        let ws = ellipsoid::geodetic_to_ecef(
            32.7918_f64.to_radians(),
            (-106.3075_f64).to_radians(),
            1205.0,
        );
        let plane_x = -23.0 * 65_536.0;
        let left = DVec3::new(plane_x - 2.0, ws.y, ws.z);
        let right = DVec3::new(plane_x + 2.0, ws.y, ws.z);
        let sl = erg_dune_region_strength(left, 1205.0, 0.15, 1.0);
        let sr = erg_dune_region_strength(right, 1205.0, 0.15, 1.0);
        let dl = erg_dune_displacement_m(left, 1205.0, 0.15, 4.0, sl);
        let dr = erg_dune_displacement_m(right, 1205.0, 0.15, 4.0, sr);
        assert!(
            (dr - dl).abs() < 1.2,
            "ECEF 65536 m plane must be continuous with zero cliff jump: dl={dl} dr={dr}"
        );

        // Real 4 m LiDAR gypsum slip faces (raw_slope_tan ~0.58) must stay damped
        // and keep suppressing rock cliffs / dark gullies instead of punching pits.
        let s_steep = erg_dune_region_strength(ws, 1205.0, 0.58, 1.0);
        assert!(
            s_steep > 0.75,
            "gypsum slip face must remain classified inside active erg: {s_steep}"
        );
        let sample = geomorph_sample(GeomorphInput {
            ecef_pos: ws,
            up: ellipsoid::geodetic_normal(ws),
            downhill: DVec3::X,
            raw_slope_tan: 0.58,
            elev_m: 1205.0,
            spacing_m: 4.0,
            laplacian_m: 0.4,
            uphill_steep_tan: 0.62,
            min_5x5_m: 1195.0,
            river_dist_m: f32::INFINITY,
            protect_mask: 1.0,
            erg_protect_mask: 1.0,
            erg_dune_strength: s_steep,
        });
        assert_eq!(sample.gully, 0.0, "gypsum slip face must not carve gullies");
        assert_eq!(
            sample.talus, 0.0,
            "gypsum slip face must not add grey talus"
        );
        assert!(
            sample.disp_m.abs() < 2.2,
            "gypsum LiDAR slip face displacement must stay gentle: {}",
            sample.disp_m
        );
    }
}

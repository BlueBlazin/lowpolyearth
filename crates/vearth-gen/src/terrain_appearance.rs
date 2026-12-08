//! Shared-corner source appearance independent of a cell's column ownership.

use crate::{
    Col, N, SAMPLE_ZOOM_FACTOR, Sources, TerrainCornerShading, art_direction, cliff_relief,
    climate_at, ground_appearance_at, material, natural_cover_exposure, terrain_appearance,
    terrain_appearance_with_exposure, terrain_pigment, tier0,
};
use vearth_core::{ellipsoid::MEAN_RADIUS, frame::ChunkFrame};
use vearth_data::settlement::{SettlementAtlas, SettlementClass};
use vearth_data::vectors::FeaturePack;

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn blend_tint(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|c| {
        let va = f32::from(a[c]);
        let vb = f32::from(b[c]);
        (va + (vb - va) * t).round().clamp(0.0, 255.0) as u8
    })
}

#[inline]
fn scale_tint(a: [u8; 3], scale: f32) -> [u8; 3] {
    std::array::from_fn(|c| (f32::from(a[c]) * scale).round().clamp(0.0, 255.0) as u8)
}

#[inline]
fn ecef_hash3(i: i32, j: i32, k: i32, salt: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x27d4_eb2d)
        ^ (j as u32).wrapping_mul(0x1656_67b1)
        ^ (k as u32).wrapping_mul(0x9e37_79b1)
        ^ salt;
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
    let u = h ^ (h >> 16);
    ((u >> 8) as f32 / 8_388_607.5) - 1.0
}

#[inline]
fn ecef_noise_f32(ecef_pos: glam::DVec3, cell_m: f32, salt: u32) -> f32 {
    let cell = f64::from(cell_m);
    let x = ecef_pos.x / cell;
    let y = ecef_pos.y / cell;
    let z = ecef_pos.z / cell;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = (x - f64::from(ix)) as f32;
    let fy = (y - f64::from(iy)) as f32;
    let fz = (z - f64::from(iz)) as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let c = |dx, dy, dz| ecef_hash3(ix + dx, iy + dy, iz + dz, salt);
    let x00 = c(0, 0, 0) + (c(1, 0, 0) - c(0, 0, 0)) * ux;
    let x10 = c(0, 1, 0) + (c(1, 1, 0) - c(0, 1, 0)) * ux;
    let x01 = c(0, 0, 1) + (c(1, 0, 1) - c(0, 0, 1)) * ux;
    let x11 = c(0, 1, 1) + (c(1, 1, 1) - c(0, 1, 1)) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

fn point_in_rings(point: [f32; 2], rings: &vearth_data::vectors::Rings) -> bool {
    let mut inside = false;
    for ring in rings {
        if ring.len() < 3 {
            continue;
        }
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            if (a[1] > point[1]) != (b[1] > point[1]) {
                let t = (point[1] - a[1]) / (b[1] - a[1]);
                if point[0] < a[0] + t * (b[0] - a[0]) {
                    inside = !inside;
                }
            }
        }
    }
    inside
}

#[cfg(test)]
pub(crate) fn sample(
    frame: &ChunkFrame,
    sources: &Sources,
    pack: Option<&FeaturePack>,
    corner_heights: &[f32],
    margin: usize,
) -> Box<[TerrainCornerShading; (N + 1) * (N + 1)]> {
    sample_with_geomorph(frame, sources, pack, corner_heights, margin, None, None)
}

pub(crate) fn sample_with_geomorph(
    frame: &ChunkFrame,
    sources: &Sources,
    pack: Option<&FeaturePack>,
    corner_heights: &[f32],
    margin: usize,
    geomorph: Option<&[cliff_relief::GeomorphSample; (N + 1) * (N + 1)]>,
    water_catalog: Option<&crate::water_catalog::Candidates>,
) -> Box<[TerrainCornerShading; (N + 1) * (N + 1)]> {
    assert!(
        margin >= 1,
        "terrain shading requires a source derivative halo"
    );
    let edge = N + 2 * margin + 1;
    let (lat0, lon0) = frame.column_latlon(0.5, 0.5);
    let projection = tier0::GridProj::of(frame, lat0, lon0);
    let ground_query = pack
        .filter(|_| frame.addr.cell.level >= tier0::GROUND_MIN_LEVEL)
        .map(tier0::SourceSurfaceQuery::new);
    let playas: Vec<(&vearth_data::vectors::Rings, [f32; 4])> = pack
        .filter(|_| frame.addr.cell.level >= tier0::GROUND_MIN_LEVEL)
        .map(|pack| {
            pack.water
                .iter()
                .filter(|w| w.kind == vearth_data::vectors::WaterRegionKind::Playa)
                .map(|w| {
                    let mut b = [
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        f32::NEG_INFINITY,
                    ];
                    for ring in &w.rings {
                        for &p in ring {
                            b[0] = b[0].min(p[0]);
                            b[1] = b[1].min(p[1]);
                            b[2] = b[2].max(p[0]);
                            b[3] = b[3].max(p[1]);
                        }
                    }
                    (&w.rings, b)
                })
                .collect()
        })
        .unwrap_or_default();
    let has_saline = water_catalog.is_some_and(crate::water_catalog::Candidates::has_saline);
    let normal_to_world = frame.model_matrix().inverse().transpose();
    let hint = frame.grid_scale.y * SAMPLE_ZOOM_FACTOR;
    let detail = (100.0 / frame.grid_scale.y).clamp(0.05, 1.0) as f32;
    let spacing_m = frame.grid_scale.x.max(frame.grid_scale.z);
    let geodetic_height = |x: i32, z: i32| {
        corner_heights[(z + margin as i32) as usize * edge + (x + margin as i32) as usize]
    };
    // The derivative stencil shares lattice points between adjacent corners.
    // Resolve each ellipsoid position once with the same arithmetic and reuse
    // its local height and geographic position for normals and source shading.
    let local_edge = N + 3;
    let local_samples: Vec<_> = (-1..=N as i32 + 1)
        .flat_map(|z| {
            (-1..=N as i32 + 1).map(move |x| {
                let (surface, offset) =
                    frame.column_surface(x as f64 / N as f64, z as f64 / N as f64);
                let h = geodetic_height(x, z);
                (
                    surface,
                    offset,
                    h,
                    (f64::from(h) + offset) / frame.grid_scale.y,
                )
            })
        })
        .collect();
    let local_sample =
        |x: i32, z: i32| local_samples[(z + 1) as usize * local_edge + (x + 1) as usize];
    let local_height = |x: i32, z: i32| local_sample(x, z).3;

    let imagery_month = sources.imagery.and_then(|source| source.month());
    Box::new(std::array::from_fn(|index| {
        let (x, z) = ((index % (N + 1)) as i32, (index / (N + 1)) as i32);
        let height = geodetic_height(x, z);
        // Protect coastal land corners (`height >= -0.2 m`) from phantom 70°
        // slopes, faceted crease normals, and forced cliff rock caused by coarse
        // deep ocean DEM sentinels (e.g. Mapterhorn `-30 m` sea cells). Real sea
        // cliffs (`+40 m` next to `0 m`) retain their full vertical drop.
        let coastal_neighbor_local_height = |nx: i32, nz: i32| {
            let sample = local_sample(nx, nz);
            if height >= -0.2 && sample.2 < -1.5 {
                (f64::from(height.min(0.0)) + sample.1) / frame.grid_scale.y
            } else {
                sample.3
            }
        };
        let normal = [
            (coastal_neighbor_local_height(x - 1, z) - coastal_neighbor_local_height(x + 1, z))
                * 0.5,
            1.0,
            (coastal_neighbor_local_height(x, z - 1) - coastal_neighbor_local_height(x, z + 1))
                * 0.5,
        ];
        let (mut low, mut high) = (height, height);
        let mut raw_low = height;
        for rz in z - 1..=z + 1 {
            for rx in x - 1..=x + 1 {
                let nearby = geodetic_height(rx, rz);
                raw_low = raw_low.min(nearby);
                let clamped = if height >= -0.2 && nearby < -1.5 {
                    height.min(0.0)
                } else {
                    nearby
                };
                low = low.min(clamped);
                high = high.max(clamped);
            }
        }
        let surface = local_sample(x, z).0;
        let (lat, lon) = vearth_core::ellipsoid::surface_latlon_along(surface);
        let world_normal = normal_to_world
            .transform_vector3(glam::DVec3::from_array(normal))
            .normalize();
        // Cube-face horizontal axes are skewed. Measuring inclination from
        // the transformed covector avoids orientation-dependent rock exposure.
        let slope = world_normal
            .dot(vearth_core::ellipsoid::geodetic_normal(surface))
            .clamp(-1.0, 1.0)
            .acos() as f32;
        let climate = climate_at(lat, lon, height);
        let mut col = Col {
            top: (local_height(x, z) * frame.grid_scale.y) as f32,
            sea: if height < 0.0 { 0.0 } else { f32::NEG_INFINITY },
            elev: height,
            lat_deg: lat.to_degrees(),
            lon_deg: lon.to_degrees(),
            bathymetry: 0.0,
            landscape_variation: art_direction::landscape_variation(
                lat.to_degrees(),
                lon.to_degrees(),
            ),
            slope,
            relief: high - low,
            climate,
            regional: crate::regional_landscape::resolve(lat, lon, height, climate, imagery_month),
            img: sources.imagery.and_then(|source| source.color(lat, lon)),
            img_detail: sources
                .imagery
                .and_then(|source| source.color_detail(lat, lon, hint)),
            img_hr: sources
                .imagery
                .and_then(|source| source.color_hr(lat, lon, hint)),
        };
        let (ground, cultivated, ecotone, in_playa) =
            if frame.addr.cell.level >= tier0::GROUND_MIN_LEVEL {
                ground_query
                    .as_ref()
                    .map_or((None, false, None, false), |surfaces| {
                        let delta_lon = (lon - lon0 + std::f64::consts::PI)
                            .rem_euclid(std::f64::consts::TAU)
                            - std::f64::consts::PI;
                        let point = [
                            (delta_lon * lat0.cos() * MEAN_RADIUS) as f32,
                            ((lat - lat0) * MEAN_RADIUS) as f32,
                        ];
                        let (ground, cultivated) = tier0::terrain_corner_surface(
                            surfaces,
                            &projection,
                            frame.addr.cell.level,
                            point,
                            [x, z],
                            &geodetic_height,
                        );
                        let up_ec = vearth_core::ellipsoid::geodetic_normal(surface);
                        let ecef_ec = surface + up_ec * f64::from(height);
                        let ecotone = (!cultivated && spacing_m < 44.0)
                            .then(|| surfaces.ecotone_at(point, ecef_ec, spacing_m as f32));
                        let in_playa = !cultivated
                            && !playas.is_empty()
                            && !matches!(
                                ground,
                                Some(
                                    tier0::GroundKind::Urban
                                        | tier0::GroundKind::Paved
                                        | tier0::GroundKind::RailwayArea
                                        | tier0::GroundKind::AirportArea
                                        | tier0::GroundKind::RunwayArea
                                )
                            )
                            && playas.iter().any(|(rings, b)| {
                                point[0] >= b[0]
                                    && point[0] <= b[2]
                                    && point[1] >= b[1]
                                    && point[1] <= b[3]
                                    && point_in_rings(point, rings)
                            });
                        (ground, cultivated, ecotone, in_playa)
                    })
            } else {
                (None, false, None, false)
            };
        if cultivated {
            col.regional = crate::regional_landscape::Palette::EMPTY;
        }
        let mut appearance = ground.map_or_else(
            || terrain_appearance(&col, height, 0.5, detail),
            |ground| ground_appearance_at(ground, &col, lat, lon, 0.5, detail),
        );
        if in_playa {
            appearance.material = material::SALT;
            appearance.tint = blend_tint(appearance.tint, [232, 226, 214], 0.88);
        }
        let lat_deg_f64 = lat.to_degrees();
        let lon_deg_f64 = lon.to_degrees();
        // Seamless submerged coastal beach sand (`-8..0 m`) on gentle coasts:
        // preserve explicit OSM land (e.g. reclaimed/polder Green), while keeping
        // natural shallow beds continuous in `material::SAND` (Family 0 sub 1)
        // matching the adjacent beach archetype before fading into deeper seabed.
        if !cultivated
            && !in_playa
            && detail > 0.25
            && (-8.0..0.0).contains(&height)
            && col.slope < 0.55
            && matches!(
                ground,
                None | Some(
                    tier0::GroundKind::Sand
                        | tier0::GroundKind::RegionalGrassland
                        | tier0::GroundKind::RegionalForest
                        | tier0::GroundKind::RegionalScrub
                        | tier0::GroundKind::RegionalBarren
                )
            )
        {
            let detail_w = smoothstep_f32(0.25, 0.55, detail);
            let beach_kind = crate::coastal_beach_kind(lat_deg_f64, lon_deg_f64, &col, false);
            let beach_rgb = crate::coastal_beach_tint_rgb(lat_deg_f64, lon_deg_f64, &col, false);
            let beach_u8 = beach_rgb.map(|c| c.round().clamp(0.0, 255.0) as u8);
            let deep_seabed = if beach_kind == crate::CoastalBeachKind::VolcanicBlack {
                [42u8, 46, 50]
            } else {
                [58u8, 68, 74]
            };
            let deep_t = smoothstep_f32(-4.2, -8.0, height);
            let sub_tint = blend_tint(beach_u8, deep_seabed, deep_t);
            appearance.tint = blend_tint(appearance.tint, sub_tint, detail_w);
            if height >= -6.0 {
                appearance.material = material::SAND;
            } else {
                appearance.material = material::SEABED;
            }
        }
        // Regional coastal beach & elevated barrier-dune appearance:
        // preserves white silica/coral, golden quartz, Goa amber-gold, volcanic
        // black basalt, and temperate pebble/shingle without pulling every beach
        // toward one static beige.
        if !cultivated
            && !in_playa
            && detail > 0.25
            && height >= 0.0
            && matches!(appearance.material, material::SAND | material::SOIL)
            && ground != Some(tier0::GroundKind::Farmyard)
            && crate::is_coastal_sand_column(&col, ground, height)
        {
            let detail_w = smoothstep_f32(0.25, 0.55, detail);
            if appearance.material == material::SAND {
                let beach_kind = crate::coastal_beach_kind(lat_deg_f64, lon_deg_f64, &col, true);
                let beach_rgb = crate::coastal_beach_tint_rgb(lat_deg_f64, lon_deg_f64, &col, true);
                let beach_u8 = beach_rgb.map(|c| c.round().clamp(0.0, 255.0) as u8);
                let active_beach_w = (1.0 - smoothstep_f32(8.0, 15.0, height)) * detail_w;
                if active_beach_w > 0.01 {
                    let pull = if beach_kind == crate::CoastalBeachKind::VolcanicBlack {
                        active_beach_w * 0.92
                    } else {
                        active_beach_w * 0.84
                    };
                    appearance.tint = blend_tint(appearance.tint, beach_u8, pull);
                }
                // Elevated non-volcanic coastal barrier dunes (e.g. Hutt Lagoon 10..55 m):
                // transition softly to pale cream calcareous dune sand above 9 m.
                if height > 8.5 && beach_kind != crate::CoastalBeachKind::VolcanicBlack {
                    let dune_w = smoothstep_f32(8.5, 16.0, height)
                        * (1.0 - smoothstep_f32(42.0, 55.0, height))
                        * smoothstep_f32(0.45, 0.58, col.climate.humidity)
                        * (1.0 - smoothstep_f32(0.78, 0.85, col.climate.arid))
                        * detail_w;
                    let v = (col.landscape_variation[0] * 0.5 + 0.5).clamp(0.0, 1.0);
                    let calc_sand = blend_tint([202, 188, 150], [220, 208, 174], 0.45 + 0.35 * v);
                    appearance.tint = blend_tint(appearance.tint, calc_sand, dune_w * 0.48);
                }
            } else if height > 8.5 {
                let dune_w = smoothstep_f32(8.5, 16.0, height)
                    * (1.0 - smoothstep_f32(42.0, 55.0, height))
                    * smoothstep_f32(0.45, 0.58, col.climate.humidity)
                    * (1.0 - smoothstep_f32(0.78, 0.85, col.climate.arid))
                    * detail_w;
                let v = (col.landscape_variation[0] * 0.5 + 0.5).clamp(0.0, 1.0);
                let calc_sand = blend_tint([196, 182, 144], [218, 204, 166], 0.45 + 0.35 * v);
                appearance.tint = blend_tint(appearance.tint, calc_sand, dune_w * 0.32);
            }
        }
        // Soft unified corner beach banding for unmapped gentle natural ocean coasts
        // (`elev in -0.5..3.2 m`, gentle land slope `< 0.14`, adjacent to sea, not
        // urban/paved/wetland/frozen): eliminates jagged 10 m shoreline speckles
        // while keeping steep cliffs rocky and urban waterfronts paved.
        if ground.is_none()
            && !cultivated
            && !in_playa
            && detail > 0.35
            && (-0.5..=3.2).contains(&height)
            && raw_low < -0.05
            && col.slope < 0.14
            && col.climate.temp_c > 0.0
            && !ecotone.is_some_and(|ec| ec.hard_edge_locked)
            && !matches!(
                appearance.material,
                material::SAND
                    | material::SEABED
                    | material::WETLAND
                    | material::SNOW
                    | material::ICE
                    | material::SALT
                    | material::PAVED
                    | material::ASPHALT
            )
            && SettlementAtlas::bundled().class_at(lat, lon) != SettlementClass::City
        {
            let beach_w = (1.0 - smoothstep_f32(1.4, 3.2, height))
                * (1.0 - smoothstep_f32(0.08, 0.14, col.slope))
                * smoothstep_f32(0.35, 0.65, detail);
            if beach_w > 0.01 {
                let beach_rgb =
                    crate::coastal_beach_tint_rgb(lat_deg_f64, lon_deg_f64, &col, height >= 0.0);
                let beach_u8 = beach_rgb.map(|c| c.round().clamp(0.0, 255.0) as u8);
                appearance.tint = blend_tint(appearance.tint, beach_u8, beach_w * 0.85);
                if beach_w >= 0.40 {
                    appearance.material = material::SAND;
                }
            }
        }
        let ocean_precip_dropout =
            col.climate.precipitation_mm_day < 0.05 && col.climate.humidity >= 0.62;
        if matches!(
            ground,
            Some(tier0::GroundKind::Urban | tier0::GroundKind::RegionalUrban)
        ) && !cultivated
            && detail > 0.25
        {
            // Anchor urban ground slabs to realistic weathered stone, concrete,
            // and slate greys (`[118..142, 116..138, 112..132]`) regardless of
            // coastal WorldClim precipitation dropouts or warm soil substrates.
            let v0 = (col.landscape_variation[0] * 0.5 + 0.5).clamp(0.0, 1.0);
            let v1 = (col.landscape_variation[1] * 0.5 + 0.5).clamp(0.0, 1.0);
            let cool_slate = [118u8, 116, 112];
            let mid_concrete = [130u8, 128, 123];
            let warm_stone = [142u8, 138, 132];
            let urban_anchor = blend_tint(
                blend_tint(cool_slate, mid_concrete, v0),
                warm_stone,
                v1 * 0.65,
            );
            let detail_w = smoothstep_f32(0.25, 0.55, detail);
            let r = f32::from(appearance.tint[0]);
            let g = f32::from(appearance.tint[1]);
            let b = f32::from(appearance.tint[2]);
            let orange_excess = ((r - g).max(0.0) + (r - b).max(0.0) * 0.5) / 40.0;
            let anchor_w = if ocean_precip_dropout {
                0.96
            } else {
                (0.76 + orange_excess.clamp(0.0, 1.0) * 0.22).clamp(0.76, 0.98)
            };
            appearance.tint = blend_tint(appearance.tint, urban_anchor, anchor_w * detail_w);
            if detail > 0.45
                && (matches!(appearance.material, material::SOIL | material::SAND)
                    || (appearance.material == material::ROCK && col.slope < 0.30))
            {
                appearance.material = material::PAVED;
            }
        }
        // Climate-inferred lush woodland & mossy meadow fallback on unmapped
        // humid/temperate hillsides wherever OSM omits explicit `natural=wood`.
        // Also compensates for 1-degree WorldClim coastal ocean-mask cells where
        // land precipitation drops below `0.05` despite high maritime humidity
        // (e.g. coastal Japan), while leaving arid deserts/canyons
        // (Bryce/Ronda/Sahara), urban/paved/cultivated ground, steep cliffs, and
        // alpine zones untouched.
        if ground.is_none()
            && !cultivated
            && detail > 0.35
            && height > 1.5
            && !ecotone.is_some_and(|ec| ec.hard_edge_locked)
        {
            let slope_tan = col.slope.tan().max(0.0);
            let effective_arid = if ocean_precip_dropout {
                (1.0 - col.climate.humidity).clamp(0.0, 0.35)
            } else {
                col.climate.arid
            };
            let effective_precip = if ocean_precip_dropout {
                2.8
            } else {
                col.climate.precipitation_mm_day
            };
            let misclassified_humid_dirt = slope_tan < 0.58
                && effective_arid < 0.42
                && (effective_precip >= 1.5 || ocean_precip_dropout)
                && matches!(appearance.material, material::ROCK | material::SAND);
            let eligible_mat = matches!(appearance.material, material::GRASS | material::SOIL)
                || misclassified_humid_dirt;
            if eligible_mat
                && slope_tan > 0.10
                && slope_tan < 0.90
                && effective_arid < 0.50
                && (effective_precip >= 1.5
                    || (col.climate.humidity >= 0.58 && effective_arid < 0.42))
                && col.climate.temp_c > 0.0
            {
                let lat_deg = lat.to_degrees() as f32;
                let lon_deg = lon.to_degrees() as f32;
                let treeline_m = crate::vegetation::treeline_elevation_m(lat_deg, lon_deg);
                let slope_w = smoothstep_f32(0.10, 0.22, slope_tan)
                    * (1.0 - smoothstep_f32(0.58, 0.88, slope_tan));
                let precip_w = smoothstep_f32(1.4, 2.5, effective_precip);
                let humid_w = smoothstep_f32(0.56, 0.72, col.climate.humidity);
                let moisture_w =
                    precip_w.max(humid_w) * (1.0 - smoothstep_f32(0.36, 0.50, effective_arid));
                let treeline_w = (1.0
                    - smoothstep_f32(treeline_m - 260.0, treeline_m + 40.0, height))
                    * smoothstep_f32(0.0, 4.0, col.climate.temp_c);
                let detail_w = smoothstep_f32(0.35, 0.65, detail);
                let woodland_w = (slope_w * moisture_w * treeline_w * detail_w).clamp(0.0, 1.0);
                if woodland_w > 0.01 {
                    let v = (col.landscape_variation[0] * 0.5 + 0.5).clamp(0.0, 1.0);
                    let (forest_floor, mossy_meadow) =
                        if (28.0..=46.0).contains(&lat_deg) && (126.0..=147.0).contains(&lon_deg) {
                            // Japan / East Asia: rich cedar-cypress & maple woodland floor.
                            ([64u8, 98, 62], [84u8, 118, 70])
                        } else if (-49.0..=-33.0).contains(&lat_deg)
                            && (164.0..=180.0).contains(&lon_deg)
                        {
                            // New Zealand: lush emerald beech & hillside tussock.
                            ([62u8, 102, 64], [92u8, 126, 74])
                        } else if col.climate.temp_c >= 18.0 {
                            // Subtropical/tropical humid hillsides.
                            ([54u8, 92, 60], [74u8, 112, 68])
                        } else {
                            // Temperate Europe / Americas woodland moss & meadow.
                            ([68u8, 102, 64], [94u8, 126, 74])
                        };
                    let woodland_tint = blend_tint(forest_floor, mossy_meadow, v);
                    if appearance.material != material::GRASS {
                        if woodland_w >= 0.25 {
                            appearance.material = material::GRASS;
                        }
                        appearance.tint =
                            blend_tint(appearance.tint, woodland_tint, woodland_w * 0.85);
                    } else {
                        let dirt_like = appearance.tint[0].saturating_add(6) >= appearance.tint[1];
                        let strength = if dirt_like { 0.80 } else { 0.45 };
                        appearance.tint =
                            blend_tint(appearance.tint, woodland_tint, woodland_w * strength);
                    }
                }
            }
        }
        // Organic biome ecotones: feather natural vegetation, humid coastal
        // dune-grass belts (keeping arid deserts 100% pure dunes), and rural
        // village edges while never warping across hard-edge cultural/water locks.
        if let Some(ec) = ecotone.filter(|ec| !ec.hard_edge_locked)
            && !cultivated
        {
            // 1. Meadow -> Scrub mantle -> Forest -> Deep shaded canopy.
            if appearance.material == material::GRASS
                && col.climate.arid < 0.78
                && ec.s_forest > -22.0
            {
                let slope_damp = 1.0 - smoothstep_f32(0.45, 0.72, col.slope);
                let forest_tint =
                    ground_appearance_at(tier0::GroundKind::Forest, &col, lat, lon, 0.5, detail)
                        .tint;
                if ec.s_forest < 14.0 {
                    let w_forest = smoothstep_f32(-14.0, 12.0, ec.s_forest) * slope_damp;
                    appearance.tint = blend_tint(appearance.tint, forest_tint, w_forest * 0.65);
                }
                let u = (ec.s_forest + 1.0) / 11.0;
                let w_scrub = ((-u * u).exp() * 0.52
                    + smoothstep_f32(-10.0, 8.0, ec.s_scrub)
                        * (1.0 - smoothstep_f32(8.0, 18.0, ec.s_scrub))
                        * 0.35)
                    .min(0.65)
                    * slope_damp;
                if w_scrub > 0.01 {
                    let scrub_tint =
                        ground_appearance_at(tier0::GroundKind::Scrub, &col, lat, lon, 0.5, detail)
                            .tint;
                    appearance.tint = blend_tint(appearance.tint, scrub_tint, w_scrub);
                }
                if ec.s_forest > 18.0 {
                    let deep = smoothstep_f32(18.0, 32.0, ec.s_forest);
                    appearance.tint = scale_tint(appearance.tint, 1.0 - 0.14 * deep);
                }
            }
            // 2. Back-beach landward dune-grass transition (`s_sand in [-12, +9 m]`,
            //    strictly `elev > 3.2 m` AND away from the ocean waterline `raw_low >= 0.0`,
            //    gentler <= 0.38 blend) so active beaches stay pure clean sand while
            //    landward coastal dunes soften naturally into coastal vegetation.
            let humid_gate = (1.0 - smoothstep_f32(0.45, 0.65, col.climate.arid)).max(
                smoothstep_f32(0.45, 0.62, col.climate.humidity)
                    * (1.0 - smoothstep_f32(0.82, 0.88, col.climate.arid)),
            );
            if humid_gate > 0.01
                && raw_low >= 0.0
                && (3.2..=24.0).contains(&height)
                && (-12.0..=9.0).contains(&ec.s_sand)
                && matches!(appearance.material, material::SAND | material::GRASS)
            {
                let dune_band = smoothstep_f32(-12.0, -3.0, ec.s_sand)
                    * (1.0 - smoothstep_f32(2.0, 9.0, ec.s_sand));
                let elev_band =
                    smoothstep_f32(3.2, 5.5, height) * (1.0 - smoothstep_f32(16.0, 24.0, height));
                let w_dune = (dune_band * elev_band * humid_gate * 0.38).clamp(0.0, 0.38);
                if w_dune > 0.01 {
                    let marram = [114u8, 136, 86];
                    appearance.tint = blend_tint(appearance.tint, marram, w_dune);
                }
            }
            // 3. Non-City Urban -> Meadow feathering for rural/village/suburban edges.
            if (-14.0..=14.0).contains(&ec.s_urban)
                && !matches!(
                    ground,
                    Some(
                        tier0::GroundKind::Paved
                            | tier0::GroundKind::Farmyard
                            | tier0::GroundKind::RailwayArea
                            | tier0::GroundKind::AirportArea
                            | tier0::GroundKind::RunwayArea
                    )
                )
                && SettlementAtlas::bundled().class_at(lat, lon) != SettlementClass::City
            {
                let raw_natural = terrain_appearance(&col, height, 0.5, detail).tint;
                let natural_t =
                    if ocean_precip_dropout && raw_natural[0] > raw_natural[1].saturating_add(14) {
                        [82u8, 112, 68]
                    } else {
                        raw_natural
                    };
                let w_urban = smoothstep_f32(-12.0, 12.0, ec.s_urban);
                if ground == Some(tier0::GroundKind::Urban)
                    || ground == Some(tier0::GroundKind::RegionalUrban)
                {
                    appearance.tint = blend_tint(natural_t, appearance.tint, w_urban);
                } else if appearance.material == material::GRASS && ec.s_urban > -10.0 {
                    let edge_warm = smoothstep_f32(-10.0, 0.0, ec.s_urban) * 0.22;
                    appearance.tint = blend_tint(appearance.tint, [126, 124, 114], edge_warm);
                }
            }
        }
        if matches!(
            ground,
            Some(
                tier0::GroundKind::Forest
                    | tier0::GroundKind::Scrub
                    | tier0::GroundKind::NaturalGrass
                    | tier0::GroundKind::RegionalForest
                    | tier0::GroundKind::RegionalScrub
                    | tier0::GroundKind::RegionalGrassland
            )
        ) && !cultivated
            && natural_cover_exposure(col.slope) > crate::ROCK_MATERIAL_EXPOSURE
        {
            // Column ownership remains mapped vegetation. Only this visible
            // response follows the substrate already exposed by its tint.
            appearance.material =
                terrain_appearance_with_exposure(&col, height, detail, 1.0).material;
        }
        // Procedural geomorphology surface tinting (gullies, talus scree,
        // coastal spray-zone cliffs, and emergent riparian gravel bars).
        if let Some(geo) = geomorph.map(|g| g[index])
            && !cultivated
            && pigment_family(appearance.material).is_some()
        {
            if geo.coastal_cliff > 0.01
                && (appearance.material != material::SAND || col.slope >= 0.30)
            {
                if geo.coastal_cliff > 0.35
                    && appearance.material == material::GRASS
                    && col.slope >= 0.30
                {
                    appearance.material = material::ROCK;
                }
                let spray = geo.coastal_cliff * (1.0 - smoothstep_f32(3.5, 9.0, height));
                if spray > 0.01 && col.slope >= 0.25 {
                    appearance.tint = scale_tint(appearance.tint, 1.0 - 0.36 * spray);
                }
            }
            let is_sand_dune =
                (appearance.material == material::SAND && col.slope < 0.72) || geo.erg_dune > 0.10;
            if geo.talus > 0.01 && !is_sand_dune {
                let scree = [116u8, 112, 105];
                appearance.tint = blend_tint(appearance.tint, scree, geo.talus * 0.65);
            }
            if geo.gravel_bar > 0.01 {
                let cobble = [138u8, 134, 124];
                appearance.tint = blend_tint(appearance.tint, cobble, geo.gravel_bar * 0.72);
            }
            if geo.gully > 0.01 && !is_sand_dune {
                // Darken damp erosional chutes (x 0.78); retain alpine snow
                // streaks in cold high-altitude couloirs above treeline.
                if col.climate.temp_c < 1.2 && height > 1800.0 {
                    let snow_hold = smoothstep_f32(1.2, -2.5, col.climate.temp_c) * geo.gully;
                    appearance.tint =
                        blend_tint(appearance.tint, [216, 224, 234], snow_hold * 0.58);
                } else {
                    appearance.tint = scale_tint(appearance.tint, 1.0 - 0.22 * geo.gully);
                }
            }
        }
        let up = vearth_core::ellipsoid::geodetic_normal(surface);
        let ecef_pos = surface + up * f64::from(height);
        // Domain-warped evaporite salt-crust rim (`0..28 m`) around saline/pink
        // catalog lakes (Hutt Lagoon, Laguna Colorada, Lake Natron): ivory-white
        // `[234, 228, 220]` with pale blush-pink `[236, 206, 204]` in the inner
        // `0..6 m` brine edge.
        if has_saline
            && !cultivated
            && detail > 0.18
            && height > -2.0
            && !matches!(
                ground,
                Some(
                    tier0::GroundKind::Urban
                        | tier0::GroundKind::Paved
                        | tier0::GroundKind::RailwayArea
                        | tier0::GroundKind::AirportArea
                        | tier0::GroundKind::RunwayArea
                )
            )
            && let Some(raw_dist) =
                water_catalog.and_then(|wc| wc.distance_to_saline_edge_m(lat, lon))
        {
            let warp_18 = ecef_noise_f32(ecef_pos, 18.0, 0x5341_4c54);
            let warp_54 = ecef_noise_f32(ecef_pos, 54.0, 0x4252_494e);
            let warp_m = warp_18 * 3.5 + warp_54 * 5.5;
            let warp_w = smoothstep_f32(0.0, 6.0, raw_dist);
            let warped_dist = (raw_dist + warp_m * warp_w).max(0.0);
            let salt_w = (1.0 - smoothstep_f32(16.0, 28.0, warped_dist))
                * smoothstep_f32(0.18, 0.42, detail);
            if salt_w > 0.01 {
                let blush_t = 1.0 - smoothstep_f32(1.0, 6.0, warped_dist);
                let salt_tint = blend_tint([234, 228, 220], [236, 206, 204], blush_t);
                appearance.tint = blend_tint(appearance.tint, salt_tint, salt_w);
                if salt_w >= 0.35 {
                    appearance.material = material::SALT;
                }
            }
        }
        let subtype = if cultivated {
            0
        } else {
            crate::terrain_corner_subtype(&col, appearance.material, ground, height)
        };
        let corner = terrain_pigment::Corner {
            position: ecef_pos,
            up,
            normal: world_normal,
            altitude_m: f64::from(height),
            spacing_m,
            // The 3x3 extent spans two corner steps.
            altitude_step_m: f64::from(high - low) * 0.5,
            subtype,
        };
        let mut pigment = terrain_pigment::NEUTRAL;
        if cultivated {
            // Cultivated source ownership is not a natural blend endpoint;
            // field shaders retain their own rows, palette and season state.
            // Their per-field colour receives only a softer ground ratio.
            pigment = terrain_pigment::multiplier(
                appearance.tint,
                terrain_pigment::Family::Vegetation,
                &corner,
                FIELD_PIGMENT,
            );
            appearance.material = material::FIELD_CROP;
        } else if let Some(family) = pigment_family(appearance.material) {
            appearance.tint = terrain_pigment::pigment(appearance.tint, family, &corner, 1.0);
        }
        let mut shading = TerrainCornerShading::new(
            normal.map(|component| component as f32),
            appearance.material,
            appearance.tint,
        );
        shading.subtype = subtype;
        shading.pigment = pigment;
        shading
    }))
}

/// Cultivated fields keep their authored per-field colour; moisture patches
/// and gullies read through at reduced strength.
const FIELD_PIGMENT: f64 = 0.6;

fn pigment_family(mat: u8) -> Option<terrain_pigment::Family> {
    use terrain_pigment::Family;
    match mat {
        material::SAND | material::SOIL | material::SALT | material::SEABED => {
            Some(Family::Aggregate)
        }
        material::GRASS | material::WETLAND => Some(Family::Vegetation),
        material::ROCK | material::VOLCANIC => Some(Family::Rock),
        material::SNOW | material::ICE => Some(Family::Snow),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use vearth_core::{
        cell::{CellId, ChunkAddr},
        cubesphere::Face,
        mesh::{SURFACE_NORMAL_FLAG, decode_surface_normal},
    };
    use vearth_data::FnElevation;

    fn frame(cell: CellId) -> ChunkFrame {
        ChunkFrame::of(ChunkAddr { cell, k: 0 })
    }

    fn heights(frame: &ChunkFrame, sources: &Sources) -> Vec<f32> {
        let mut heights = Vec::new();
        for z in -1..=N as i32 + 1 {
            for x in -1..=N as i32 + 1 {
                let (lat, lon) = frame.column_latlon(x as f64 / N as f64, z as f64 / N as f64);
                heights.push(sources.elevation.elevation_m(
                    lat,
                    lon,
                    frame.grid_scale.y * SAMPLE_ZOOM_FACTOR,
                ));
            }
        }
        heights
    }

    fn world_normal(frame: &ChunkFrame, shading: TerrainCornerShading) -> DVec3 {
        let normal =
            decode_surface_normal(SURFACE_NORMAL_FLAG | (u32::from(shading.normal_oct) << 16))
                .unwrap();
        frame
            .model_matrix()
            .inverse()
            .transpose()
            .transform_vector3(DVec3::from_array(normal.map(f64::from)))
            .normalize()
    }

    #[test]
    fn neighboring_cells_sample_identical_edge_appearance_and_compatible_normals() {
        let elevation = FnElevation(|lat: f64, lon: f64| {
            (700.0 + 90.0 * (lat * 100.0).sin() + 50.0 * (lon * 200.0).cos()) as f32
        });
        let sources = Sources::terrain_only(&elevation);
        for face in 0..6 {
            let a = frame(CellId {
                face: Face(face),
                level: 15,
                i: 20_000,
                j: 13_000,
            });
            let b = frame(CellId {
                i: a.addr.cell.i + 1,
                ..a.addr.cell
            });
            let sa = sample(&a, &sources, None, &heights(&a, &sources), 1);
            let sb = sample(&b, &sources, None, &heights(&b, &sources), 1);
            for z in 0..=N {
                let (a_corner, b_corner) = (sa[z * (N + 1) + N], sb[z * (N + 1)]);
                assert_eq!(a_corner.material, b_corner.material);
                assert_eq!(a_corner.tint, b_corner.tint);
                assert!(world_normal(&a, a_corner).dot(world_normal(&b, b_corner)) > 0.9995);
            }
        }
    }

    #[test]
    fn orbital_corner_albedo_retains_measured_imagery_without_a_biome_grade() {
        use vearth_data::ColorSource;

        struct Observed;
        impl ColorSource for Observed {
            fn color(&self, lat: f64, lon: f64) -> Option<[u8; 3]> {
                Some([
                    (120.0 + 80.0 * (lat * 100.0).sin()) as u8,
                    (90.0 + 70.0 * (lon * 100.0).sin()) as u8,
                    (95.0 + 65.0 * ((lat + lon) * 100.0).cos()) as u8,
                ])
            }
        }
        let elevation = FnElevation(|lat: f64, lon: f64| {
            (1_500.0 + 400.0 * ((lat + lon) * 100.0).sin()) as f32
        });
        let sources = Sources {
            imagery: Some(&Observed),
            ..Sources::terrain_only(&elevation)
        };
        let frame = frame(CellId {
            face: Face(0),
            level: 5,
            i: 12,
            j: 20,
        });
        let shading = sample(&frame, &sources, None, &heights(&frame, &sources), 1);
        for z in 0..=N {
            for x in 0..=N {
                let (lat, lon) = frame.column_latlon(x as f64 / N as f64, z as f64 / N as f64);
                assert_eq!(
                    shading[z * (N + 1) + x].tint,
                    Observed.color(lat, lon).unwrap()
                );
            }
        }
    }

    #[test]
    fn source_appearance_and_normals_remain_continuous_across_cube_faces() {
        for face in 0..6 {
            let a = frame(CellId {
                face: Face(face),
                level: 15,
                i: 0,
                j: 10_000,
            });
            let neighbor = CellId::from_dir(a.column_dir(-0.01, 0.5), 15);
            assert_ne!(neighbor.face, a.addr.cell.face);
            let b = frame(neighbor);
            let anchor = a.column_surface(0.0, 0.5).0;
            let up = vearth_core::ellipsoid::geodetic_normal(anchor);
            let gradient = up.cross(DVec3::X).normalize() * 0.65;
            let elevation = FnElevation(|lat, lon| {
                let point = vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, 0.0);
                (900.0 + (point - anchor).dot(gradient)) as f32
            });
            let sources = Sources::terrain_only(&elevation);
            let sa = sample(&a, &sources, None, &heights(&a, &sources), 1);
            let sb = sample(&b, &sources, None, &heights(&b, &sources), 1);
            let boundary: Vec<_> = (0..=N)
                .flat_map(|q| [(0, q), (N, q), (q, 0), (q, N)])
                .collect();
            for z in 0..=N {
                let point = a.column_surface(0.0, z as f64 / N as f64).0;
                let &(bx, bz) = boundary
                    .iter()
                    .min_by(|&&(ax, az), &&(bx, bz)| {
                        let pa = b
                            .column_surface(ax as f64 / N as f64, az as f64 / N as f64)
                            .0;
                        let pb = b
                            .column_surface(bx as f64 / N as f64, bz as f64 / N as f64)
                            .0;
                        pa.distance_squared(point)
                            .total_cmp(&pb.distance_squared(point))
                    })
                    .unwrap();
                assert!(
                    b.column_surface(bx as f64 / N as f64, bz as f64 / N as f64)
                        .0
                        .distance(point)
                        < 0.001
                );
                let (ca, cb) = (sa[z * (N + 1)], sb[bz * (N + 1) + bx]);
                assert_eq!(ca.material, cb.material, "cube-face {face} source material");
                assert!(
                    ca.tint.iter().zip(cb.tint).all(|(a, b)| a.abs_diff(b) <= 1),
                    "cube-face {face}: {:?} versus {:?}",
                    ca.tint,
                    cb.tint
                );
                assert!(world_normal(&a, ca).dot(world_normal(&b, cb)) > 0.999);
            }
        }
    }

    #[test]
    fn mapped_cliff_corners_require_dem_support_and_preserve_stronger_ground() {
        use vearth_data::{
            protomaps_semantics::SourceFeatureIdentity,
            vectors::{CliffLine, GroundKind, Road, RoadClass, Water},
        };

        let frame = frame(CellId {
            face: Face(0),
            level: 16,
            i: 32_768,
            j: 32_768,
        });
        let elevation = FnElevation(|_, _| 600.0);
        let sources = Sources::terrain_only(&elevation);
        let mut slope = Vec::new();
        for _z in -1..=N as i32 + 1 {
            for x in -1..=N as i32 + 1 {
                slope.push(600.0 + x as f32 * frame.grid_scale.y as f32 * 0.65);
            }
        }
        let rings = vec![vec![
            [-5_000.0, -5_000.0],
            [5_000.0, -5_000.0],
            [5_000.0, 5_000.0],
            [-5_000.0, 5_000.0],
        ]];
        let mut pack = FeaturePack::empty();
        pack.forest.push(rings.clone());
        let center = (N / 2) * (N + 1) + N / 2;
        assert_eq!(
            sample(&frame, &sources, Some(&pack), &slope, 1)[center].material,
            material::GRASS
        );
        pack.cliffs.push(CliffLine {
            pts: vec![[-500.0, 0.0], [500.0, 0.0]],
            identity: SourceFeatureIdentity::Provided(17),
        });
        assert_eq!(
            sample(&frame, &sources, Some(&pack), &slope, 1)[center].material,
            material::ROCK
        );
        assert_eq!(
            sample(&frame, &sources, Some(&pack), &heights(&frame, &sources), 1)[center].material,
            material::GRASS
        );
        pack.roads.push(Road {
            profile: Default::default(),
            pts: vec![[-500.0, 0.0], [500.0, 0.0]],
            class: RoadClass::Major,
            is_bridge: false,
        });
        assert_eq!(
            sample(&frame, &sources, Some(&pack), &slope, 1)[center].material,
            material::GRASS
        );
        pack.roads.clear();
        pack.water.push(Water::inland(rings.clone()));
        assert_eq!(
            sample(&frame, &sources, Some(&pack), &slope, 1)[center].material,
            material::GRASS
        );
        pack.water.clear();
        pack.forest.clear();
        for (ground, expected) in [
            (GroundKind::Glacier, material::ICE),
            (GroundKind::Sand, material::SAND),
            (GroundKind::Wetland, material::WETLAND),
        ] {
            pack.ground = vec![(ground, rings.clone())];
            assert_eq!(
                sample(&frame, &sources, Some(&pack), &slope, 1)[center].material,
                expected
            );
        }
    }

    #[test]
    fn steep_mapped_cover_uses_exposed_surface_response_without_changing_source_ownership() {
        use vearth_data::{
            protomaps_semantics::LandcoverKind,
            vectors::{FloraRegion, FloraRegionKind, GroundKind, RegionalLandcoverRegion},
        };

        let frame = frame(CellId {
            face: Face(0),
            level: 16,
            i: 32_768,
            j: 32_768,
        });
        let elevation = FnElevation(|_, _| 600.0);
        let sources = Sources::terrain_only(&elevation);
        let mut steep = Vec::new();
        for _z in -1..=N as i32 + 1 {
            for x in -1..=N as i32 + 1 {
                steep.push(600.0 + x as f32 * frame.grid_scale.y as f32 * 3.0);
            }
        }
        let gentle = heights(&frame, &sources);
        let rings = vec![vec![
            [-5_000.0, -5_000.0],
            [5_000.0, -5_000.0],
            [5_000.0, 5_000.0],
            [-5_000.0, 5_000.0],
        ]];
        let center = (N / 2) * (N + 1) + N / 2;
        for ground in [
            GroundKind::Forest,
            GroundKind::NaturalGrass,
            GroundKind::Scrub,
        ] {
            let mut pack = FeaturePack::empty();
            pack.ground.push((ground, rings.clone()));
            assert_eq!(
                sample(&frame, &sources, Some(&pack), &gentle, 1)[center].material,
                material::GRASS
            );
            assert_eq!(
                sample(&frame, &sources, Some(&pack), &steep, 1)[center].material,
                material::ROCK
            );
            assert_eq!(
                tier0::tree_source_surface(&pack, [0.0, 0.0]),
                (Some(ground), false)
            );
        }
        for (ground, expected) in [
            (GroundKind::Glacier, material::ICE),
            (GroundKind::Sand, material::SAND),
        ] {
            let mut pack = FeaturePack::empty();
            pack.ground.push((ground, rings.clone()));
            assert_eq!(
                sample(&frame, &sources, Some(&pack), &steep, 1)[center].material,
                expected
            );
        }
        let mut pack = FeaturePack::empty();
        pack.regional_landcover.push(RegionalLandcoverRegion {
            location_rad: None,
            rings: rings.clone(),
            kind: LandcoverKind::Grassland,
            source_id: Some(1),
            stable_identity: 1,
        });
        assert_eq!(
            sample(&frame, &sources, Some(&pack), &steep, 1)[center].material,
            material::ROCK
        );
        pack.flora.push(FloraRegion {
            location_rad: None,
            rings,
            kind: FloraRegionKind::Farmland,
            seed: 7,
        });
        assert_eq!(
            sample(&frame, &sources, Some(&pack), &steep, 1)[center].material,
            material::FIELD_CROP
        );
    }

    #[test]
    fn point_cover_preserves_mapped_authority_and_cultivated_boundaries_at_the_dateline() {
        use vearth_data::{
            protomaps_semantics::LandcoverKind,
            vectors::{GroundKind, RegionalLandcoverRegion},
        };

        let cell = CellId::from_dir(
            vearth_core::ellipsoid::geodetic_to_ecef(
                20.0_f64.to_radians(),
                std::f64::consts::PI,
                0.0,
            )
            .normalize(),
            15,
        );
        let frame = frame(cell);
        let elevation = FnElevation(|_, _| 600.0);
        let sources = Sources::terrain_only(&elevation);
        let heights = heights(&frame, &sources);
        let rings = vec![vec![
            [-5_000.0, -5_000.0],
            [5_000.0, -5_000.0],
            [5_000.0, 5_000.0],
            [-5_000.0, 5_000.0],
        ]];
        let mut pack = FeaturePack::empty();
        pack.regional_landcover.push(RegionalLandcoverRegion {
            location_rad: None,
            rings: rings.clone(),
            kind: LandcoverKind::Farmland,
            source_id: Some(1),
            stable_identity: 1,
        });
        assert!(
            sample(&frame, &sources, Some(&pack), &heights, 1)
                .iter()
                .all(|sample| sample.material == material::FIELD_CROP)
        );
        pack.ground.push((GroundKind::Glacier, rings.clone()));
        assert!(
            sample(&frame, &sources, Some(&pack), &heights, 1)
                .iter()
                .all(|sample| sample.material == material::ICE)
        );
        pack.forest.push(rings);
        assert!(
            sample(&frame, &sources, Some(&pack), &heights, 1)
                .iter()
                .all(|sample| sample.material == material::GRASS)
        );
    }

    #[test]
    fn imagery_failure_during_corner_sampling_marks_generated_cell_incomplete() {
        use std::sync::atomic::{AtomicU64, Ordering};

        struct CornerFailure(AtomicU64);
        impl vearth_data::ColorSource for CornerFailure {
            fn color(&self, _: f64, _: f64) -> Option<[u8; 3]> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Some([80, 113, 72])
            }

            fn sample_color(&self, lat: f64, lon: f64) -> vearth_data::SourceSample<[u8; 3]> {
                let value = self.color(lat, lon);
                vearth_data::SourceSample {
                    value,
                    complete: self.0.load(Ordering::Relaxed) <= (N * N) as u64,
                }
            }

            fn sample_color_detail(
                &self,
                lat: f64,
                lon: f64,
                _: f64,
            ) -> vearth_data::SourceSample<[u8; 3]> {
                self.sample_color(lat, lon)
            }
        }
        let elevation = FnElevation(|_, _| 600.0);
        let imagery = CornerFailure(AtomicU64::new(0));
        let cell = CellId {
            face: Face(0),
            level: 12,
            i: 2048,
            j: 2048,
        };
        let column = crate::generate_surface_cell(
            cell,
            &Sources {
                imagery: Some(&imagery),
                ..Sources::terrain_only(&elevation)
            },
        );
        assert!(imagery.0.load(Ordering::Relaxed) > (N * N) as u64);
        assert!(!column.complete);
        assert!(!column.batches.is_empty());
    }

    #[test]
    fn ecotone_feathers_humid_dune_grass_while_preserving_sahara_pure_sand() {
        use vearth_data::vectors::GroundKind;

        let beach_ring = vec![vec![
            [-500.0, -500.0],
            [0.0, -500.0],
            [0.0, 500.0],
            [-500.0, 500.0],
        ]];
        let mut pack = FeaturePack::empty();
        pack.ground.push((GroundKind::Sand, beach_ring));

        // Humid tropical island back-beach dune (Bora Bora, elev 6 m > 3.2 m):
        // landward dune-grass ecotone gently lifts green ratio without darkening
        // bright foreshore beaches (`elev 1.5 m` stays strictly pure white silica).
        let bora_dir = vearth_core::ellipsoid::geodetic_to_ecef(
            (-16.50_f64).to_radians(),
            (-151.74_f64).to_radians(),
            0.0,
        )
        .normalize();
        let bora_frame = frame(CellId::from_dir(bora_dir, 17));
        let elevation = FnElevation(|_, _| 6.0);
        let sources = Sources::terrain_only(&elevation);
        let bora_shading = sample(
            &bora_frame,
            &sources,
            Some(&pack),
            &heights(&bora_frame, &sources),
            1,
        );
        let sand_tints: Vec<[u8; 3]> = bora_shading
            .iter()
            .filter(|s| s.material == material::SAND)
            .map(|s| s.tint)
            .collect();
        let lifted_dune = sand_tints
            .iter()
            .any(|t| f32::from(t[1]) >= f32::from(t[0]) * 1.02);
        assert!(
            lifted_dune,
            "humid landward coastal dune ecotone must gently lift green ratio on back-beach sand"
        );
        // Active foreshore (`elev = 1.5 m`) stays clean untinted white coral sand.
        let foreshore_elev = FnElevation(|_, _| 1.5);
        let foreshore_sources = Sources::terrain_only(&foreshore_elev);
        let foreshore_shading = sample(
            &bora_frame,
            &foreshore_sources,
            Some(&pack),
            &heights(&bora_frame, &foreshore_sources),
            1,
        );
        assert!(
            foreshore_shading
                .iter()
                .filter(|s| s.material == material::SAND)
                .all(|s| s.tint[0] >= 195 && s.tint[1] <= s.tint[0]),
            "active foreshore beach below 3.2 m must remain pure untinted silica sand"
        );

        // Hyper-arid Sahara (Erg Chebbi): strictly pure warm sand — identical to an
        // interior sand sheet with zero dune-grass ecotone shift.
        let sahara_dir = vearth_core::ellipsoid::geodetic_to_ecef(
            31.15_f64.to_radians(),
            (-3.98_f64).to_radians(),
            0.0,
        )
        .normalize();
        let sahara_frame = frame(CellId::from_dir(sahara_dir, 17));
        let sahara_elev = FnElevation(|_, _| 4.0);
        let sahara_sources = Sources::terrain_only(&sahara_elev);
        let sahara_heights = heights(&sahara_frame, &sahara_sources);
        let sahara_shading = sample(
            &sahara_frame,
            &sahara_sources,
            Some(&pack),
            &sahara_heights,
            1,
        );
        let mut full_sand_pack = FeaturePack::empty();
        full_sand_pack.ground.push((
            GroundKind::Sand,
            vec![vec![
                [-500.0, -500.0],
                [500.0, -500.0],
                [500.0, 500.0],
                [-500.0, 500.0],
            ]],
        ));
        let sahara_interior = sample(
            &sahara_frame,
            &sahara_sources,
            Some(&full_sand_pack),
            &sahara_heights,
            1,
        );
        let (s_lat0, s_lon0) = sahara_frame.column_latlon(0.5, 0.5);
        let sahara_sand_mutated = sahara_shading
            .iter()
            .zip(sahara_interior.iter())
            .enumerate()
            .filter(|&(idx, _)| {
                let (x, z) = (idx % (N + 1), idx / (N + 1));
                let (_, lon) = sahara_frame.column_latlon(x as f64 / N as f64, z as f64 / N as f64);
                let dx_m = (lon - s_lon0) * s_lat0.cos() * MEAN_RADIUS;
                dx_m < -0.5
            })
            .any(|(_, (edge, interior))| edge.tint != interior.tint);
        assert!(
            !sahara_sand_mutated,
            "hyper-arid Sahara sand must never receive green dune-grass ecotone tint"
        );
    }

    #[test]
    fn humid_unmapped_hillsides_shift_from_bare_dirt_to_lush_woodland_while_arid_canyons_stay_untouched()
     {
        use vearth_data::ColorSource;

        // Simulate bare burnt-orange/brown satellite dirt imagery on an unmapped 20% slope.
        struct BareDirtImagery;
        impl ColorSource for BareDirtImagery {
            fn color(&self, _: f64, _: f64) -> Option<[u8; 3]> {
                Some([164, 112, 74])
            }
        }

        let sample_slope = |lat_deg: f64, lon_deg: f64, base_elev: f32| {
            let dir = vearth_core::ellipsoid::geodetic_to_ecef(
                lat_deg.to_radians(),
                lon_deg.to_radians(),
                0.0,
            )
            .normalize();
            let f = frame(CellId::from_dir(dir, 17));
            let elev = FnElevation(|_, _| base_elev);
            let sources = Sources {
                imagery: Some(&BareDirtImagery),
                ..Sources::terrain_only(&elev)
            };
            let mut sloped = Vec::new();
            for _z in -1..=N as i32 + 1 {
                for x in -1..=N as i32 + 1 {
                    // ~25% hillside slope (`slope_tan ~ 0.25`).
                    sloped.push(base_elev + x as f32 * f.grid_scale.y as f32 * 0.25);
                }
            }
            let center = (N / 2) * (N + 1) + N / 2;
            sample(&f, &sources, None, &sloped, 1)[center]
        };

        // Kanazawa (Japan) and Queenstown (New Zealand): humid temperate hillsides shift lush green.
        for (name, lat, lon, elev) in [
            ("Kanazawa", 36.561_f64, 136.656_f64, 220.0_f32),
            ("Queenstown", -45.031, 168.662, 520.0),
        ] {
            let s = sample_slope(lat, lon, elev);
            assert_eq!(
                s.material,
                material::GRASS,
                "{name} humid unmapped hillside should promote bare dirt to woodland grass"
            );
            assert!(
                s.tint[1] > s.tint[0] + 10,
                "{name} humid hillside should be lush woodland green, got {:?}",
                s.tint
            );
        }

        // Bryce Canyon, Ronda, and Sahara (arid/semi-arid): stay warm red/tan, never green woodland.
        for (name, lat, lon, elev) in [
            ("Bryce Canyon", 37.593_f64, -112.187_f64, 2300.0_f32),
            ("Ronda", 36.742, -5.167, 720.0),
            ("Sahara", 31.150, -3.980, 720.0),
        ] {
            let arid_sample = sample_slope(lat, lon, elev);
            assert!(
                arid_sample.tint[0] > arid_sample.tint[1],
                "{name} arid hillside must remain warm red/tan, got {:?}",
                arid_sample.tint
            );
        }
    }

    #[test]
    fn urban_ground_stays_weathered_stone_grey_even_under_coastal_precip_dropout() {
        use vearth_data::{
            ColorSource,
            protomaps_semantics::LandcoverKind,
            vectors::{GroundKind, RegionalLandcoverRegion},
        };

        struct BurntOrangeImagery;
        impl ColorSource for BurntOrangeImagery {
            fn color(&self, _: f64, _: f64) -> Option<[u8; 3]> {
                Some([186, 114, 68])
            }
        }

        let dir = vearth_core::ellipsoid::geodetic_to_ecef(
            36.561_f64.to_radians(),
            136.656_f64.to_radians(),
            0.0,
        )
        .normalize();
        let f = frame(CellId::from_dir(dir, 17));
        let elev = FnElevation(|_, _| 24.0);
        let sources = Sources {
            imagery: Some(&BurntOrangeImagery),
            ..Sources::terrain_only(&elev)
        };
        let h = heights(&f, &sources);
        let rings = vec![vec![
            [-5_000.0, -5_000.0],
            [5_000.0, -5_000.0],
            [5_000.0, 5_000.0],
            [-5_000.0, 5_000.0],
        ]];
        let center = (N / 2) * (N + 1) + N / 2;

        let mut urban_pack = FeaturePack::empty();
        urban_pack.ground.push((GroundKind::Urban, rings.clone()));
        let mut regional_pack = FeaturePack::empty();
        regional_pack
            .regional_landcover
            .push(RegionalLandcoverRegion {
                location_rad: None,
                rings,
                kind: LandcoverKind::UrbanArea,
                source_id: Some(1),
                stable_identity: 1,
            });

        for (label, pack) in [("Urban", urban_pack), ("RegionalUrban", regional_pack)] {
            let s = sample(&f, &sources, Some(&pack), &h, 1)[center];
            assert!(
                (116..=146).contains(&s.tint[0])
                    && (114..=142).contains(&s.tint[1])
                    && (110..=136).contains(&s.tint[2]),
                "{label} must anchor to weathered stone/concrete grey, got {:?}",
                s.tint
            );
            assert!(
                s.tint[0].saturating_sub(s.tint[2]) <= 16,
                "{label} must not turn burnt-orange, got {:?}",
                s.tint
            );
        }
    }

    #[test]
    fn playa_polygons_and_hutt_lagoon_saline_rim_emit_salt_crust_and_subtypes() {
        use vearth_data::vectors::{GroundKind, Water, WaterRegionKind};

        // 1. Mapped Playa polygon directly becomes SALT (subtype = 2).
        let f = frame(CellId {
            face: Face(0),
            level: 16,
            i: 32_768,
            j: 32_768,
        });
        let elevation = FnElevation(|_, _| 850.0);
        let sources = Sources::terrain_only(&elevation);
        let h = heights(&f, &sources);
        let rings = vec![vec![
            [-5_000.0, -5_000.0],
            [5_000.0, -5_000.0],
            [5_000.0, 5_000.0],
            [-5_000.0, 5_000.0],
        ]];
        let mut playa_pack = FeaturePack::empty();
        let mut playa = Water::inland(rings.clone());
        playa.kind = WaterRegionKind::Playa;
        playa_pack.water.push(playa);
        let center = (N / 2) * (N + 1) + N / 2;
        let playa_corner = sample(&f, &sources, Some(&playa_pack), &h, 1)[center];
        assert_eq!(playa_corner.material, material::SALT);
        assert_eq!(playa_corner.subtype, 2);

        // 2. Hutt Lagoon shoreline dry corner gets SALT (subtype = 2) with ivory/blush tint,
        //    while coastal calcareous dunes on the barrier get subtype = 1 and Sahara gets subtype = 0.
        let hutt_dir = vearth_core::ellipsoid::geodetic_to_ecef(
            (-28.17_f64).to_radians(),
            114.25_f64.to_radians(),
            0.0,
        )
        .normalize();
        let hutt_frame = frame(CellId::from_dir(hutt_dir, 17));
        let hutt_elev = FnElevation(|_, _| 3.0);
        let hutt_sources = Sources::terrain_only(&hutt_elev);
        let hutt_h = heights(&hutt_frame, &hutt_sources);
        let wc = crate::water_catalog::Candidates::for_frame(&hutt_frame);
        assert!(wc.has_saline());
        let hutt_shading = sample_with_geomorph(
            &hutt_frame,
            &hutt_sources,
            None,
            &hutt_h,
            1,
            None,
            Some(&wc),
        );
        let c = hutt_shading[center];
        assert_eq!(c.material, material::SALT);
        assert_eq!(c.subtype, 2);
        assert!(
            c.tint[0] >= 200,
            "saline salt rim should stay bright: {:?}",
            c.tint
        );

        // Coastal calcareous sand dune (WA coast, elev 10 m) -> subtype = 1.
        let wa_coast_dir = vearth_core::ellipsoid::geodetic_to_ecef(
            (-28.19_f64).to_radians(),
            114.24_f64.to_radians(),
            0.0,
        )
        .normalize();
        let wa_frame = frame(CellId::from_dir(wa_coast_dir, 17));
        let wa_elev = FnElevation(|_, _| 10.0);
        let wa_sources = Sources::terrain_only(&wa_elev);
        let wa_h = heights(&wa_frame, &wa_sources);
        let mut sand_pack = FeaturePack::empty();
        sand_pack.ground.push((GroundKind::Sand, rings.clone()));
        let wa_dune = sample(&wa_frame, &wa_sources, Some(&sand_pack), &wa_h, 1)[center];
        assert_eq!(wa_dune.material, material::SAND);
        assert_eq!(wa_dune.subtype, 1);

        // Interior Sahara dune (720 m, hyper-arid) -> subtype = 0.
        let sahara_dir = vearth_core::ellipsoid::geodetic_to_ecef(
            31.15_f64.to_radians(),
            (-3.98_f64).to_radians(),
            0.0,
        )
        .normalize();
        let sahara_frame = frame(CellId::from_dir(sahara_dir, 17));
        let sahara_elev = FnElevation(|_, _| 720.0);
        let sahara_sources = Sources::terrain_only(&sahara_elev);
        let sahara_h = heights(&sahara_frame, &sahara_sources);
        let sahara_dune = sample(
            &sahara_frame,
            &sahara_sources,
            Some(&sand_pack),
            &sahara_h,
            1,
        )[center];
        assert_eq!(sahara_dune.material, material::SAND);
        assert_eq!(sahara_dune.subtype, 0);

        // Glacier ice -> subtype = 1; Wetland -> subtype = 1.
        let mut glacier_pack = FeaturePack::empty();
        glacier_pack
            .ground
            .push((GroundKind::Glacier, rings.clone()));
        let glacier = sample(&f, &sources, Some(&glacier_pack), &h, 1)[center];
        assert_eq!(glacier.material, material::ICE);
        assert_eq!(glacier.subtype, 1);

        let mut wetland_pack = FeaturePack::empty();
        wetland_pack.ground.push((GroundKind::Wetland, rings));
        let wetland = sample(&f, &sources, Some(&wetland_pack), &h, 1)[center];
        assert_eq!(wetland.material, material::WETLAND);
        assert_eq!(wetland.subtype, 1);
    }

    #[test]
    fn global_coastal_beaches_preserve_volcanic_white_silica_golden_and_clean_submerged_sand() {
        use vearth_data::vectors::GroundKind;

        let rings = vec![vec![
            [-5_000.0, -5_000.0],
            [5_000.0, -5_000.0],
            [5_000.0, 5_000.0],
            [-5_000.0, 5_000.0],
        ]];
        let mut sand_pack = FeaturePack::empty();
        sand_pack.ground.push((GroundKind::Sand, rings));
        let center = (N / 2) * (N + 1) + N / 2;

        let sample_beach = |lat_deg: f64, lon_deg: f64, elev_m: f32, with_pack: bool| {
            let dir = vearth_core::ellipsoid::geodetic_to_ecef(
                lat_deg.to_radians(),
                lon_deg.to_radians(),
                0.0,
            )
            .normalize();
            let f = frame(CellId::from_dir(dir, 17));
            let elev = FnElevation(|_, _| elev_m);
            let sources = Sources::terrain_only(&elev);
            let h = heights(&f, &sources);
            sample(&f, &sources, with_pack.then_some(&sand_pack), &h, 1)[center]
        };

        // 1. Reynisfjara (Iceland): authentic volcanic black basalt sand, subtype 1.
        let iceland = sample_beach(63.40, -19.04, 0.3, true);
        assert_eq!(iceland.material, material::SAND);
        assert_eq!(iceland.subtype, 1);
        assert!(
            iceland.tint[0] <= 82 && iceland.tint[1] <= 82 && iceland.tint[2] <= 86,
            "Reynisfjara volcanic black sand must stay dark charcoal-basalt: {:?}",
            iceland.tint
        );

        // 2. Whitehaven Beach (Whitsundays): bright white silica sand, subtype 1 even at 0.2 m.
        let whitehaven = sample_beach(-20.28, 149.04, 0.2, true);
        assert_eq!(whitehaven.material, material::SAND);
        assert_eq!(whitehaven.subtype, 1);
        assert!(
            whitehaven.tint[0] >= 215 && whitehaven.tint[1] >= 210 && whitehaven.tint[2] >= 200,
            "Whitehaven must stay bright white silica sand: {:?}",
            whitehaven.tint
        );

        // 3. Santa Monica (semi-arid California beach) & Bondi (golden quartz): subtype 1 golden sand.
        for (name, lat, lon) in [
            ("Santa Monica", 34.01, -118.49),
            ("Bondi", -33.89, 151.27),
            ("Goa", 15.50, 73.76),
        ] {
            let s = sample_beach(lat, lon, 0.4, true);
            assert_eq!(s.material, material::SAND, "{name} should be SAND");
            assert_eq!(
                s.subtype, 1,
                "{name} coastal beach must use subtype 1 (not Sahara mega-dunes)"
            );
            assert!(
                s.tint[0] > s.tint[2] + 35 && s.tint[0] >= 175,
                "{name} should be warm golden/amber sand: {:?}",
                s.tint
            );
        }

        // 4. Submerged shallow sand (`-2.0 m`) off Whitehaven stays bright continuous SAND (sub 1),
        //    never snapping to dark grey `[58, 68, 74]` SEABED at `z < 0`.
        let shallow_whitehaven = sample_beach(-20.28, 149.04, -2.0, false);
        assert_eq!(shallow_whitehaven.material, material::SAND);
        assert_eq!(shallow_whitehaven.subtype, 1);
        assert!(
            shallow_whitehaven.tint[0] >= 210 && shallow_whitehaven.tint[1] >= 205,
            "shallow submerged tropical bed must match white coral sand: {:?}",
            shallow_whitehaven.tint
        );

        // 5. Coastal land corner (`+0.5 m`) adjacent to `-30 m` Mapterhorn ocean sentinel
        //    must stay flat (near-vertical normal, SAND, subtype 1) rather than phantom 70° ROCK.
        let dir = vearth_core::ellipsoid::geodetic_to_ecef(
            (-33.89_f64).to_radians(),
            151.27_f64.to_radians(),
            0.0,
        )
        .normalize();
        let bondi_frame = frame(CellId::from_dir(dir, 17));
        let elev = FnElevation(|_, _| 0.5);
        let sources = Sources::terrain_only(&elev);
        let mut coastal_heights = Vec::new();
        for _z in -1..=N as i32 + 1 {
            for x in -1..=N as i32 + 1 {
                if x > (N / 2) as i32 {
                    coastal_heights.push(-30.0_f32);
                } else {
                    coastal_heights.push(0.5_f32);
                }
            }
        }
        let s = sample(&bondi_frame, &sources, None, &coastal_heights, 1)[center];
        let wn = world_normal(&bondi_frame, s);
        let up = vearth_core::ellipsoid::geodetic_normal(bondi_frame.column_surface(0.5, 0.5).0);
        assert!(
            wn.dot(up) > 0.96,
            "coastal beach next to -30 m ocean sentinel must keep near-vertical smooth normal: dot={}",
            wn.dot(up)
        );
        assert_eq!(
            s.material,
            material::SAND,
            "gentle unmapped beach next to -30 m ocean must become smooth SAND, not ROCK"
        );
        assert_eq!(s.subtype, 1);
    }
}

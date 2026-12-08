//! O(1) spatially queried procedural neon, LED billboard & illuminated skyline
//! districts across 24 world-famous urban spectacle and waterfront hubs.
//!
//! Emits ultra-lean `CITY_LIGHT` geometry directly into the mandatory building
//! mesh (no `record_shadow_unit` calls so `shadow_omissions` stays untouched),
//! using the shared `face_ao` bits `13..=14` material variant contract:
//! - `variant = 1`: Giant LED Media Billboard
//! - `variant = 2`: East-Asian Vertical / Horizontal Neon Blade Sign
//! - `variant = 3`: Architectural Skyscraper Crown & Facade LED Light Show

use glam::DVec2;
use vearth_core::{ellipsoid::MEAN_RADIUS, mesh::MeshBuffers};
use vearth_data::vectors::{Building, BuildingKind, BuildingLandmarkRole, BuildingUse};

use super::{
    FacadeContext, FacadePlane, Projection, apply_finish_variant, city_fixtures, edge_facade,
    emit_quad,
};
use crate::{SurfaceAppearance, material, tier0::BuildingStamp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DistrictStyle {
    MegaBillboard,
    EastAsianNeonCanyon,
    SkylineLedShow,
    MixedNeonBillboard,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct NeonDistrict {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub radius_m: f64,
    pub style: DistrictStyle,
}

/// 24 world-famous urban spectacle, neon canyon, and waterfront skyline districts.
pub(super) const DISTRICTS: [NeonDistrict; 24] = [
    // Tokyo
    NeonDistrict {
        name: "Shinjuku / Kabukicho",
        lat_deg: 35.6938,
        lon_deg: 139.7010,
        radius_m: 950.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    NeonDistrict {
        name: "Shibuya",
        lat_deg: 35.6595,
        lon_deg: 139.7005,
        radius_m: 750.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    NeonDistrict {
        name: "Ginza",
        lat_deg: 35.6717,
        lon_deg: 139.7649,
        radius_m: 850.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    NeonDistrict {
        name: "Akihabara",
        lat_deg: 35.6984,
        lon_deg: 139.7731,
        radius_m: 650.0,
        style: DistrictStyle::EastAsianNeonCanyon,
    },
    NeonDistrict {
        name: "Ikebukuro",
        lat_deg: 35.7295,
        lon_deg: 139.7109,
        radius_m: 700.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    NeonDistrict {
        name: "Roppongi",
        lat_deg: 35.6627,
        lon_deg: 139.7314,
        radius_m: 650.0,
        style: DistrictStyle::SkylineLedShow,
    },
    // Osaka
    NeonDistrict {
        name: "Dotonbori / Namba",
        lat_deg: 34.6687,
        lon_deg: 135.5013,
        radius_m: 800.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    NeonDistrict {
        name: "Umeda",
        lat_deg: 34.7025,
        lon_deg: 135.4960,
        radius_m: 750.0,
        style: DistrictStyle::SkylineLedShow,
    },
    // Hong Kong
    NeonDistrict {
        name: "Victoria Harbour Central / Admiralty / Wan Chai",
        lat_deg: 22.2815,
        lon_deg: 114.1620,
        radius_m: 1800.0,
        style: DistrictStyle::SkylineLedShow,
    },
    NeonDistrict {
        name: "Tsim Sha Tsui",
        lat_deg: 22.2975,
        lon_deg: 114.1722,
        radius_m: 950.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    NeonDistrict {
        name: "Mong Kok / Nathan Rd",
        lat_deg: 22.3193,
        lon_deg: 114.1694,
        radius_m: 900.0,
        style: DistrictStyle::EastAsianNeonCanyon,
    },
    NeonDistrict {
        name: "Causeway Bay",
        lat_deg: 22.2800,
        lon_deg: 114.1845,
        radius_m: 750.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    // New York
    NeonDistrict {
        name: "Times Square / Theater District",
        lat_deg: 40.7580,
        lon_deg: -73.9855,
        radius_m: 650.0,
        style: DistrictStyle::MegaBillboard,
    },
    NeonDistrict {
        name: "Midtown Manhattan Skyline",
        lat_deg: 40.7527,
        lon_deg: -73.9772,
        radius_m: 1600.0,
        style: DistrictStyle::SkylineLedShow,
    },
    // Las Vegas
    NeonDistrict {
        name: "The Strip",
        lat_deg: 36.1147,
        lon_deg: -115.1728,
        radius_m: 2200.0,
        style: DistrictStyle::MegaBillboard,
    },
    NeonDistrict {
        name: "Fremont St",
        lat_deg: 36.1707,
        lon_deg: -115.1440,
        radius_m: 450.0,
        style: DistrictStyle::MegaBillboard,
    },
    // Seoul
    NeonDistrict {
        name: "Myeongdong",
        lat_deg: 37.5636,
        lon_deg: 126.9827,
        radius_m: 650.0,
        style: DistrictStyle::EastAsianNeonCanyon,
    },
    NeonDistrict {
        name: "Gangnam",
        lat_deg: 37.4980,
        lon_deg: 127.0276,
        radius_m: 850.0,
        style: DistrictStyle::MixedNeonBillboard,
    },
    // Shanghai
    NeonDistrict {
        name: "Lujiazui & The Bund",
        lat_deg: 31.2397,
        lon_deg: 121.4950,
        radius_m: 1800.0,
        style: DistrictStyle::SkylineLedShow,
    },
    // Dubai
    NeonDistrict {
        name: "Downtown Burj / Sheikh Zayed Rd",
        lat_deg: 25.1972,
        lon_deg: 55.2744,
        radius_m: 1800.0,
        style: DistrictStyle::SkylineLedShow,
    },
    NeonDistrict {
        name: "Dubai Marina",
        lat_deg: 25.0805,
        lon_deg: 55.1403,
        radius_m: 1200.0,
        style: DistrictStyle::SkylineLedShow,
    },
    // London
    NeonDistrict {
        name: "Piccadilly Circus / Soho",
        lat_deg: 51.5101,
        lon_deg: -0.1340,
        radius_m: 450.0,
        style: DistrictStyle::MegaBillboard,
    },
    // Bangkok
    NeonDistrict {
        name: "Yaowarat",
        lat_deg: 13.7405,
        lon_deg: 100.5095,
        radius_m: 650.0,
        style: DistrictStyle::EastAsianNeonCanyon,
    },
    // Taipei
    NeonDistrict {
        name: "Ximending",
        lat_deg: 25.0422,
        lon_deg: 121.5081,
        radius_m: 600.0,
        style: DistrictStyle::EastAsianNeonCanyon,
    },
];

/// Fast O(1) lookup over the 24 static districts; when districts overlap
/// (e.g. Times Square inside Midtown Manhattan), selects the tightest
/// (smallest radius) district containing `(lat_rad, lon_rad)`.
pub(super) fn district_at_rad(lat_rad: f64, lon_rad: f64) -> Option<&'static NeonDistrict> {
    if !lat_rad.is_finite() || !lon_rad.is_finite() {
        return None;
    }
    let lat_deg = lat_rad.to_degrees();
    let lon_deg = lon_rad.to_degrees();
    // Fast global latitude band reject (all 24 districts lie in 13°..52° N).
    if !(13.0..=52.0).contains(&lat_deg) {
        return None;
    }
    let cos_lat = lat_rad.cos().abs().max(0.1);
    let mut best: Option<&'static NeonDistrict> = None;
    for d in &DISTRICTS {
        // Quick ~0.03 deg coarse box reject (~3.3 km).
        if (lat_deg - d.lat_deg).abs() > 0.03 || (lon_deg - d.lon_deg).abs() > 0.04 {
            continue;
        }
        let dy = (lat_deg - d.lat_deg).to_radians() * MEAN_RADIUS;
        let dx = (lon_deg - d.lon_deg).to_radians() * MEAN_RADIUS * cos_lat;
        if dx * dx + dy * dy <= d.radius_m * d.radius_m {
            if best.is_none_or(|cur| d.radius_m < cur.radius_m) {
                best = Some(d);
            }
        }
    }
    best
}

/// Outward attachment radius (in metres) required so procedural neon blade
/// signs and billboards crossing cell seams keep their parent building admitted.
pub(super) fn attachment_radius_m(
    seed: u64,
    height_m: f32,
    lat_rad: f64,
    lon_rad: f64,
    level: u8,
) -> f64 {
    // Seed 0 is reserved for synthetic/unowned buildings; never pad unrelated
    // fixtures outside catalog ownership.
    if level < 14 || seed == 0 || !height_m.is_finite() || height_m < 10.0 {
        return 0.0;
    }
    let Some(district) = district_at_rad(lat_rad, lon_rad) else {
        return 0.0;
    };
    if level < 16 {
        return if height_m >= 65.0 { 0.28 } else { 0.0 };
    }
    match district.style {
        DistrictStyle::EastAsianNeonCanyon | DistrictStyle::MixedNeonBillboard
            if height_m <= 65.0 =>
        {
            2.25
        }
        DistrictStyle::MegaBillboard
        | DistrictStyle::SkylineLedShow
        | DistrictStyle::MixedNeonBillboard => 0.28,
        DistrictStyle::EastAsianNeonCanyon => 0.20,
    }
}

fn mix(mut state: u64) -> u64 {
    state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^ (state >> 31)
}

const BILLBOARD_PALETTE: [[u8; 3]; 8] = [
    [68, 226, 255],  // electric cyan
    [255, 64, 168],  // hot magenta
    [255, 198, 56],  // golden amber
    [255, 76, 62],   // vivid vermilion
    [118, 162, 255], // sapphire blue
    [98, 246, 178],  // jade mint
    [255, 128, 48],  // neon tangerine
    [244, 246, 255], // crisp media white
];

const NEON_CANYON_PALETTE: [[u8; 3]; 8] = [
    [10, 224, 255],  // electric cyan
    [255, 22, 138],  // hot magenta
    [255, 44, 20],   // neon vermilion
    [255, 196, 16],  // blazing gold
    [22, 248, 128],  // electric jade
    [255, 96, 18],   // neon tangerine
    [164, 48, 255],  // electric violet
    [250, 240, 225], // crisp warm neon white
];

const SKYLINE_LED_PALETTE: [[u8; 3]; 6] = [
    [12, 218, 255], // electric cyan
    [48, 118, 255], // royal sapphire
    [245, 36, 168], // vibrant magenta
    [255, 192, 48], // warm champagne gold
    [24, 238, 148], // emerald
    [152, 62, 255], // neon violet
];

/// Append ultra-lean procedural neon blade signs, LED media billboards, or
/// skyscraper skyline LED accents for buildings inside one of the 24 districts.
#[allow(clippy::too_many_arguments)]
pub(super) fn append(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    source: &Building,
    stamp: &BuildingStamp,
    boundary: &[[DVec2; 2]],
    context: &FacadeContext,
    floor: f64,
    eave: f64,
    simple: bool,
    coarse: bool,
) {
    let level = projection.frame.addr.cell.level;
    if simple
        || level < 14
        || source.seed == 0
        || !stamp.night_eligible
        || !stamp.facade_openings
        || source.kind == BuildingKind::RoofOnly
        || source.landmark_role != BuildingLandmarkRole::None
        || matches!(
            source.use_kind,
            BuildingUse::Industrial | BuildingUse::Utility
        )
        || city_fixtures::has_fixtures(source.seed)
        || eave - floor < 10.0
    {
        return;
    }
    // Coarse skyline LODs (level 14..=15) only emit ultra-lean crown/corner LED
    // shows on tall waterfront/CBD towers so Victoria Harbour, Dubai, and Midtown
    // shine across 1.5..3 km views with negligible vertex cost.
    let skyline_only = coarse || level < 16;
    if skyline_only && (source.height_m < 65.0 || eave - floor < 28.0) {
        return;
    }

    let (lat_rad, lon_rad) = source.location_rad.map_or_else(
        || {
            let mid = boundary
                .first()
                .map_or(DVec2::ZERO, |e| (e[0] + e[1]) * 0.5);
            projection.latlon(mid)
        },
        |[lt, ln]| (lt, ln),
    );
    let Some(district) = district_at_rad(lat_rad, lon_rad) else {
        return;
    };

    let h = mix(source.seed ^ 0x4e45_4f4e_4449_5354);
    let is_residential = source.use_kind == BuildingUse::Residential;
    let is_tall_tower = source.height_m >= 55.0 && eave - floor >= 24.0;

    // Collect qualifying original source edges (sorted longest first so signs
    // prefer prominent street-facing elevations, capped to avoid excess work).
    let mut edges: Vec<([DVec2; 2], f64)> = boundary
        .iter()
        .filter_map(|&edge| {
            let len = edge[0].distance(edge[1]);
            if len < 4.0 {
                return None;
            }
            let mid = (edge[0] + edge[1]) * 0.5;
            if edge_facade(&source.rings, mid).edge_distance_m > 0.01 {
                return None;
            }
            Some((edge, len))
        })
        .collect();
    if edges.is_empty() {
        return;
    }
    edges.sort_by(|a, b| b.1.total_cmp(&a.1));

    // 1. SkylineLedShow (`variant = 3`) on tall landmark towers:
    // Curated density avoids Tron-like outline spam while making Victoria
    // Harbour, Shanghai Bund, Dubai, and Midtown crowns shine authentically.
    let is_nyc_midtown = district.name == "Midtown Manhattan Skyline";
    let min_led_h = if is_nyc_midtown { 105.0 } else { 75.0 };
    let wants_skyline_led = is_tall_tower
        && source.height_m >= min_led_h
        && match district.style {
            DistrictStyle::SkylineLedShow if is_nyc_midtown => (h % 100) < 28,
            DistrictStyle::SkylineLedShow => (h % 100) < 42,
            DistrictStyle::MixedNeonBillboard | DistrictStyle::MegaBillboard => (h % 100) < 24,
            DistrictStyle::EastAsianNeonCanyon => (h % 100) < 16,
        };
    if wants_skyline_led {
        emit_skyline_led_show(
            projection,
            mesh,
            &edges,
            context,
            floor,
            eave,
            h,
            skyline_only,
            is_nyc_midtown,
        );
    }

    // Coarse skyline LODs stop after crown/corner LED accents; never hang
    // street-level commercial billboards or neon canyons on residential/upper parts.
    if skyline_only || source.min_height_m > 0.0 || (is_residential && !is_tall_tower) {
        return;
    }

    // 2. MegaBillboard (`variant = 1`): 1-2 framed LED screens on wide walls.
    let wants_billboard = eave - floor >= 12.0
        && match district.style {
            DistrictStyle::MegaBillboard => (h % 100) < 82,
            DistrictStyle::MixedNeonBillboard => (h % 100) < 52,
            DistrictStyle::EastAsianNeonCanyon => (h % 100) < 22,
            DistrictStyle::SkylineLedShow => false,
        };
    if wants_billboard {
        let max_boards = if district.style == DistrictStyle::MegaBillboard {
            2
        } else {
            1
        };
        emit_mega_billboards(
            projection,
            mesh,
            &edges,
            context,
            floor,
            eave,
            h ^ 0x4249_4c4c,
            max_boards,
        );
    }

    // 3. EastAsianNeonCanyon (`variant = 2`): 1-3 projecting vertical blade
    // signs + horizontal ground-floor fascia neon bar.
    let wants_neon_canyon = source.height_m <= 65.0
        && match district.style {
            DistrictStyle::EastAsianNeonCanyon => (h % 100) < 85,
            DistrictStyle::MixedNeonBillboard => (h % 100) < 68,
            DistrictStyle::MegaBillboard | DistrictStyle::SkylineLedShow => false,
        };
    if wants_neon_canyon {
        emit_neon_canyon_signs(
            projection,
            mesh,
            &edges,
            context,
            floor,
            eave,
            h ^ 0x4e45_4f4e,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_mega_billboards(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    edges: &[([DVec2; 2], f64)],
    context: &FacadeContext,
    floor: f64,
    eave: f64,
    seed: u64,
    max_boards: usize,
) {
    let steel = SurfaceAppearance {
        material: material::STEEL,
        tint: [22, 26, 32],
    };
    let avail_h = eave - floor;
    let mut emitted = 0usize;
    for (idx, &(edge, len)) in edges.iter().enumerate() {
        if emitted >= max_boards || len < 10.0 {
            break;
        }
        let dir = (edge[1] - edge[0]) / len;
        let plane = FacadePlane {
            shadow_units: None,
            projection,
            origin: edge[0],
            direction: dir,
            outward: DVec2::new(dir.y, -dir.x),
        };
        let sub = mix(seed ^ ((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let width = (6.0 + ((sub >> 4) % 121) as f64 * 0.1).min(len * 0.72);
        let height = (5.0 + ((sub >> 12) % 91) as f64 * 0.1).min((avail_h - 4.2) * 0.62);
        if width < 5.5 || height < 4.2 {
            continue;
        }
        let cx = len * 0.5;
        let x = [cx - width * 0.5, cx + width * 0.5];
        let y0 = (floor + 3.8 + ((sub >> 20) % 45) as f64 * 0.1).min(eave - height - 0.6);
        let y = [y0, y0 + height];
        if y[0] < floor + 3.0 || !plane.clear(context, x, y, 0.24) {
            continue;
        }
        // Dark steel backing frame (4 verts).
        let fx = [(x[0] - 0.18).max(0.05), (x[1] + 0.18).min(len - 0.05)];
        let fy = [y[0] - 0.18, (y[1] + 0.18).min(eave - 0.1)];
        plane.quad(mesh, fx, fy, 0.09, steel);
        // Illuminated LED media screen (4 verts, CITY_LIGHT variant 1).
        let primary = SurfaceAppearance {
            material: material::CITY_LIGHT,
            tint: BILLBOARD_PALETTE[(sub as usize) % BILLBOARD_PALETTE.len()],
        };
        let first = mesh.vertices.len();
        plane.quad(mesh, x, y, 0.12, primary);
        apply_finish_variant(&mut mesh.vertices[first..], 1);
        emitted += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_neon_canyon_signs(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    edges: &[([DVec2; 2], f64)],
    context: &FacadeContext,
    floor: f64,
    eave: f64,
    seed: u64,
) {
    let steel = SurfaceAppearance {
        material: material::STEEL,
        tint: [26, 30, 36],
    };
    let avail_h = eave - floor;
    let mut blades_emitted = 0usize;
    let mut fascia_emitted = false;
    let max_blades = 2 + ((seed >> 3) % 3) as usize; // 2..=4 blade signs

    for (idx, &(edge, len)) in edges.iter().take(3).enumerate() {
        let dir = (edge[1] - edge[0]) / len;
        let plane = FacadePlane {
            shadow_units: None,
            projection,
            origin: edge[0],
            direction: dir,
            outward: DVec2::new(dir.y, -dir.x),
        };
        let sub = mix(seed ^ ((idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95)));

        // Horizontal ground-floor fascia neon bar (1 quad = 4 verts, variant 2).
        if !fascia_emitted && len >= 5.0 && avail_h >= 6.0 {
            let fx = [0.45, (len - 0.45).min(14.0)];
            let fy = [floor + 3.25, floor + 3.85];
            if fx[1] > fx[0] + 2.5 && plane.clear(context, fx, fy, 0.20) {
                let fascia = SurfaceAppearance {
                    material: material::CITY_LIGHT,
                    tint: NEON_CANYON_PALETTE[((sub >> 8) as usize) % NEON_CANYON_PALETTE.len()],
                };
                let first = mesh.vertices.len();
                plane.quad(mesh, fx, fy, 0.12, fascia);
                apply_finish_variant(&mut mesh.vertices[first..], 2);
                fascia_emitted = true;
            }
        }

        // Projecting double-sided vertical neon blade signs (16 verts each, variant 2).
        let slots: &[f64] = if len >= 11.0 { &[0.22, 0.78] } else { &[0.50] };
        for (slot_idx, &frac) in slots.iter().enumerate() {
            if blades_emitted >= max_blades {
                break;
            }
            let bsub = mix(sub ^ ((slot_idx as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb)));
            let proj_m = 1.15 + ((bsub >> 5) % 86) as f64 * 0.01; // 1.15..2.00 m
            let blade_h = (5.0 + ((bsub >> 13) % 91) as f64 * 0.1).min(avail_h - 4.2);
            if blade_h < 3.5 {
                continue;
            }
            let cx = (len * frac).clamp(0.8, len - 0.8);
            let half_t = 0.06;
            let bx = [cx - half_t, cx + half_t];
            let y0 = (floor + 3.6 + ((bsub >> 21) % 30) as f64 * 0.1).min(eave - blade_h - 0.5);
            let by = [y0, y0 + blade_h];
            let d0 = 0.14;
            let d1 = d0 + proj_m;
            if by[0] < floor + 3.2 || !plane.clear(context, [cx - 0.25, cx + 0.25], by, d1 + 0.08) {
                continue;
            }
            let neon = SurfaceAppearance {
                material: material::CITY_LIGHT,
                tint: NEON_CANYON_PALETTE[(bsub as usize) % NEON_CANYON_PALETTE.len()],
            };
            let corners = [
                (bx[0], by[0]),
                (bx[1], by[0]),
                (bx[1], by[1]),
                (bx[0], by[1]),
            ];
            let front = corners.map(|(x, y)| plane.point(x, y, d1));
            let back = corners.map(|(x, y)| plane.point(x, y, d0));

            // Two broad double-sided neon faces (+dir and -dir, 8 verts total, variant 2).
            let first_neon = mesh.vertices.len();
            emit_quad(mesh, [back[1], back[2], front[2], front[1]], neon, false);
            emit_quad(mesh, [back[3], back[0], front[0], front[3]], neon, false);
            apply_finish_variant(&mut mesh.vertices[first_neon..], 2);

            // Outer cap + top cap (dark steel housing, 8 verts total -> 16 verts/blade).
            emit_quad(mesh, front, steel, false);
            emit_quad(mesh, [back[2], back[3], front[3], front[2]], steel, true);

            blades_emitted += 1;
        }
        if blades_emitted >= max_blades {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_skyline_led_show(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    edges: &[([DVec2; 2], f64)],
    context: &FacadeContext,
    floor: f64,
    eave: f64,
    seed: u64,
    coarse_skyline: bool,
    classic_crown_only: bool,
) {
    let height = eave - floor;
    const CLASSIC_CROWN_PALETTE: [[u8; 3]; 3] = [
        [255, 206, 118], // warm champagne gold
        [244, 236, 218], // soft architectural ivory
        [255, 182, 86],  // classic Art Deco amber
    ];
    let primary = SurfaceAppearance {
        material: material::CITY_LIGHT,
        tint: if classic_crown_only {
            CLASSIC_CROWN_PALETTE[(seed as usize) % CLASSIC_CROWN_PALETTE.len()]
        } else {
            SKYLINE_LED_PALETTE[(seed as usize) % SKYLINE_LED_PALETTE.len()]
        },
    };
    let secondary = SurfaceAppearance {
        material: material::CITY_LIGHT,
        tint: SKYLINE_LED_PALETTE[((seed >> 8) as usize) % SKYLINE_LED_PALETTE.len()],
    };

    // Emit sleek top crown ribbon (+ vertical corner fins on Asian/Gulf LED
    // shows, never Tron outlines on classic Midtown NYC skyscrapers).
    let mut emitted_edges = 0usize;
    let ribbon_h = if coarse_skyline { 1.45 } else { 0.90 };
    let fin_w = if coarse_skyline { 0.68 } else { 0.40 };
    for &(edge, len) in edges.iter().take(4) {
        if emitted_edges >= 2 || len < 8.0 {
            break;
        }
        let dir = (edge[1] - edge[0]) / len;
        let plane = FacadePlane {
            shadow_units: None,
            projection,
            origin: edge[0],
            direction: dir,
            outward: DVec2::new(dir.y, -dir.x),
        };
        let ribbon_y = [eave - 0.65 - ribbon_h, eave - 0.65];
        let fin_y = [floor + height * 0.35, eave - 0.65];
        if ribbon_y[0] <= floor + 6.0 {
            continue;
        }
        let first = mesh.vertices.len();
        // Horizontal crown LED ribbon (4 verts).
        let rx = [0.25, len - 0.25];
        if rx[1] > rx[0] + 2.0 && plane.clear(context, rx, ribbon_y, 0.24) {
            plane.quad(mesh, rx, ribbon_y, 0.18, primary);
        }
        // Vertical corner LED accent fins on ~55% of waterfront Asian/Gulf LED towers.
        if !classic_crown_only && ((seed >> 16) % 100) < 55 {
            for fx in [[0.20, 0.20 + fin_w], [len - 0.20 - fin_w, len - 0.20]] {
                if fx[1] > fx[0] + 0.1 && plane.clear(context, fx, fin_y, 0.24) {
                    plane.quad(mesh, fx, fin_y, 0.18, secondary);
                }
            }
        }
        if mesh.vertices.len() > first {
            apply_finish_variant(&mut mesh.vertices[first..], 3);
            emitted_edges += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::{
        cell::{CellId, ChunkAddr},
        ellipsoid,
        frame::ChunkFrame,
    };

    #[test]
    fn all_24_districts_resolve_and_overlapping_cores_prefer_tightest() {
        assert_eq!(DISTRICTS.len(), 24);
        for d in &DISTRICTS {
            let hit = district_at_rad(d.lat_deg.to_radians(), d.lon_deg.to_radians())
                .unwrap_or_else(|| panic!("{} did not match its own center", d.name));
            assert_eq!(hit.name, d.name);
        }
        // Times Square lies inside Midtown Manhattan Skyline; tightest radius wins.
        let ts = district_at_rad(40.7580_f64.to_radians(), (-73.9855_f64).to_radians()).unwrap();
        assert_eq!(ts.style, DistrictStyle::MegaBillboard);
        // Outside all districts (rural ocean / Alps) returns None.
        assert!(district_at_rad(46.593_f64.to_radians(), 7.909_f64.to_radians()).is_none());
    }

    #[test]
    fn procedural_neon_districts_emit_lean_variant_tagged_city_lights() {
        for (name, lat, lon, height, expected_variant) in [
            ("Times Square", 40.7580_f64, -73.9855_f64, 30.0_f32, 1_u32),
            ("Mong Kok", 22.3193_f64, 114.1694_f64, 24.0_f32, 2_u32),
            (
                "Victoria Harbour",
                22.2815_f64,
                114.1620_f64,
                120.0_f32,
                3_u32,
            ),
        ] {
            let cell = CellId::from_dir(
                ellipsoid::geodetic_to_ecef(lat.to_radians(), lon.to_radians(), 0.0).normalize(),
                18,
            );
            let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
            let (clat, clon) = frame.column_latlon(0.5, 0.5);
            let projection = Projection {
                frame: &frame,
                lat: clat,
                lon: clon,
            };
            let rings = vec![vec![
                [-10.0_f32, -10.0],
                [10.0, -10.0],
                [10.0, 10.0],
                [-10.0, 10.0],
            ]];
            let boundary = [
                [DVec2::new(-10.0, -10.0), DVec2::new(10.0, -10.0)],
                [DVec2::new(10.0, -10.0), DVec2::new(10.0, 10.0)],
                [DVec2::new(10.0, 10.0), DVec2::new(-10.0, 10.0)],
                [DVec2::new(-10.0, 10.0), DVec2::new(-10.0, -10.0)],
            ];
            let context = FacadeContext::from_sources(&rings, &[], &[], 10.0);
            let mut found = false;
            for seed in 1..24_u64 {
                let source = Building {
                    location_rad: Some([lat.to_radians(), lon.to_radians()]),
                    rings: rings.clone(),
                    height_m: height,
                    min_height_m: 0.0,
                    seed,
                    kind: BuildingKind::Building,
                    roof_shape: Some(vearth_data::vectors::RoofShape::Flat),
                    use_kind: BuildingUse::Commercial,
                    landmark_role: BuildingLandmarkRole::None,
                };
                let stamp = BuildingStamp {
                    source_index: Some(0),
                    parent_index: None,
                    facade_openings: true,
                    min_h: 0.0,
                    height,
                    lidar: false,
                    top_geo: f32::NAN,
                    seed,
                    building_kind: BuildingKind::Building,
                    source_total_height: height,
                    night_eligible: true,
                    facade_style: crate::tier0::FacadeStyle::Office,
                    tall_style: None,
                    highrise: (height >= 36.0).then_some(crate::highrise::System::ClearOffice),
                    design: Default::default(),
                    roof_shape: Some(vearth_data::vectors::RoofShape::Flat),
                    roof_height_m: None,
                    facade: crate::tier0::FacadeStamp {
                        boundary: false,
                        corner: false,
                        edge: 0,
                        along_m: 0.0,
                        length_m: 20.0,
                        edge_distance_m: 0.0,
                    },
                };
                let mut mesh = MeshBuffers::default();
                append(
                    &projection,
                    &mut mesh,
                    &source,
                    &stamp,
                    &boundary,
                    &context,
                    10.0,
                    10.0 + f64::from(height),
                    false,
                    false,
                );
                if mesh.vertices.is_empty() {
                    continue;
                }
                assert!(
                    mesh.vertices.len() <= 80,
                    "{name} sign mesh bloated: {} verts",
                    mesh.vertices.len()
                );
                let has_expected = mesh.vertices.iter().any(|v| {
                    ((v.face_ao >> 5) & 255) == u32::from(material::CITY_LIGHT)
                        && ((v.face_ao >> 13) & 3) == expected_variant
                });
                if has_expected {
                    found = true;
                    break;
                }
            }
            assert!(
                found,
                "{name} must emit CITY_LIGHT variant {expected_variant}"
            );
        }
    }
}

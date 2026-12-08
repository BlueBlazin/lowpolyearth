//! Procedural 3D architectural landmark superstructures:
//! - Church spires, belfry towers, and Alpine onion cupolas
//! - Classical, Islamic, and Cycladic (Santorini cobalt-blue) domes & minarets
//! - Tiered East Asian curved-eave pagodas and *irimoya* temples
//! - 8-idiom sleek modern skyscraper crowns, spires & helipad setbacks
//!
//! All geometry is emitted directly into the mandatory building `mesh` (with no
//! `record_shadow_unit` calls) so silhouettes survive far LODs and cast crisp
//! directional shadows while keeping `shadow_omissions` untouched.

use glam::{DVec2, DVec3};
use vearth_core::mesh::MeshBuffers;
use vearth_data::vectors::{
    Building, BuildingLandmarkRole, BuildingUse, LandmarkHint, LandmarkHintKind, RoofShape,
};

use super::{
    FlatRoof, Footprint, Projection, RoofField, apply_finish_variant, bounds, emit_quad,
    emit_triangle, facade_trim, rings_area_m2,
};
use crate::{SurfaceAppearance, material, tier0::BuildingStamp};

/// Reserve vertical headroom inside `top` for a whole-building or apex-part
/// skyscraper crown so every vertex stays strictly inside `[floor, top]`.
pub(super) fn skyscraper_crown_reserve_m(
    source: &Building,
    stamp: &BuildingStamp,
    has_flat_roof: bool,
    coarse: bool,
    is_apex_part: bool,
    is_helipad_roof: bool,
) -> f64 {
    if coarse || stamp.lidar || !has_flat_roof || is_helipad_roof || stamp.highrise.is_none() {
        return 0.0;
    }
    if source.kind.is_part() {
        if !is_apex_part || source.height_m < 60.0 || (source.height_m - source.min_height_m) < 12.0
        {
            return 0.0;
        }
    } else if source.height_m < 55.0 {
        return 0.0;
    }
    let h = f64::from(source.height_m);
    match source.seed % 8 {
        0 => (h * 0.10).clamp(6.5, 15.0),  // Art Deco ziggurat + spire
        1 => (h * 0.065).clamp(4.5, 9.5),  // Faceted glass lantern
        2 => (h * 0.075).clamp(5.0, 10.5), // Sloped glass wedge
        3 => (h * 0.11).clamp(7.5, 16.0),  // Twin broadcast spires + beacons
        4 => (h * 0.075).clamp(5.5, 11.5), // Open sky-portal frame
        5 => (h * 0.055).clamp(4.0, 7.5),  // Louvered screen + corner fins + beacon
        6 => (h * 0.038).clamp(2.8, 5.2),  // Setback helipad deck + corner beacons
        _ => (h * 0.10).clamp(6.5, 14.5),  // Vertical architectural fin crown + spire
    }
}

/// Emit any matching procedural landmark superstructure into `mesh`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_landmark_superstructure(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    domain: &Footprint<'_>,
    roof: &RoofField,
    flat_roof: Option<FlatRoof>,
    source: &Building,
    stamp: &BuildingStamp,
    hints: &[LandmarkHint],
    floor: f64,
    eave: f64,
    top: f64,
    simple: bool,
    coarse: bool,
    is_apex_part: bool,
    is_helipad_roof: bool,
) {
    if simple || coarse || stamp.lidar {
        return;
    }
    if source.kind.is_part() && !is_apex_part {
        return;
    }
    let Some((lo, hi)) = bounds(&source.rings) else {
        return;
    };
    let span = hi - lo;
    let short_span = span.x.min(span.y);
    let long_span = span.x.max(span.y);
    if !short_span.is_finite() || short_span < 3.0 {
        return;
    }
    let area = rings_area_m2(&source.rings);
    let aspect = long_span / short_span.max(0.1);
    let center = interior_center(domain, lo, hi);
    let (lat_deg, lon_deg) = location_deg(projection, source, center);
    let matched_hint = match_landmark_hint(hints, domain, lo, hi, area);

    // 1. Sleek 8-idiom skyscraper crowns for tall whole towers and apex Parts.
    let crown_height_ok = if source.kind.is_part() {
        is_apex_part && source.height_m >= 60.0 && (source.height_m - source.min_height_m) >= 12.0
    } else {
        source.height_m >= 55.0
    };
    if !is_helipad_roof
        && stamp.highrise.is_some()
        && crown_height_ok
        && let Some(flat) = flat_roof
        && flat.top - flat.deck >= 2.2
    {
        emit_skyscraper_crown(
            projection, mesh, domain, source, stamp, flat, center, lo, hi, lat_deg, lon_deg,
        );
        return;
    }
    if source.kind.is_part() {
        return;
    }

    // 2. East Asian pagodas & swept-eave temples.
    let in_east_asia = (20.0..=46.5).contains(&lat_deg) && (100.0..=146.5).contains(&lon_deg);
    let is_east_asian_temple = source.landmark_role == BuildingLandmarkRole::Temple
        || matched_hint == Some(LandmarkHintKind::EastAsianTemple)
        || (in_east_asia
            && stamp.design.expression >= 96
            && crate::architecture_styles::ArchitectureStyle::profile(stamp.design.style).roofline
                == crate::architecture_styles::Roofline::TieredHip
            && area <= 900.0
            && source.use_kind == BuildingUse::Civic);
    if is_east_asian_temple && in_east_asia {
        emit_east_asian_temple(
            projection, mesh, domain, roof, source, stamp, center, short_span, long_span, area,
            aspect, eave,
        );
        return;
    }

    // 3. Classical, Islamic, and Cycladic (Santorini) domes.
    let in_aegean = (34.5..=41.5).contains(&lat_deg) && (19.5..=29.5).contains(&lon_deg);
    let in_cyclades = (35.2..=38.2).contains(&lat_deg) && (23.5..=27.0).contains(&lon_deg);
    let is_mosque = source.landmark_role == BuildingLandmarkRole::Mosque
        || matched_hint == Some(LandmarkHintKind::IslamicMosque);
    let is_church = source.landmark_role == BuildingLandmarkRole::Church
        || matched_hint == Some(LandmarkHintKind::ChristianChurch);
    let explicit_dome = matches!(source.roof_shape, Some(RoofShape::Dome | RoofShape::Onion));

    if is_mosque || explicit_dome || (is_church && in_aegean) {
        let dome_style = if is_mosque {
            DomeStyle::Mosque
        } else if in_cyclades || (is_church && in_aegean) {
            DomeStyle::CycladicBlue
        } else {
            DomeStyle::ClassicalCopper
        };
        let cap_height = if explicit_dome && !is_mosque && !is_church {
            Some(top)
        } else {
            None
        };
        emit_dome_superstructure(
            projection, mesh, domain, source, center, lo, hi, short_span, eave, cap_height,
            dome_style,
        );
        return;
    }

    // 4. Church spires, belfry towers, and Alpine onion cupolas.
    let tall_civic_tower = source.use_kind == BuildingUse::Civic
        && area < 120.0
        && (top - floor) >= 16.0
        && source.landmark_role == BuildingLandmarkRole::None;
    if is_church || tall_civic_tower {
        let alpine_onion = (45.5..=49.2).contains(&lat_deg) && (6.5..=16.5).contains(&lon_deg);
        emit_church_spire(
            projection,
            mesh,
            domain,
            roof,
            source,
            center,
            short_span,
            long_span,
            area,
            eave,
            alpine_onion,
        );
    }
}

fn location_deg(projection: &Projection<'_>, source: &Building, center: DVec2) -> (f64, f64) {
    let (lat, lon) = source
        .location_rad
        .map_or_else(|| projection.latlon(center), |[lt, ln]| (lt, ln));
    (lat.to_degrees(), lon.to_degrees())
}

fn interior_center(domain: &Footprint<'_>, lo: DVec2, hi: DVec2) -> DVec2 {
    let mid = (lo + hi) * 0.5;
    if domain.contains(mid) {
        return mid;
    }
    for gy in 0..5 {
        for gx in 0..5 {
            let p = lo + (hi - lo) * DVec2::new((gx as f64 + 0.5) / 5.0, (gy as f64 + 0.5) / 5.0);
            if domain.contains(p) {
                return p;
            }
        }
    }
    mid
}

fn match_landmark_hint(
    hints: &[LandmarkHint],
    domain: &Footprint<'_>,
    lo: DVec2,
    hi: DVec2,
    area: f64,
) -> Option<LandmarkHintKind> {
    let margin = if area <= 420.0 { 6.0 } else { 2.0 };
    for hint in hints {
        if !matches!(
            hint.kind,
            LandmarkHintKind::ChristianChurch
                | LandmarkHintKind::IslamicMosque
                | LandmarkHintKind::EastAsianTemple
        ) {
            continue;
        }
        let p = DVec2::new(f64::from(hint.point[0]), f64::from(hint.point[1]));
        if p.x < lo.x - margin || p.x > hi.x + margin || p.y < lo.y - margin || p.y > hi.y + margin
        {
            continue;
        }
        if domain.contains(p) {
            return Some(hint.kind);
        }
        let mid = (lo + hi) * 0.5;
        if p.distance(mid) <= (hi - lo).length() * 0.5 + margin {
            return Some(hint.kind);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 1. Church Spires & Bell Towers (including Alpine onion cupolas)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn emit_church_spire(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    domain: &Footprint<'_>,
    roof: &RoofField,
    source: &Building,
    center: DVec2,
    short_span: f64,
    long_span: f64,
    area: f64,
    eave: f64,
    alpine_onion: bool,
) {
    let dir = roof.direction.normalize_or_zero();
    let dir = if dir == DVec2::ZERO { DVec2::X } else { dir };
    let perp = DVec2::new(-dir.y, dir.x);

    // On a church nave, anchor the tower toward one end along the nave axis;
    // on a compact tower footprint, center directly on the footprint.
    let tower_center = if area >= 120.0 {
        let candidate = center + dir * (long_span * 0.24);
        if domain.contains(candidate) {
            candidate
        } else {
            let alt = center - dir * (long_span * 0.24);
            if domain.contains(alt) { alt } else { center }
        }
    } else {
        center
    };

    let belfry_w = (short_span * 0.42).clamp(2.4, 6.2);
    let half_w = belfry_w * 0.5;
    let belfry_h = 5.5 + ((source.seed >> 4) % 36) as f64 * 0.1; // 5.5..9.0m
    let base_y = eave - 0.35;
    let belfry_top = eave + belfry_h;

    let stone = SurfaceAppearance {
        material: material::WEATHERED_LIMESTONE,
        tint: [168, 162, 148],
    };
    let stone_trim = SurfaceAppearance {
        material: material::WEATHERED_LIMESTONE,
        tint: [192, 186, 172],
    };
    let louver = SurfaceAppearance {
        material: material::WINDOW,
        tint: [34, 38, 44],
    };
    let spire_mat = if (source.seed >> 9) & 1 == 0 || alpine_onion {
        SurfaceAppearance {
            material: material::METAL_ROOF,
            tint: [92, 136, 118], // verdigris copper
        }
    } else {
        SurfaceAppearance {
            material: material::SLATE_ROOF,
            tint: [68, 76, 84],
        }
    };
    let finial_mat = SurfaceAppearance {
        material: material::STEEL,
        tint: [52, 56, 62],
    };

    // Square belfry shaft.
    emit_oriented_box(
        projection,
        mesh,
        tower_center,
        dir,
        perp,
        half_w,
        half_w,
        base_y,
        belfry_top,
        stone,
        true,
    );

    // 4 recessed-look dark louvered sound-openings near top of belfry.
    let louvre_y0 = belfry_top - belfry_h * 0.48;
    let louvre_y1 = belfry_top - 0.85;
    let louvre_hw = (half_w * 0.34).clamp(0.32, 0.85);
    if louvre_y1 > louvre_y0 + 0.4 {
        for (axis_u, axis_n) in [(dir, -perp), (perp, dir), (-dir, perp), (-perp, -dir)] {
            let face_c = tower_center + axis_n * (half_w + 0.03);
            let p0 = face_c - axis_u * louvre_hw;
            let p1 = face_c + axis_u * louvre_hw;
            let mid_top = face_c;
            // Rectangular base + pointed arch head (3 tris per face).
            let arch_spring = louvre_y1 - louvre_hw * 0.65;
            emit_quad(
                mesh,
                [
                    projection.point(p0, louvre_y0),
                    projection.point(p1, louvre_y0),
                    projection.point(p1, arch_spring),
                    projection.point(p0, arch_spring),
                ],
                louver,
                false,
            );
            emit_triangle(
                mesh,
                [
                    projection.point(p0, arch_spring),
                    projection.point(p1, arch_spring),
                    projection.point(mid_top, louvre_y1),
                ],
                louver,
                false,
            );
        }
    }

    // Projecting cornice collar.
    let collar_hw = half_w + 0.22;
    let collar_top = belfry_top + 0.30;
    emit_oriented_box(
        projection,
        mesh,
        tower_center,
        dir,
        perp,
        collar_hw,
        collar_hw,
        belfry_top - 0.05,
        collar_top,
        stone_trim,
        true,
    );

    // Spire or Alpine onion cupola.
    let apex_y = if alpine_onion {
        let onion_h = 6.5 + ((source.seed >> 12) % 35) as f64 * 0.1;
        let r0 = half_w * 0.88;
        let profile = [
            (0.00, r0 * 0.85),
            (0.18, r0 * 1.18),
            (0.40, r0 * 1.10),
            (0.62, r0 * 0.56),
            (0.82, r0 * 0.22),
        ];
        emit_lathe_dome(
            projection,
            mesh,
            tower_center,
            collar_top,
            onion_h,
            &profile,
            8,
            spire_mat,
        );
        collar_top + onion_h
    } else {
        let spire_h = 8.0 + ((source.seed >> 12) % 75) as f64 * 0.1; // 8.0..15.5m
        let r_base = half_w * 0.92;
        emit_octagonal_spire(
            projection,
            mesh,
            tower_center,
            collar_top,
            collar_top + spire_h,
            r_base,
            spire_mat,
        );
        collar_top + spire_h
    };

    // Thin cross finial at the apex.
    emit_cross_finial(
        projection,
        mesh,
        tower_center,
        dir,
        apex_y,
        1.65,
        finial_mat,
    );
}

// ---------------------------------------------------------------------------
// 2. Classical, Islamic, and Cycladic (Santorini) Domes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum DomeStyle {
    CycladicBlue,
    ClassicalCopper,
    Mosque,
}

#[allow(clippy::too_many_arguments)]
fn emit_dome_superstructure(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    domain: &Footprint<'_>,
    source: &Building,
    center: DVec2,
    lo: DVec2,
    hi: DVec2,
    short_span: f64,
    eave: f64,
    cap_height: Option<f64>,
    style: DomeStyle,
) {
    let radius = (short_span * 0.38).clamp(2.0, 9.0);
    let mut drum_h = (radius * 0.52).clamp(1.1, 4.0);
    let mut dome_h = if style == DomeStyle::Mosque {
        radius * 1.05
    } else {
        radius * 0.92
    };
    let mut lantern_h = if style == DomeStyle::ClassicalCopper {
        (radius * 0.32).clamp(0.9, 2.6)
    } else {
        0.0
    };
    let mut finial_h = if style == DomeStyle::ClassicalCopper {
        1.1
    } else {
        1.25
    };

    if let Some(cap) = cap_height {
        let avail = (cap - eave - 0.05).max(0.4);
        let total = drum_h + dome_h + lantern_h + finial_h;
        if total > avail {
            let s = avail / total;
            drum_h *= s;
            dome_h *= s;
            lantern_h *= s;
            finial_h *= s;
        }
    }

    let (drum_mat, cornice_mat, dome_mat, finial_mat) = match style {
        DomeStyle::CycladicBlue => (
            SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [236, 234, 228],
            },
            SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [242, 240, 236],
            },
            SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [40, 92, 168], // Aegean cobalt blue
            },
            SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [240, 238, 234],
            },
        ),
        DomeStyle::Mosque => (
            SurfaceAppearance {
                material: material::WEATHERED_LIMESTONE,
                tint: [198, 190, 174],
            },
            SurfaceAppearance {
                material: material::WEATHERED_LIMESTONE,
                tint: [212, 204, 188],
            },
            SurfaceAppearance {
                material: material::METAL_ROOF,
                tint: [126, 132, 136], // lead-silver dome
            },
            SurfaceAppearance {
                material: material::STEEL,
                tint: [202, 176, 98], // brass finial
            },
        ),
        DomeStyle::ClassicalCopper => {
            let lead = (source.seed >> 5) & 1 == 1;
            (
                SurfaceAppearance {
                    material: material::WEATHERED_LIMESTONE,
                    tint: [186, 180, 168],
                },
                SurfaceAppearance {
                    material: material::WEATHERED_LIMESTONE,
                    tint: [204, 198, 186],
                },
                SurfaceAppearance {
                    material: material::METAL_ROOF,
                    tint: if lead {
                        [112, 118, 122]
                    } else {
                        [96, 138, 120]
                    },
                },
                SurfaceAppearance {
                    material: material::STEEL,
                    tint: [68, 74, 78],
                },
            )
        }
    };

    let base_y = eave - 0.20;
    let drum_top = eave + drum_h;

    // 12-sided cylindrical drum.
    emit_cylinder(
        projection, mesh, center, radius, radius, base_y, drum_top, 12, drum_mat, false,
    );

    // Cornice ring at top of drum.
    emit_cylinder(
        projection,
        mesh,
        center,
        radius * 1.07,
        radius * 1.07,
        drum_top - 0.22_f64.min(drum_h * 0.25),
        drum_top + 0.04,
        12,
        cornice_mat,
        true,
    );

    // Clerestory arched window strips around the drum (every other segment = 6 windows).
    if drum_h >= 1.2 {
        let win_mat = SurfaceAppearance {
            material: material::WINDOW,
            tint: [36, 42, 50],
        };
        let wy0 = eave + drum_h * 0.22;
        let wy1 = drum_top - drum_h * 0.22;
        let r_win = radius + 0.03;
        for seg in (0..12).step_by(2) {
            let a0 = (seg as f64 + 0.22) * std::f64::consts::TAU / 12.0;
            let a1 = (seg as f64 + 0.78) * std::f64::consts::TAU / 12.0;
            let p0 = center + DVec2::new(a0.cos(), a0.sin()) * r_win;
            let p1 = center + DVec2::new(a1.cos(), a1.sin()) * r_win;
            emit_quad(
                mesh,
                [
                    projection.point(p0, wy0),
                    projection.point(p1, wy0),
                    projection.point(p1, wy1),
                    projection.point(p0, wy1),
                ],
                win_mat,
                false,
            );
        }
    }

    // 12-segment x 5-ring hemispherical or slightly pointed dome.
    let profile: [(f64, f64); 5] = if style == DomeStyle::Mosque {
        [
            (0.00, radius * 1.01),
            (0.24, radius * 0.96),
            (0.50, radius * 0.80),
            (0.75, radius * 0.50),
            (0.92, radius * 0.20),
        ]
    } else {
        [
            (0.00, radius * 1.00),
            (0.26, radius * 0.96),
            (0.52, radius * 0.84),
            (0.76, radius * 0.62),
            (0.93, radius * 0.32),
        ]
    };
    emit_lathe_dome(
        projection, mesh, center, drum_top, dome_h, &profile, 12, dome_mat,
    );

    let mut top_y = drum_top + dome_h;
    if lantern_h > 0.4 {
        let lr = (radius * 0.22).clamp(0.45, 1.5);
        emit_cylinder(
            projection,
            mesh,
            center,
            lr,
            lr,
            top_y - 0.15,
            top_y + lantern_h * 0.65,
            8,
            cornice_mat,
            true,
        );
        emit_octagonal_spire(
            projection,
            mesh,
            center,
            top_y + lantern_h * 0.65,
            top_y + lantern_h,
            lr * 1.08,
            dome_mat,
        );
        top_y += lantern_h;
    }

    if finial_h > 0.3 {
        if style == DomeStyle::CycladicBlue || style == DomeStyle::ClassicalCopper {
            emit_cross_finial(
                projection,
                mesh,
                center,
                DVec2::X,
                top_y,
                finial_h,
                finial_mat,
            );
        } else {
            emit_cylinder(
                projection,
                mesh,
                center,
                0.08,
                0.03,
                top_y - 0.1,
                top_y + finial_h,
                6,
                finial_mat,
                true,
            );
        }
    }

    // Pencil minarets on mosques (1–2 corners inside footprint bounds).
    if style == DomeStyle::Mosque && cap_height.is_none() {
        let inset = DVec2::splat(1.3);
        let candidates = [
            DVec2::new(lo.x + inset.x, lo.y + inset.y),
            DVec2::new(hi.x - inset.x, lo.y + inset.y),
        ];
        let mut emitted = 0;
        for c in candidates {
            if emitted >= 2 {
                break;
            }
            if !domain.contains(c) || c.distance(center) < radius + 1.2 {
                continue;
            }
            let shaft_h = (dome_h + drum_h + 7.5).clamp(10.0, 22.0);
            let mr = 0.85;
            emit_cylinder(
                projection,
                mesh,
                c,
                mr,
                mr * 0.86,
                eave - 0.3,
                eave + shaft_h,
                8,
                drum_mat,
                true,
            );
            // Balcony collar.
            emit_cylinder(
                projection,
                mesh,
                c,
                mr * 1.32,
                mr * 1.32,
                eave + shaft_h * 0.72,
                eave + shaft_h * 0.72 + 0.65,
                8,
                cornice_mat,
                true,
            );
            // Conical spire cap.
            emit_octagonal_spire(
                projection,
                mesh,
                c,
                eave + shaft_h,
                eave + shaft_h + 4.2,
                mr * 0.90,
                dome_mat,
            );
            emitted += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Tiered East Asian Curved-Eave Pagodas & Irimoya Temples
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn emit_east_asian_temple(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    _domain: &Footprint<'_>,
    roof: &RoofField,
    source: &Building,
    stamp: &BuildingStamp,
    center: DVec2,
    short_span: f64,
    long_span: f64,
    area: f64,
    aspect: f64,
    eave: f64,
) {
    let dir = roof.direction.normalize_or_zero();
    let dir = if dir == DVec2::ZERO { DVec2::X } else { dir };
    let perp = DVec2::new(-dir.y, dir.x);

    let vermilion = (source.seed >> 3) & 1 == 0;
    let timber_wall = SurfaceAppearance {
        material: material::TIMBER_WALL,
        tint: if vermilion {
            [156, 56, 42]
        } else {
            [68, 52, 40]
        },
    };
    let tile_roof = SurfaceAppearance {
        material: material::TILE_ROOF,
        tint: [62, 66, 72],
    };
    let gold_ornament = SurfaceAppearance {
        material: material::STEEL,
        tint: [198, 168, 88],
    };
    let bronze_finial = SurfaceAppearance {
        material: material::STEEL,
        tint: [76, 82, 74],
    };

    if aspect <= 1.35 && area <= 260.0 {
        // Pagoda mode: 3 or 5 diminishing square tiers with uptilted *sori* eaves.
        let tiers = if source.height_m >= 16.0 { 5 } else { 3 };
        let mut tier_hw = (short_span * 0.42).clamp(2.2, 6.2);
        let mut y = eave - 0.25;
        let tier_h = 2.6;
        for t in 0..tiers {
            let core_top = y + tier_h * 0.62;
            emit_oriented_box(
                projection,
                mesh,
                center,
                dir,
                perp,
                tier_hw,
                tier_hw,
                y,
                core_top,
                timber_wall,
                false,
            );
            let eave_proj = (1.15 * 0.88_f64.powi(t)).max(0.65);
            let eave_top = y + tier_h;
            let first_roof = mesh.vertices.len();
            emit_swept_eave_roof(
                projection,
                mesh,
                center,
                dir,
                perp,
                tier_hw + eave_proj,
                tier_hw + eave_proj,
                tier_hw * 0.62,
                tier_hw * 0.62,
                core_top - 0.15,
                eave_top,
                0.32 * 0.90_f64.powi(t),
                tile_roof,
            );
            apply_finish_variant(&mut mesh.vertices[first_roof..], 1);
            y = eave_top - 0.12;
            tier_hw *= 0.82;
        }
        // Bronze *sōrin* finial spire with sacred ring collar.
        let spire_h = 3.4;
        emit_cylinder(
            projection,
            mesh,
            center,
            0.22,
            0.06,
            y - 0.1,
            y + spire_h,
            6,
            bronze_finial,
            true,
        );
        emit_cylinder(
            projection,
            mesh,
            center,
            0.42,
            0.42,
            y + spire_h * 0.35,
            y + spire_h * 0.55,
            6,
            gold_ornament,
            true,
        );
    } else {
        // Temple hall mode: double-tier *irimoya* swept roof + veranda columns + ridge ornaments.
        let hw_long = (long_span * 0.46).clamp(4.0, 18.0);
        let hw_short = (short_span * 0.46).clamp(3.0, 14.0);
        let first_roof = mesh.vertices.len();
        // Lower broad skirt eave.
        let mid_y = eave + 2.2;
        emit_swept_eave_roof(
            projection,
            mesh,
            center,
            dir,
            perp,
            hw_long + 1.25,
            hw_short + 1.25,
            hw_long * 0.72,
            hw_short * 0.68,
            eave - 0.15,
            mid_y,
            0.28,
            tile_roof,
        );
        // Upper clerestory core.
        let upper_base = mid_y - 0.10;
        let upper_eave = mid_y + 1.5;
        emit_oriented_box(
            projection,
            mesh,
            center,
            dir,
            perp,
            hw_long * 0.68,
            hw_short * 0.62,
            upper_base,
            upper_eave,
            timber_wall,
            false,
        );
        // Upper swept *irimoya* roof rising to a sharp ridge.
        let ridge_y = upper_eave + (hw_short * 0.40).clamp(2.0, 4.8);
        let ridge_hl = hw_long * 0.44;
        emit_swept_eave_roof(
            projection,
            mesh,
            center,
            dir,
            perp,
            hw_long * 0.76 + 0.95,
            hw_short * 0.70 + 0.95,
            ridge_hl,
            0.18,
            upper_eave - 0.12,
            ridge_y,
            0.30,
            tile_roof,
        );
        apply_finish_variant(
            &mut mesh.vertices[first_roof..],
            stamp.design.roof_variant.max(1),
        );
        // Golden ridge-end ornaments (*shachihoko* / *oni-gawara*).
        for sign in [-1.0, 1.0] {
            let end_p = center + dir * (sign * ridge_hl);
            emit_oriented_box(
                projection,
                mesh,
                end_p,
                dir,
                perp,
                0.28,
                0.22,
                ridge_y - 0.05,
                ridge_y + 0.72,
                gold_ornament,
                true,
            );
        }
        // Perimeter cedar/vermilion veranda columns along the long sides.
        let col_count = ((hw_long * 2.0) / 3.8).round().clamp(2.0, 8.0) as usize;
        for side in [-1.0, 1.0] {
            for k in 0..=col_count {
                let t = k as f64 / col_count as f64;
                let u = -hw_long * 0.92 + t * hw_long * 1.84;
                let col_p = center + dir * u + perp * (side * (hw_short + 0.45));
                emit_oriented_box(
                    projection,
                    mesh,
                    col_p,
                    dir,
                    perp,
                    0.16,
                    0.16,
                    eave - 3.2,
                    eave - 0.1,
                    timber_wall,
                    false,
                );
            }
        }
    }
}

/// Emits one swept-eave East Asian roof tier whose 4 outer corners lift by
/// `corner_lift_m` to produce an authentic *sori* concave eave silhouette.
#[allow(clippy::too_many_arguments)]
fn emit_swept_eave_roof(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    dir: DVec2,
    perp: DVec2,
    outer_u: f64,
    outer_v: f64,
    inner_u: f64,
    inner_v: f64,
    y_eave: f64,
    y_top: f64,
    corner_lift_m: f64,
    appearance: SurfaceAppearance,
) {
    let pt = |u: f64, v: f64, y: f64| projection.point(center + dir * u + perp * v, y);
    let oc = [
        (-outer_u, -outer_v),
        (outer_u, -outer_v),
        (outer_u, outer_v),
        (-outer_u, outer_v),
    ];
    let ic = [
        (-inner_u, -inner_v),
        (inner_u, -inner_v),
        (inner_u, inner_v),
        (-inner_u, inner_v),
    ];
    // Split each edge into 2 half-slopes via midpoint so the eave dips at center
    // and sweeps upward at the 4 corners.
    for i in 0..4 {
        let j = (i + 1) % 4;
        let o0 = oc[i];
        let o1 = oc[j];
        let om = ((o0.0 + o1.0) * 0.5, (o0.1 + o1.1) * 0.5);
        let t0 = ic[i];
        let t1 = ic[j];
        let tm = ((t0.0 + t1.0) * 0.5, (t0.1 + t1.1) * 0.5);

        let p_o0 = pt(o0.0, o0.1, y_eave + corner_lift_m);
        let p_om = pt(om.0, om.1, y_eave);
        let p_o1 = pt(o1.0, o1.1, y_eave + corner_lift_m);
        let p_t0 = pt(t0.0, t0.1, y_top);
        let p_tm = pt(tm.0, tm.1, y_top);
        let p_t1 = pt(t1.0, t1.1, y_top);

        emit_quad(mesh, [p_o0, p_om, p_tm, p_t0], appearance, false);
        emit_quad(mesh, [p_om, p_o1, p_t1, p_tm], appearance, false);

        // Dark underside soffit so upturned eaves look solid from street level.
        let soffit = SurfaceAppearance {
            tint: appearance.tint.map(|c| (f32::from(c) * 0.65).round() as u8),
            ..appearance
        };
        let s0 = pt(o0.0 * 0.80, o0.1 * 0.80, y_eave + 0.02);
        let s1 = pt(o1.0 * 0.80, o1.1 * 0.80, y_eave + 0.02);
        emit_quad(mesh, [p_o1, p_o0, s0, s1], soffit, false);
    }
    // Cap top deck.
    emit_quad(
        mesh,
        [
            pt(ic[0].0, ic[0].1, y_top),
            pt(ic[1].0, ic[1].1, y_top),
            pt(ic[2].0, ic[2].1, y_top),
            pt(ic[3].0, ic[3].1, y_top),
        ],
        appearance,
        true,
    );
}

// ---------------------------------------------------------------------------
// 4. 8-Idiom Modern Skyscraper Crowns & Spires (<= 120 verts, strictly <= top)
// ---------------------------------------------------------------------------

fn crown_led_tint(seed: u64, lat_deg: f64, lon_deg: f64) -> [u8; 3] {
    let vibrant_skyline = ((1.0..=46.0).contains(&lat_deg) && (100.0..=146.5).contains(&lon_deg))
        || ((22.0..=27.0).contains(&lat_deg) && (46.0..=57.0).contains(&lon_deg))
        || ((35.5..=41.5).contains(&lat_deg) && (-116.0..=-73.0).contains(&lon_deg));
    if vibrant_skyline {
        const VIBRANT: [[u8; 3]; 6] = [
            [248, 226, 178], // warm champagne gold
            [92, 224, 255],  // electric cyan
            [110, 168, 255], // royal sapphire
            [224, 238, 255], // crisp ice white
            [212, 114, 255], // magenta-violet
            [86, 236, 182],  // emerald
        ];
        VIBRANT[((seed >> 6) as usize) % VIBRANT.len()]
    } else {
        const CLASSIC: [[u8; 3]; 3] = [
            [244, 226, 188], // warm architectural gold
            [226, 236, 248], // cool architectural white
            [196, 218, 242], // soft ice blue
        ];
        CLASSIC[((seed >> 6) as usize) % CLASSIC.len()]
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_skyscraper_crown(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    domain: &Footprint<'_>,
    source: &Building,
    stamp: &BuildingStamp,
    flat: FlatRoof,
    center: DVec2,
    lo: DVec2,
    hi: DVec2,
    lat_deg: f64,
    lon_deg: f64,
) {
    let half = (hi - lo) * 0.5;
    if half.min_element() < 4.0 {
        return;
    }
    let crown_base = flat.deck;
    let crown_top = flat.top - 0.02;
    let crown_h = crown_top - crown_base;
    if crown_h < 2.0 {
        return;
    }
    let trim = facade_trim(stamp);
    let glass = SurfaceAppearance {
        material: material::WINDOW,
        tint: crate::facade_window_color(stamp, source.seed),
    };
    let light_strip = SurfaceAppearance {
        material: material::CITY_LIGHT,
        tint: crown_led_tint(source.seed, lat_deg, lon_deg),
    };
    let steel = SurfaceAppearance {
        material: material::STEEL,
        tint: [132, 138, 146],
    };
    let beacon = SurfaceAppearance {
        material: material::AVIATION_BEACON,
        tint: [248, 52, 42],
    };
    let louver_mat = SurfaceAppearance {
        material: material::PANEL_WALL,
        tint: trim.tint.map(|c| (f32::from(c) * 0.72).round() as u8),
    };
    let helipad_mat = SurfaceAppearance {
        material: material::FLAT_ROOF,
        tint: [128, 134, 138],
    };

    // Fit crown box inside domain so courtyard or L-shaped towers never hang in air.
    let fit_box = |scale: f64| -> Option<DVec2> {
        let h = half * scale;
        let corners = [
            center + DVec2::new(-h.x, -h.y),
            center + DVec2::new(h.x, -h.y),
            center + DVec2::new(h.x, h.y),
            center + DVec2::new(-h.x, h.y),
        ];
        corners.into_iter().all(|p| domain.contains(p)).then_some(h)
    };

    match source.seed % 8 {
        0 => {
            // Idiom 0: Classic Art Deco stepped ziggurat + illuminated crown collar (v3) + tapering spire (~68 verts).
            let Some(h1) = fit_box(0.76).or_else(|| fit_box(0.55)) else {
                return;
            };
            let t1_top = crown_base + crown_h * 0.34;
            let t2_top = crown_base + crown_h * 0.62;
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1.x,
                h1.y,
                crown_base,
                t1_top,
                trim,
                true,
            );
            let h2 = h1 * 0.66;
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h2.x,
                h2.y,
                t1_top,
                t2_top,
                glass,
                true,
            );
            let first_led = mesh.vertices.len();
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h2.x + 0.08,
                h2.y + 0.08,
                (t2_top - 0.50).max(t1_top),
                t2_top - 0.08,
                light_strip,
                false,
            );
            apply_finish_variant(&mut mesh.vertices[first_led..], 3);
            let spire_r = (h2.min_element() * 0.24).clamp(0.45, 1.8);
            emit_pyramid_spire(projection, mesh, center, t2_top, crown_top, spire_r, steel);
        }
        1 => {
            // Idiom 1: Tapered beveled glass lantern / faceted prism crown + glowing cornice (v3) (~48 verts).
            let Some(h1) = fit_box(0.84).or_else(|| fit_box(0.60)) else {
                return;
            };
            let collar_top = (crown_base + 0.55).min(crown_base + crown_h * 0.20);
            let first_led = mesh.vertices.len();
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1.x,
                h1.y,
                crown_base,
                collar_top,
                light_strip,
                false,
            );
            apply_finish_variant(&mut mesh.vertices[first_led..], 3);
            let mid_top = crown_base + crown_h * 0.78;
            emit_tapered_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1 * 0.94,
                h1 * 0.48,
                collar_top,
                mid_top,
                glass,
                true,
            );
            emit_pyramid_spire(
                projection,
                mesh,
                center,
                mid_top,
                crown_top,
                (h1.min_element() * 0.48).max(0.4),
                glass,
            );
        }
        2 => {
            // Idiom 2: Sloped sculptural glass wedge / diagonal-cut crown + ridge LED (v3) (~40 verts).
            let Some(h1) = fit_box(0.84).or_else(|| fit_box(0.60)) else {
                return;
            };
            let (u_dir, v_dir, hu, hv) = if h1.x >= h1.y {
                (DVec2::X, DVec2::Y, h1.x, h1.y)
            } else {
                (DVec2::Y, -DVec2::X, h1.y, h1.x)
            };
            let p = |u: f64, v: f64, y: f64| projection.point(center + u_dir * u + v_dir * v, y);
            let b0 = p(-hu, -hv, crown_base);
            let b1 = p(hu, -hv, crown_base);
            let b2 = p(hu, hv, crown_base);
            let b3 = p(-hu, hv, crown_base);
            let t2 = p(hu, hv, crown_top);
            let t3 = p(-hu, hv, crown_top);
            let t0 = p(-hu, -hv, crown_base + crown_h * 0.22);
            let t1 = p(hu, -hv, crown_base + crown_h * 0.22);
            emit_quad(mesh, [t0, t1, t2, t3], glass, true);
            emit_quad(mesh, [b2, b3, t3, t2], trim, false);
            emit_quad(mesh, [b0, b1, t1, t0], trim, false);
            emit_quad(mesh, [b1, b2, t2, t1], trim, false);
            emit_quad(mesh, [b3, b0, t0, t3], trim, false);
            let first_led = mesh.vertices.len();
            emit_oriented_box(
                projection,
                mesh,
                center + v_dir * (hv - 0.16),
                u_dir,
                v_dir,
                hu,
                0.16,
                crown_top - 0.34,
                crown_top,
                light_strip,
                true,
            );
            apply_finish_variant(&mut mesh.vertices[first_led..], 3);
        }
        3 => {
            // Idiom 3: Twin broadcast spire / communication masts + pulsing AVIATION_BEACON (~92 verts).
            let Some(h1) = fit_box(0.62).or_else(|| fit_box(0.42)) else {
                return;
            };
            let plinth_top = crown_base + (crown_h * 0.24).clamp(1.4, 3.6);
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1.x,
                h1.y,
                crown_base,
                plinth_top,
                trim,
                true,
            );
            let (axis, span_h) = if h1.x >= h1.y {
                (DVec2::X, h1.x)
            } else {
                (DVec2::Y, h1.y)
            };
            let offset = (span_h * 0.42).clamp(1.0, 4.2);
            let beacon_h = 0.45_f64.min((crown_top - plinth_top) * 0.15);
            let mast_top = crown_top - beacon_h;
            let mast_r = (h1.min_element() * 0.10).clamp(0.32, 0.90);
            for sign in [-1.0, 1.0] {
                let mc = center + axis * (sign * offset);
                emit_cylinder(
                    projection, mesh, mc, mast_r, 0.14, plinth_top, mast_top, 4, steel, false,
                );
                emit_oriented_box(
                    projection,
                    mesh,
                    mc,
                    DVec2::X,
                    DVec2::Y,
                    0.22,
                    0.22,
                    mast_top,
                    crown_top,
                    beacon,
                    true,
                );
            }
        }
        4 => {
            // Idiom 4: Cantilevered illuminated crown frame / open sky-portal (Shanghai/Dubai/NYC) (~92 verts).
            let Some(h1) = fit_box(0.84).or_else(|| fit_box(0.62)) else {
                return;
            };
            let (u_dir, v_dir, hu, hv) = if h1.x >= h1.y {
                (DVec2::X, DVec2::Y, h1.x, h1.y)
            } else {
                (DVec2::Y, -DVec2::X, h1.y, h1.x)
            };
            let pier_hu = (hu * 0.22).clamp(0.9, 3.2);
            let bridge_bot = crown_top - (crown_h * 0.28).clamp(1.4, 3.2);
            let bridge_hv = (hv * 0.82).max(1.2);
            for sign in [-1.0, 1.0] {
                let pc = center + u_dir * (sign * (hu - pier_hu));
                emit_oriented_box(
                    projection, mesh, pc, u_dir, v_dir, pier_hu, bridge_hv, crown_base, bridge_bot,
                    trim, false,
                );
            }
            // Cantilevered upper lintel bridge spanning over the open portal.
            emit_oriented_box(
                projection,
                mesh,
                center,
                u_dir,
                v_dir,
                hu + 0.18,
                bridge_hv,
                bridge_bot,
                crown_top - 0.36,
                glass,
                true,
            );
            // Underside ceiling quad of the sky-portal bridge.
            let pt = |u: f64, v: f64, y: f64| projection.point(center + u_dir * u + v_dir * v, y);
            let inner_u = (hu - pier_hu * 2.0).max(0.4);
            emit_quad(
                mesh,
                [
                    pt(inner_u, -bridge_hv, bridge_bot),
                    pt(-inner_u, -bridge_hv, bridge_bot),
                    pt(-inner_u, bridge_hv, bridge_bot),
                    pt(inner_u, bridge_hv, bridge_bot),
                ],
                trim,
                false,
            );
            // Illuminated top crown frame bar + inner sky-portal accent (CITY_LIGHT v3).
            let first_led = mesh.vertices.len();
            emit_oriented_box(
                projection,
                mesh,
                center,
                u_dir,
                v_dir,
                hu + 0.22,
                bridge_hv + 0.06,
                crown_top - 0.36,
                crown_top,
                light_strip,
                true,
            );
            emit_oriented_box(
                projection,
                mesh,
                center,
                u_dir,
                v_dir,
                inner_u,
                bridge_hv + 0.04,
                bridge_bot,
                bridge_bot + 0.30,
                light_strip,
                false,
            );
            apply_finish_variant(&mut mesh.vertices[first_led..], 3);
        }
        5 => {
            // Idiom 5: Crown mechanical louvered screen (PANEL_WALL v3) + 4 glowing corner fins (CITY_LIGHT v3) + red AVIATION_BEACON (~104 verts).
            let Some(h1) = fit_box(0.82).or_else(|| fit_box(0.62)) else {
                return;
            };
            let screen_top = crown_top - 0.55_f64.min(crown_h * 0.20);
            let first_louver = mesh.vertices.len();
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1.x,
                h1.y,
                crown_base,
                screen_top,
                louver_mat,
                false,
            );
            apply_finish_variant(&mut mesh.vertices[first_louver..], 3);
            // Flat roof cap over louvered mechanical screen (4 verts).
            let cap_c = [
                center + DVec2::new(-h1.x, -h1.y),
                center + DVec2::new(h1.x, -h1.y),
                center + DVec2::new(h1.x, h1.y),
                center + DVec2::new(-h1.x, h1.y),
            ];
            emit_quad(
                mesh,
                cap_c.map(|p| projection.point(p, screen_top)),
                helipad_mat,
                true,
            );
            // 4 glowing corner accent fins (CITY_LIGHT v3, 64 verts).
            let fin = 0.38;
            let first_led = mesh.vertices.len();
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    let corner = center + DVec2::new(sx * (h1.x + 0.05), sy * (h1.y + 0.05));
                    emit_oriented_box(
                        projection,
                        mesh,
                        corner,
                        DVec2::X,
                        DVec2::Y,
                        fin,
                        fin,
                        crown_base + 0.15,
                        screen_top + 0.25,
                        light_strip,
                        false,
                    );
                }
            }
            apply_finish_variant(&mut mesh.vertices[first_led..], 3);
            // Red aviation beacon atop screen center (20 verts).
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                0.28,
                0.28,
                screen_top,
                crown_top,
                beacon,
                true,
            );
        }
        6 => {
            // Idiom 6: Stepped setback penthouse + rooftop helipad deck (FLAT_ROOF v1) + 4 corner beacons (~84 verts).
            let Some(h1) = fit_box(0.76).or_else(|| fit_box(0.58)) else {
                return;
            };
            let deck_top = crown_top - 0.45_f64.min(crown_h * 0.20);
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1.x,
                h1.y,
                crown_base,
                deck_top,
                trim,
                false,
            );
            let helipad_c = [
                center + DVec2::new(-h1.x, -h1.y),
                center + DVec2::new(h1.x, -h1.y),
                center + DVec2::new(h1.x, h1.y),
                center + DVec2::new(-h1.x, h1.y),
            ];
            let first_heli = mesh.vertices.len();
            emit_quad(
                mesh,
                helipad_c.map(|p| projection.point(p, deck_top)),
                helipad_mat,
                true,
            );
            apply_finish_variant(&mut mesh.vertices[first_heli..], 1);
            // 4 corner perimeter marker beacons.
            let first_led = mesh.vertices.len();
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    let corner = center + DVec2::new(sx * (h1.x - 0.35), sy * (h1.y - 0.35));
                    emit_oriented_box(
                        projection,
                        mesh,
                        corner,
                        DVec2::X,
                        DVec2::Y,
                        0.24,
                        0.24,
                        deck_top,
                        crown_top,
                        light_strip,
                        false,
                    );
                }
            }
            apply_finish_variant(&mut mesh.vertices[first_led..], 3);
        }
        _ => {
            // Idiom 7: Sleek vertical architectural fin crown + top spire + pulsing AVIATION_BEACON (~112 verts).
            let Some(h1) = fit_box(0.70).or_else(|| fit_box(0.50)) else {
                return;
            };
            let plinth_top = crown_base + crown_h * 0.32;
            let fin_top = crown_base + crown_h * 0.66;
            let beacon_h = 0.45_f64.min((crown_top - fin_top) * 0.18);
            let mast_top = crown_top - beacon_h;
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1.x,
                h1.y,
                crown_base,
                plinth_top,
                glass,
                true,
            );
            // Two intersecting architectural fins forming a sculpted cruciform crown.
            let fin_t = (h1.min_element() * 0.14).clamp(0.35, 1.1);
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                h1.x * 0.88,
                fin_t,
                plinth_top,
                fin_top,
                trim,
                true,
            );
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                fin_t,
                h1.y * 0.88,
                plinth_top,
                fin_top,
                trim,
                true,
            );
            // Vertical LED accent along fin crown spine (CITY_LIGHT v3).
            let first_led = mesh.vertices.len();
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                fin_t + 0.08,
                fin_t + 0.08,
                plinth_top,
                fin_top,
                light_strip,
                false,
            );
            apply_finish_variant(&mut mesh.vertices[first_led..], 3);
            // Tapered 4-sided central spire + red aviation beacon tip.
            let mast_r = (fin_t * 0.65).clamp(0.28, 0.75);
            emit_cylinder(
                projection, mesh, center, mast_r, 0.12, fin_top, mast_top, 4, steel, false,
            );
            emit_oriented_box(
                projection,
                mesh,
                center,
                DVec2::X,
                DVec2::Y,
                0.24,
                0.24,
                mast_top,
                crown_top,
                beacon,
                true,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_tapered_box(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    u: DVec2,
    v: DVec2,
    h_bot: DVec2,
    h_top: DVec2,
    y0: f64,
    y1: f64,
    appearance: SurfaceAppearance,
    cap_top: bool,
) {
    if y1 <= y0 + 0.01 {
        return;
    }
    let ring = |h: DVec2, y: f64| {
        [
            center - u * h.x - v * h.y,
            center + u * h.x - v * h.y,
            center + u * h.x + v * h.y,
            center - u * h.x + v * h.y,
        ]
        .map(|p| projection.point(p, y))
    };
    let b = ring(h_bot, y0);
    let t = ring(h_top, y1);
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_quad(mesh, [b[i], b[j], t[j], t[i]], appearance, false);
    }
    if cap_top {
        emit_quad(mesh, [t[0], t[1], t[2], t[3]], appearance, true);
    }
}

fn emit_pyramid_spire(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    y0: f64,
    y1: f64,
    half_w: f64,
    appearance: SurfaceAppearance,
) {
    if y1 <= y0 + 0.05 || half_w <= 0.02 {
        return;
    }
    let b = [
        projection.point(center + DVec2::new(-half_w, -half_w), y0),
        projection.point(center + DVec2::new(half_w, -half_w), y0),
        projection.point(center + DVec2::new(half_w, half_w), y0),
        projection.point(center + DVec2::new(-half_w, half_w), y0),
    ];
    let apex = projection.point(center, y1);
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_triangle(mesh, [b[i], b[j], apex], appearance, false);
    }
}

// ---------------------------------------------------------------------------
// Low-level geometric primitives (strictly outward winding)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn emit_oriented_box(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    u: DVec2,
    v: DVec2,
    hu: f64,
    hv: f64,
    y0: f64,
    y1: f64,
    appearance: SurfaceAppearance,
    cap_top: bool,
) {
    if y1 <= y0 + 0.01 || hu <= 0.01 || hv <= 0.01 {
        return;
    }
    let c = [
        center - u * hu - v * hv,
        center + u * hu - v * hv,
        center + u * hu + v * hv,
        center - u * hu + v * hv,
    ];
    let b = c.map(|p| projection.point(p, y0));
    let t = c.map(|p| projection.point(p, y1));
    let side = SurfaceAppearance {
        tint: appearance
            .tint
            .map(|ch| (f32::from(ch) * 0.92).round() as u8),
        ..appearance
    };
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_quad(mesh, [b[i], b[j], t[j], t[i]], side, false);
    }
    if cap_top {
        emit_quad(mesh, [t[0], t[1], t[2], t[3]], appearance, true);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cylinder(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    r_bot: f64,
    r_top: f64,
    y0: f64,
    y1: f64,
    segments: usize,
    appearance: SurfaceAppearance,
    cap_top: bool,
) {
    if y1 <= y0 + 0.01 || segments < 3 {
        return;
    }
    let ring = |r: f64, y: f64| -> Vec<DVec3> {
        (0..segments)
            .map(|i| {
                let a = i as f64 * std::f64::consts::TAU / segments as f64;
                projection.point(center + DVec2::new(a.cos() * r, a.sin() * r), y)
            })
            .collect()
    };
    let bot = ring(r_bot, y0);
    let top = ring(r_top, y1);
    for i in 0..segments {
        let j = (i + 1) % segments;
        emit_quad(mesh, [bot[i], bot[j], top[j], top[i]], appearance, false);
    }
    if cap_top {
        let center_top = projection.point(center, y1);
        for i in 0..segments {
            let j = (i + 1) % segments;
            emit_triangle(mesh, [center_top, top[i], top[j]], appearance, true);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_octagonal_spire(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    y0: f64,
    y1: f64,
    r_base: f64,
    appearance: SurfaceAppearance,
) {
    let apex = projection.point(center, y1);
    let segs = 8;
    for i in 0..segs {
        let a0 = i as f64 * std::f64::consts::TAU / segs as f64;
        let a1 = (i + 1) as f64 * std::f64::consts::TAU / segs as f64;
        let p0 = projection.point(center + DVec2::new(a0.cos(), a0.sin()) * r_base, y0);
        let p1 = projection.point(center + DVec2::new(a1.cos(), a1.sin()) * r_base, y0);
        emit_triangle(mesh, [p0, p1, apex], appearance, false);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_lathe_dome(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    y0: f64,
    height: f64,
    profile: &[(f64, f64)],
    segments: usize,
    appearance: SurfaceAppearance,
) {
    if profile.is_empty() || height <= 0.05 {
        return;
    }
    let rings: Vec<Vec<DVec3>> = profile
        .iter()
        .map(|&(frac, r)| {
            let y = y0 + frac * height;
            (0..segments)
                .map(|i| {
                    let a = i as f64 * std::f64::consts::TAU / segments as f64;
                    projection.point(center + DVec2::new(a.cos() * r, a.sin() * r), y)
                })
                .collect()
        })
        .collect();
    for w in rings.windows(2) {
        for i in 0..segments {
            let j = (i + 1) % segments;
            emit_quad(
                mesh,
                [w[0][i], w[0][j], w[1][j], w[1][i]],
                appearance,
                false,
            );
        }
    }
    if let Some(last) = rings.last() {
        let apex = projection.point(center, y0 + height);
        for i in 0..segments {
            let j = (i + 1) % segments;
            emit_triangle(mesh, [last[i], last[j], apex], appearance, false);
        }
    }
}

fn emit_cross_finial(
    projection: &Projection<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    dir: DVec2,
    y0: f64,
    height: f64,
    appearance: SurfaceAppearance,
) {
    let perp = DVec2::new(-dir.y, dir.x);
    let t = (height * 0.045).clamp(0.04, 0.09);
    // Vertical shaft.
    emit_oriented_box(
        projection,
        mesh,
        center,
        dir,
        perp,
        t,
        t,
        y0 - 0.15,
        y0 + height,
        appearance,
        true,
    );
    // Crossbar at 68% height.
    let arm_y = y0 + height * 0.68;
    let arm_hw = height * 0.28;
    emit_oriented_box(
        projection,
        mesh,
        center,
        dir,
        perp,
        arm_hw,
        t,
        arm_y - t,
        arm_y + t,
        appearance,
        true,
    );
}

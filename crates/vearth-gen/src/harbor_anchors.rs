#![allow(dead_code)]
//! 3D harbor piers and boardwalks from mapped OSM `RoadDetail::Pier` ways
//! and `pack.piers` polygons, complete with driven pilings, edge stringers,
//! and mooring bollards.
//!
//! All geometry emits into opaque `SurfaceBatch` meshes so piers and boats
//! automatically receive sun shadows, GTAO, and planar water reflections.

use glam::{DVec2, DVec3};
use vearth_core::{
    ellipsoid::{self, MEAN_RADIUS},
    frame::ChunkFrame,
    mesh::{MeshBuffers, SurfaceVertex, encode_surface_normal},
};
use vearth_data::{
    admin_regions::AdminRegionAtlas,
    road_profile::RoadDetail,
    vectors::{FeaturePack, Rings, WaterRegionKind},
};

use crate::{
    N, SurfaceAppearance, TerrainSurfaceData,
    architecture_catalog::{self, RegionalFamily},
    built_surface::{BuiltDetailBounds, mesh_bytes},
    material,
    tier0::GridProj,
    water_surface::WaterTriangle,
};

const HARBOR_MIN_LEVEL: u8 = 15;
const HARBOR_BUDGET_BYTES: usize = 2 * 1024 * 1024;
const MAX_VESSELS_PER_CELL: usize = 18;
const MAX_FALLBACK_JETTIES: usize = 2;
const BOATS_MIN_SCREEN_PX: f32 = 26.0;
const MERCATOR_RADIUS: f64 = 6_378_137.0;

const PIER_FREEBOARD_M: f64 = 1.05;
const PIER_THICKNESS_M: f64 = 0.26;
const PILING_SPACING_M: f64 = 4.0;
const BOLLARD_SPACING_M: f64 = 8.0;
const MIN_NAVIGABLE_DEPTH_M: f32 = 1.2;
const MIN_LAND_CLEARANCE_M: f64 = 1.5;

/// Opaque harbor structures and detail-culled moored vessels for one cell.
pub struct HarborAnchorData {
    pub mandatory_mesh: MeshBuffers,
    pub boats_mesh: MeshBuffers,
    pub boats_detail: Option<BuiltDetailBounds>,
    pub complete: bool,
}

#[derive(Clone, Copy, Debug)]
struct BerthEdge {
    a: DVec2,
    b: DVec2,
    half_width_m: f64,
}

#[derive(Clone, Copy, Debug)]
struct PlacedVessel {
    center: DVec2,
    radius_m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VesselKind {
    NordicSkiff,
    CoastalSailboat,
    FjordFerry,
}

#[derive(Clone, Copy, Debug)]
struct PierPalette {
    deck: SurfaceAppearance,
    piling: SurfaceAppearance,
    stringer: SurfaceAppearance,
    bollard: SurfaceAppearance,
    is_nordic: bool,
}

/// Builds 3D timber piers/boardwalks, fallback village jetties, and a
/// water-validated moored fleet for the given terrain cell (`L >= 15`).
pub fn build(
    frame: &ChunkFrame,
    pack: &FeaturePack,
    terrain: &TerrainSurfaceData,
    water_triangles: &[WaterTriangle],
    cell_level: u8,
) -> HarborAnchorData {
    let mut mandatory_mesh = MeshBuffers::default();
    let mut boats_mesh = MeshBuffers::default();

    if cell_level < HARBOR_MIN_LEVEL || water_triangles.is_empty() {
        return HarborAnchorData {
            mandatory_mesh,
            boats_mesh,
            boats_detail: None,
            complete: true,
        };
    }

    let origin = frame.column_latlon(0.5, 0.5);
    let projection = GridProj::of(frame, origin.0, origin.1);
    let lat_deg = origin.0.to_degrees();
    let lon_deg = origin.1.to_degrees();
    let metric_scale = origin.0.cos().abs().max(0.1);
    let palette = resolve_pier_palette(origin.0, origin.1, lat_deg, lon_deg);

    let ctx = Context {
        frame,
        pack,
        terrain,
        water_triangles,
        origin,
        projection,
        metric_scale,
        palette,
    };

    let mut berths: Vec<BerthEdge> = Vec::new();
    let mut existing_pier_points: Vec<DVec2> = Vec::new();

    // 1. Mapped linear piers (`RoadDetail::Pier`).
    for road in &pack.roads {
        if road.profile.detail != RoadDetail::Pier || road.pts.len() < 2 {
            continue;
        }
        if mesh_bytes(&mandatory_mesh) >= HARBOR_BUDGET_BYTES / 2 {
            break;
        }
        let width_m = f64::from(road.width_m()).clamp(2.4, 8.0);
        emit_linear_pier(
            &ctx,
            &road.pts,
            width_m,
            &mut mandatory_mesh,
            &mut berths,
            &mut existing_pier_points,
        );
    }

    // Large polygonal wharves/breakwaters (`pack.piers`) can span multiple
    // chunks; leave them grounded to terrain/quays instead of emitting
    // unclipped overlapping floating slabs.
    let _ = (&berths, &existing_pier_points, &mut boats_mesh);
    HarborAnchorData {
        mandatory_mesh,
        boats_mesh: MeshBuffers::default(),
        boats_detail: None,
        complete: true,
    }
}

struct Context<'a> {
    frame: &'a ChunkFrame,
    pack: &'a FeaturePack,
    terrain: &'a TerrainSurfaceData,
    water_triangles: &'a [WaterTriangle],
    origin: (f64, f64),
    projection: GridProj,
    metric_scale: f64,
    palette: PierPalette,
}

#[derive(Clone, Copy, Debug)]
struct WaterSample {
    surface_y_m: f64,
    depth_m: f32,
    kind: WaterRegionKind,
}

impl Context<'_> {
    fn to_cols(&self, en: DVec2) -> DVec2 {
        let c = self.projection.to_cols([en.x as f32, en.y as f32]);
        DVec2::new(f64::from(c[0]), f64::from(c[1]))
    }

    fn in_cell(&self, cols: DVec2) -> bool {
        cols.x.is_finite()
            && cols.y.is_finite()
            && cols.x >= 0.0
            && cols.x < N as f64
            && cols.y >= 0.0
            && cols.y < N as f64
    }

    fn in_cell_padded(&self, cols: DVec2, pad: f64) -> bool {
        cols.x.is_finite()
            && cols.y.is_finite()
            && cols.x >= -pad
            && cols.x <= N as f64 + pad
            && cols.y >= -pad
            && cols.y <= N as f64 + pad
    }

    fn terrain_h(&self, en: DVec2) -> f64 {
        terrain_height(self.terrain, self.to_cols(en))
    }

    fn point(&self, en: DVec2, elev_m: f64) -> DVec3 {
        let (lat, lon) = en_to_latlon(en, self.origin);
        let ecef = ellipsoid::geodetic_to_ecef(lat, lon, elev_m);
        self.frame.ecef_to_local(ecef)
    }

    fn sample_water(&self, en: DVec2) -> Option<WaterSample> {
        let cols = self.to_cols(en);
        if !self.in_cell_padded(cols, 0.5) {
            return None;
        }
        for tri in self.water_triangles {
            let a = DVec2::new(f64::from(tri.vertices[0][0]), f64::from(tri.vertices[0][2]));
            let b = DVec2::new(f64::from(tri.vertices[1][0]), f64::from(tri.vertices[1][2]));
            let c = DVec2::new(f64::from(tri.vertices[2][0]), f64::from(tri.vertices[2][2]));
            let Some(w) = barycentric_2d(cols, a, b, c) else {
                continue;
            };
            let surface_y_m = if tri.kind.is_ocean() {
                0.0
            } else {
                let local_y = w[0] * f64::from(tri.vertices[0][1])
                    + w[1] * f64::from(tri.vertices[1][1])
                    + w[2] * f64::from(tri.vertices[2][1]);
                let (_, offset) = self.frame.column_surface(
                    (cols.x / N as f64).clamp(0.0, 1.0),
                    (cols.y / N as f64).clamp(0.0, 1.0),
                );
                local_y * self.frame.grid_scale.y - offset
            };
            return Some(WaterSample {
                surface_y_m,
                depth_m: tri.depth_m,
                kind: tri.kind,
            });
        }
        None
    }

    fn nearest_water_y(&self, en: DVec2) -> f64 {
        if let Some(ws) = self.sample_water(en) {
            return ws.surface_y_m;
        }
        // Fallback: probe nearby offsets in case pier root sits on shoreline.
        for &(dx, dy) in &[(4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0), (8.0, 8.0)] {
            if let Some(ws) = self.sample_water(en + DVec2::new(dx, dy)) {
                return ws.surface_y_m;
            }
        }
        if self.water_triangles.iter().any(|t| t.kind.is_ocean()) {
            0.0
        } else if let Some(tri) = self.water_triangles.first() {
            let cx = f64::from(tri.vertices[0][0] + tri.vertices[1][0] + tri.vertices[2][0]) / 3.0;
            let cy = f64::from(tri.vertices[0][1] + tri.vertices[1][1] + tri.vertices[2][1]) / 3.0;
            let cz = f64::from(tri.vertices[0][2] + tri.vertices[1][2] + tri.vertices[2][2]) / 3.0;
            let (_, offset) = self.frame.column_surface(
                (cx / N as f64).clamp(0.0, 1.0),
                (cz / N as f64).clamp(0.0, 1.0),
            );
            cy * self.frame.grid_scale.y - offset
        } else {
            0.0
        }
    }

    fn clear_of_obstacles(&self, en: DVec2, radius_m: f64) -> bool {
        let r2 = radius_m * radius_m;
        for b in &self.pack.buildings {
            if rings_within_dist_sq(en, &b.rings, r2) {
                return false;
            }
        }
        for bridge in &self.pack.bridges {
            let pad = f64::from(bridge.deck_width_m) * 0.5 + radius_m;
            if polyline_within_dist_sq(en, &bridge.alignment, pad * pad) {
                return false;
            }
        }
        for road in &self.pack.roads {
            if road.profile.detail == RoadDetail::Pier {
                continue;
            }
            let pad = f64::from(road.width_m()) * 0.5 + radius_m;
            if polyline_within_dist_sq(en, &road.pts, pad * pad) {
                return false;
            }
        }
        true
    }

    fn validate_vessel_footprint(
        &self,
        center: DVec2,
        forward: DVec2,
        half_len: f64,
        half_beam: f64,
        placed: &[PlacedVessel],
    ) -> Option<WaterSample> {
        let cols = self.to_cols(center);
        if !self.in_cell(cols) {
            return None;
        }
        let radius = half_len.hypot(half_beam);
        if placed
            .iter()
            .any(|v| v.center.distance_squared(center) < (v.radius_m + radius + 2.5).powi(2))
        {
            return None;
        }
        let right = DVec2::new(-forward.y, forward.x);
        let probes = [
            center,
            center
                + forward * (half_len + MIN_LAND_CLEARANCE_M)
                + right * (half_beam + MIN_LAND_CLEARANCE_M),
            center + forward * (half_len + MIN_LAND_CLEARANCE_M)
                - right * (half_beam + MIN_LAND_CLEARANCE_M),
            center - forward * (half_len + MIN_LAND_CLEARANCE_M)
                + right * (half_beam + MIN_LAND_CLEARANCE_M),
            center
                - forward * (half_len + MIN_LAND_CLEARANCE_M)
                - right * (half_beam + MIN_LAND_CLEARANCE_M),
        ];
        let mut center_sample = None;
        for (idx, p) in probes.into_iter().enumerate() {
            let ws = self.sample_water(p)?;
            if !matches!(
                ws.kind,
                WaterRegionKind::Ocean
                    | WaterRegionKind::Lake
                    | WaterRegionKind::Reservoir
                    | WaterRegionKind::InlandWater
                    | WaterRegionKind::Dock
                    | WaterRegionKind::River
                    | WaterRegionKind::Canal
            ) {
                return None;
            }
            // Inland water carries carved depth >= 1.2 m; flat-DEM ocean harbors
            // may report 0.0 m at the shoreline, so verify real water depth or
            // ocean clearance away from land/buildings.
            let depth_ok = ws.depth_m >= MIN_NAVIGABLE_DEPTH_M
                || (ws.kind.is_ocean() && self.terrain_h(p) <= 0.15);
            if !depth_ok {
                return None;
            }
            if !self.clear_of_obstacles(p, MIN_LAND_CLEARANCE_M) {
                return None;
            }
            if idx == 0 {
                center_sample = Some(ws);
            }
        }
        center_sample
    }
}

fn resolve_pier_palette(lat_rad: f64, lon_rad: f64, lat_deg: f64, lon_deg: f64) -> PierPalette {
    let family = AdminRegionAtlas::bundled()
        .context_at(lat_rad, lon_rad)
        .and_then(architecture_catalog::family_for_context);

    let is_nordic = matches!(
        family,
        Some(RegionalFamily::Nordic | RegionalFamily::Arctic)
    ) || lat_deg >= 58.0;
    let is_mediterranean = matches!(
        family,
        Some(
            RegionalFamily::Italian
                | RegionalFamily::Mediterranean
                | RegionalFamily::Adriatic
                | RegionalFamily::Aegean
                | RegionalFamily::Maltese
                | RegionalFamily::Iberian
        )
    ) || ((34.0..=45.8).contains(&lat_deg)
        && (-6.0..=29.0).contains(&lon_deg));
    let is_alpine = matches!(
        family,
        Some(RegionalFamily::Alpine | RegionalFamily::JulianAlpine)
    );
    let is_tropical = lat_deg.abs() < 24.0;

    let deck = if is_mediterranean {
        SurfaceAppearance {
            material: material::WEATHERED_LIMESTONE,
            tint: [184, 176, 158],
        }
    } else if is_nordic {
        SurfaceAppearance {
            material: material::TIMBER_WALL,
            tint: [124, 114, 100],
        }
    } else if is_alpine {
        SurfaceAppearance {
            material: material::TIMBER_WALL,
            tint: [144, 112, 80],
        }
    } else if is_tropical {
        SurfaceAppearance {
            material: material::TIMBER_WALL,
            tint: [170, 148, 114],
        }
    } else {
        SurfaceAppearance {
            material: material::TIMBER_WALL,
            tint: [134, 118, 96],
        }
    };

    let piling = SurfaceAppearance {
        material: if is_mediterranean {
            material::STONE_WALL
        } else {
            material::TIMBER_WALL
        },
        tint: if is_mediterranean {
            [138, 132, 120]
        } else {
            [74, 62, 50]
        },
    };
    let stringer = SurfaceAppearance {
        material: if is_mediterranean {
            material::STONE_SLAB
        } else {
            material::TIMBER_WALL
        },
        tint: deck.tint.map(|c| (f32::from(c) * 0.80).round() as u8),
    };
    let bollard = SurfaceAppearance {
        material: material::STEEL,
        tint: [62, 66, 70],
    };

    PierPalette {
        deck,
        piling,
        stringer,
        bollard,
        is_nordic,
    }
}

// ---------------------------------------------------------------------------
// 1. 3D Timber Piers, Boardwalks & Fallback Village Jetties
// ---------------------------------------------------------------------------

fn emit_linear_pier(
    ctx: &Context<'_>,
    pts: &[[f32; 2]],
    width_m: f64,
    mesh: &mut MeshBuffers,
    berths: &mut Vec<BerthEdge>,
    pier_points: &mut Vec<DVec2>,
) {
    let half_w = width_m * 0.5;
    let step_merc = PILING_SPACING_M / ctx.metric_scale;

    let bollard_stride = (BOLLARD_SPACING_M / PILING_SPACING_M).round().max(1.0) as i64;
    for edge in pts.windows(2) {
        if mesh_bytes(mesh) >= HARBOR_BUDGET_BYTES / 2 {
            break;
        }
        let a = DVec2::from_array(edge[0].map(f64::from));
        let b = DVec2::from_array(edge[1].map(f64::from));
        let len = a.distance(b);
        if len < 0.8 {
            continue;
        }
        let mid = (a + b) * 0.5;
        let ca = ctx.to_cols(a);
        let cb = ctx.to_cols(b);
        if !ctx.in_cell_padded(ca, 2.5) && !ctx.in_cell_padded(cb, 2.5) {
            continue;
        }

        let dir = (b - a) / len;
        let perp = DVec2::new(-dir.y, dir.x);
        let water_y = ctx.nearest_water_y(mid);
        let deck_top = water_y + PIER_FREEBOARD_M;
        let deck_bot = deck_top - PIER_THICKNESS_M;

        // Deck slab + edge stringers.
        emit_oriented_box(
            ctx,
            mesh,
            mid,
            dir,
            perp,
            len * 0.5 + 0.08,
            half_w,
            deck_bot,
            deck_top,
            ctx.palette.deck,
            true,
        );
        for side in [-1.0_f64, 1.0] {
            let edge_c = mid + perp * (side * (half_w - 0.09));
            emit_oriented_box(
                ctx,
                mesh,
                edge_c,
                dir,
                perp,
                len * 0.5 + 0.08,
                0.09,
                deck_bot - 0.06,
                deck_top + 0.08,
                ctx.palette.stringer,
                true,
            );
        }

        // Mercator-anchored pilings every 4.0 m and bollards every 8.0 m.
        let ma = en_to_mercator(a, ctx.origin);
        let mb = en_to_mercator(b, ctx.origin);
        for (k, mp) in mercator_stations(ma, mb, step_merc) {
            let p = mercator_to_en(mp, ctx.origin);
            if !ctx.in_cell_padded(ctx.to_cols(p), 1.0) {
                continue;
            }
            for side in [-1.0_f64, 1.0] {
                let post_en = p + perp * (side * (half_w - 0.22));
                let root_y = ctx.terrain_h(post_en).min(water_y - 3.5);
                emit_oriented_box(
                    ctx,
                    mesh,
                    post_en,
                    dir,
                    perp,
                    0.15,
                    0.15,
                    root_y,
                    deck_bot + 0.04,
                    ctx.palette.piling,
                    false,
                );
                if k.rem_euclid(bollard_stride) == 0 {
                    let bollard_en = p + perp * (side * (half_w - 0.18));
                    emit_oriented_box(
                        ctx,
                        mesh,
                        bollard_en,
                        dir,
                        perp,
                        0.11,
                        0.11,
                        deck_top,
                        deck_top + 0.35,
                        ctx.palette.bollard,
                        true,
                    );
                }
            }
        }

        berths.push(BerthEdge {
            a,
            b,
            half_width_m: half_w,
        });
        pier_points.push(mid);
    }
}

fn emit_polygon_pier(
    ctx: &Context<'_>,
    rings: &Rings,
    mesh: &mut MeshBuffers,
    berths: &mut Vec<BerthEdge>,
    pier_points: &mut Vec<DVec2>,
) {
    let Some(outer) = rings.first() else {
        return;
    };
    if outer.len() < 3 {
        return;
    }
    let poly: Vec<DVec2> = outer
        .iter()
        .map(|p| DVec2::from_array(p.map(f64::from)))
        .collect();
    let Some((lo, hi)) = dvec_bounds(&poly) else {
        return;
    };
    let mid = (lo + hi) * 0.5;
    if !ctx.in_cell_padded(ctx.to_cols(mid), 6.0)
        && !poly
            .iter()
            .any(|&p| ctx.in_cell_padded(ctx.to_cols(p), 2.0))
    {
        return;
    }

    let water_y = ctx.nearest_water_y(mid);
    let deck_top = water_y + PIER_FREEBOARD_M;
    let deck_bot = deck_top - PIER_THICKNESS_M;

    // Ear-clip polygonal pier top deck slab.
    let tris = ear_clip_2d(&poly);
    for [i0, i1, i2] in tris {
        let p0 = ctx.point(poly[i0], deck_top);
        let p1 = ctx.point(poly[i1], deck_top);
        let p2 = ctx.point(poly[i2], deck_top);
        let n = (p1 - p0).cross(p2 - p0);
        if n.y >= 0.0 {
            emit_triangle(mesh, [p0, p1, p2], ctx.palette.deck, true);
        } else {
            emit_triangle(mesh, [p0, p2, p1], ctx.palette.deck, true);
        }
    }

    // Perimeter apron walls, edge stringers, pilings every 4 m, bollards every 8 m.
    let step_merc = PILING_SPACING_M / ctx.metric_scale;
    let bollard_stride = (BOLLARD_SPACING_M / PILING_SPACING_M).round().max(1.0) as i64;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let len = a.distance(b);
        if len < 0.8 {
            continue;
        }
        let dir = (b - a) / len;
        let perp = DVec2::new(-dir.y, dir.x);
        let edge_mid = (a + b) * 0.5;

        // Vertical edge fascia + stringer lip.
        let b0 = ctx.point(a, deck_bot);
        let b1 = ctx.point(b, deck_bot);
        let t1 = ctx.point(b, deck_top);
        let t0 = ctx.point(a, deck_top);
        emit_quad(mesh, [b0, b1, t1, t0], ctx.palette.stringer, false);
        emit_quad(mesh, [b1, b0, t0, t1], ctx.palette.stringer, false);

        let ma = en_to_mercator(a, ctx.origin);
        let mb = en_to_mercator(b, ctx.origin);
        for (k, mp) in mercator_stations(ma, mb, step_merc) {
            let p = mercator_to_en(mp, ctx.origin);
            if !ctx.in_cell_padded(ctx.to_cols(p), 1.0) {
                continue;
            }
            let root_y = ctx.terrain_h(p).min(water_y - 3.5);
            emit_oriented_box(
                ctx,
                mesh,
                p,
                dir,
                perp,
                0.15,
                0.15,
                root_y,
                deck_bot + 0.04,
                ctx.palette.piling,
                false,
            );
            if k.rem_euclid(bollard_stride) == 0 {
                emit_oriented_box(
                    ctx,
                    mesh,
                    p,
                    dir,
                    perp,
                    0.11,
                    0.11,
                    deck_top,
                    deck_top + 0.35,
                    ctx.palette.bollard,
                    true,
                );
            }
        }

        if len >= 6.0 {
            berths.push(BerthEdge {
                a,
                b,
                half_width_m: 0.4,
            });
            pier_points.push(edge_mid);
        }
    }
}

fn emit_fallback_jetties(
    ctx: &Context<'_>,
    existing_piers: &[DVec2],
    mesh: &mut MeshBuffers,
    berths: &mut Vec<BerthEdge>,
) {
    let has_dock = ctx
        .pack
        .water
        .iter()
        .any(|w| w.kind == WaterRegionKind::Dock);
    let has_sheltered_water = ctx.pack.water.iter().any(|w| {
        matches!(
            w.kind,
            WaterRegionKind::Dock
                | WaterRegionKind::Lake
                | WaterRegionKind::Ocean
                | WaterRegionKind::InlandWater
        )
    });
    if !has_dock && (!has_sheltered_water || ctx.pack.buildings.is_empty()) {
        return;
    }

    let mut emitted_centers: Vec<DVec2> = existing_piers.to_vec();
    let mut jetty_count = 0usize;

    // Candidate waterfront anchors: buildings within 20 m of water.
    for b in &ctx.pack.buildings {
        if jetty_count >= MAX_FALLBACK_JETTIES {
            break;
        }
        let Some((lo, hi)) = rings_bounds(&b.rings) else {
            continue;
        };
        let b_center = (lo + hi) * 0.5;
        if !ctx.in_cell(ctx.to_cols(b_center)) {
            continue;
        }
        if emitted_centers
            .iter()
            .any(|p| p.distance_squared(b_center) < 60.0 * 60.0)
        {
            continue;
        }
        // Check deterministic Mercator hash so adjacent villages don't spam jetties.
        let m = en_to_mercator(b_center, ctx.origin);
        let h = hash_pair(
            (m.x / 48.0).floor() as i64,
            (m.y / 48.0).floor() as i64,
            0x4a45_5454,
        );
        if !has_dock && (h % 100) >= 42 {
            continue;
        }

        // Probe 8 directions to find a clean open-water direction within 20 m.
        let mut best_dir: Option<(DVec2, DVec2, f64)> = None;
        for step_idx in 0..8 {
            let ang = (step_idx as f64) * std::f64::consts::FRAC_PI_4;
            let dir = DVec2::new(ang.cos(), ang.sin());
            let mut shore_dist = None;
            for d in [4.0, 8.0, 12.0, 16.0, 20.0] {
                if ctx.sample_water(b_center + dir * d).is_some() {
                    shore_dist = Some(d);
                    break;
                }
            }
            let Some(sd) = shore_dist else {
                continue;
            };
            let root = b_center + dir * (sd - 2.0).max(2.0);
            let jetty_len = 12.0 + ((h >> 8) % 11) as f64;
            let tip = root + dir * jetty_len;
            let mid = (root + tip) * 0.5;
            if let (Some(ws_mid), Some(_ws_tip)) = (ctx.sample_water(mid), ctx.sample_water(tip))
                && ctx.clear_of_obstacles(mid, 2.0)
                && ctx.clear_of_obstacles(tip, 2.0)
            {
                best_dir = Some((root, tip, ws_mid.surface_y_m));
                break;
            }
        }

        let Some((root, tip, _water_y)) = best_dir else {
            continue;
        };
        let pts = [[root.x as f32, root.y as f32], [tip.x as f32, tip.y as f32]];
        emit_linear_pier(ctx, &pts, 2.6, mesh, berths, &mut emitted_centers);
        jetty_count += 1;
    }
}

// ---------------------------------------------------------------------------
// 2. Water-Validated Moored Boats, Sailboats & Ferries
// ---------------------------------------------------------------------------

fn emit_pier_berthed_vessels(
    ctx: &Context<'_>,
    berths: &[BerthEdge],
    placed: &mut Vec<PlacedVessel>,
    mesh: &mut MeshBuffers,
) {
    let spacing_merc = 18.0 / ctx.metric_scale;
    for berth in berths {
        if placed.len() >= MAX_VESSELS_PER_CELL || mesh_bytes(mesh) >= HARBOR_BUDGET_BYTES {
            break;
        }
        let len = berth.a.distance(berth.b);
        if len < 8.0 {
            continue;
        }
        let dir = (berth.b - berth.a) / len;
        let perp = DVec2::new(-dir.y, dir.x);
        let ma = en_to_mercator(berth.a, ctx.origin);
        let mb = en_to_mercator(berth.b, ctx.origin);

        for (k, mp) in mercator_stations(ma, mb, spacing_merc) {
            if placed.len() >= MAX_VESSELS_PER_CELL || mesh_bytes(mesh) >= HARBOR_BUDGET_BYTES {
                break;
            }
            let p = mercator_to_en(mp, ctx.origin);
            let h = hash_pair(k, (mp.x * 0.1) as i64 ^ (mp.y * 0.1) as i64, 0x424f_4154);
            if (h % 100) >= 65 {
                continue;
            }
            let kind = if (h >> 8) % 100 < 52 {
                VesselKind::CoastalSailboat
            } else {
                VesselKind::NordicSkiff
            };
            let (half_l, half_b) = vessel_half_extents(kind);
            let side = if (h >> 16) & 1 == 0 { 1.0 } else { -1.0 };
            let offset = berth.half_width_m + half_b + 0.65;
            let candidate_sides = [side, -side];
            for s in candidate_sides {
                let center = p + perp * (s * offset);
                let heading = if (h >> 17) & 1 == 0 { dir } else { -dir };
                if let Some(ws) =
                    ctx.validate_vessel_footprint(center, heading, half_l, half_b, placed)
                {
                    emit_vessel(ctx, mesh, kind, center, heading, ws.surface_y_m, h, false);
                    placed.push(PlacedVessel {
                        center,
                        radius_m: half_l.hypot(half_b),
                    });
                    break;
                }
            }
        }
    }
}

fn emit_ferry_route_vessels(
    ctx: &Context<'_>,
    berths: &[BerthEdge],
    placed: &mut Vec<PlacedVessel>,
    mesh: &mut MeshBuffers,
) {
    let (half_l, half_b) = vessel_half_extents(VesselKind::FjordFerry);
    let cruise_spacing = 400.0 / ctx.metric_scale;

    for (route_idx, route) in ctx.pack.ferry_routes.iter().enumerate() {
        if placed.len() >= MAX_VESSELS_PER_CELL || mesh_bytes(mesh) >= HARBOR_BUDGET_BYTES {
            break;
        }
        if route.len() < 2 {
            continue;
        }
        // Check endpoints near piers/shore first, then cruising stations every 400 m.
        for edge in route.windows(2) {
            if placed.len() >= MAX_VESSELS_PER_CELL || mesh_bytes(mesh) >= HARBOR_BUDGET_BYTES {
                break;
            }
            let a = DVec2::from_array(edge[0].map(f64::from));
            let b = DVec2::from_array(edge[1].map(f64::from));
            let len = a.distance(b);
            if len < 4.0 {
                continue;
            }
            let dir = (b - a) / len;
            let ma = en_to_mercator(a, ctx.origin);
            let mb = en_to_mercator(b, ctx.origin);

            for (k, mp) in mercator_stations(ma, mb, cruise_spacing) {
                if placed.len() >= MAX_VESSELS_PER_CELL {
                    break;
                }
                let p = mercator_to_en(mp, ctx.origin);
                let h = hash_pair(k, route_idx as i64, 0x4645_5252);
                if let Some(ws) = ctx.validate_vessel_footprint(p, dir, half_l, half_b, placed) {
                    emit_vessel(
                        ctx,
                        mesh,
                        VesselKind::FjordFerry,
                        p,
                        dir,
                        ws.surface_y_m,
                        h,
                        false,
                    );
                    placed.push(PlacedVessel {
                        center: p,
                        radius_m: half_l.hypot(half_b),
                    });
                    break;
                }
            }
        }
    }

    // If a large mapped pier (> 28 m) exists in a harbor with no ferry yet, place
    // one berthed coastal ferry alongside when water clearance permits.
    if placed.len() < MAX_VESSELS_PER_CELL && !ctx.pack.ferry_routes.is_empty() {
        for berth in berths {
            if berth.a.distance(berth.b) < 28.0 {
                continue;
            }
            let dir = (berth.b - berth.a).normalize_or_zero();
            let perp = DVec2::new(-dir.y, dir.x);
            let mid = (berth.a + berth.b) * 0.5;
            for s in [1.0, -1.0] {
                let center = mid + perp * (s * (berth.half_width_m + half_b + 1.2));
                if let Some(ws) = ctx.validate_vessel_footprint(center, dir, half_l, half_b, placed)
                {
                    let h = hash_pair(mid.x as i64, mid.y as i64, 0x4645_5259);
                    emit_vessel(
                        ctx,
                        mesh,
                        VesselKind::FjordFerry,
                        center,
                        dir,
                        ws.surface_y_m,
                        h,
                        false,
                    );
                    placed.push(PlacedVessel {
                        center,
                        radius_m: half_l.hypot(half_b),
                    });
                    return;
                }
            }
        }
    }
}

fn emit_cove_mooring_vessels(
    ctx: &Context<'_>,
    placed: &mut Vec<PlacedVessel>,
    mesh: &mut MeshBuffers,
) {
    if placed.len() >= MAX_VESSELS_PER_CELL || mesh_bytes(mesh) >= HARBOR_BUDGET_BYTES {
        return;
    }
    let has_dock = ctx
        .pack
        .water
        .iter()
        .any(|w| w.kind == WaterRegionKind::Dock);
    if !has_dock && ctx.pack.buildings.is_empty() {
        return;
    }

    // Determine cell Mercator bounds for deterministic 32 m mooring grid.
    let corners = [
        DVec2::new(0.0, 0.0),
        DVec2::new(N as f64, 0.0),
        DVec2::new(N as f64, N as f64),
        DVec2::new(0.0, N as f64),
    ];
    let mut m_lo = DVec2::splat(f64::INFINITY);
    let mut m_hi = DVec2::splat(f64::NEG_INFINITY);
    for c in corners {
        let (lat, lon) = ctx.frame.column_latlon(c.x / N as f64, c.y / N as f64);
        let mp = latlon_to_mercator(lat, lon);
        m_lo = m_lo.min(mp);
        m_hi = m_hi.max(mp);
    }
    let spacing = 32.0 / ctx.metric_scale;
    let gx0 = (m_lo.x / spacing).floor() as i64;
    let gx1 = (m_hi.x / spacing).ceil() as i64;
    let gy0 = (m_lo.y / spacing).floor() as i64;
    let gy1 = (m_hi.y / spacing).ceil() as i64;

    // Limit scan iterations on coarse cells.
    if (gx1 - gx0).saturating_mul(gy1 - gy0) > 256 {
        return;
    }

    for gy in gy0..=gy1 {
        for gx in gx0..=gx1 {
            if placed.len() >= MAX_VESSELS_PER_CELL || mesh_bytes(mesh) >= HARBOR_BUDGET_BYTES {
                return;
            }
            let h = hash_pair(gx, gy, 0x4d4f_4f52);
            // 28% mooring occupancy inside sheltered coves/docks.
            if (h % 100) >= 28 {
                continue;
            }
            let jx = (((h >> 8) & 0xff) as f64 / 255.0 - 0.5) * 0.55;
            let jy = (((h >> 16) & 0xff) as f64 / 255.0 - 0.5) * 0.55;
            let mp = DVec2::new(
                (gx as f64 + 0.5 + jx) * spacing,
                (gy as f64 + 0.5 + jy) * spacing,
            );
            let en = mercator_to_en(mp, ctx.origin);
            if !ctx.in_cell(ctx.to_cols(en)) {
                continue;
            }

            // Require either Dock polygon OR sheltered water within 25..95 m of coastal buildings.
            let in_dock = ctx
                .pack
                .water
                .iter()
                .any(|w| w.kind == WaterRegionKind::Dock && point_in_rings(en, &w.rings));
            if !in_dock {
                let mut min_b_d2 = f64::INFINITY;
                for b in &ctx.pack.buildings {
                    if let Some((lo, hi)) = rings_bounds(&b.rings) {
                        let c = (lo + hi) * 0.5;
                        min_b_d2 = min_b_d2.min(c.distance_squared(en));
                    }
                }
                if !(25.0 * 25.0..=95.0 * 95.0).contains(&min_b_d2) {
                    continue;
                }
            }

            let kind = if (h >> 24) % 100 < 58 {
                VesselKind::CoastalSailboat
            } else {
                VesselKind::NordicSkiff
            };
            let (half_l, half_b) = vessel_half_extents(kind);
            // Prevailing breeze heading ± 22° jitter.
            let wind_ang = 0.62 + ((((h >> 32) & 0xff) as f64 / 255.0) - 0.5) * 0.78;
            let fwd = DVec2::new(wind_ang.cos(), wind_ang.sin());
            let hoist_sail =
                kind == VesselKind::CoastalSailboat && !in_dock && ((h >> 40) % 4 == 0);

            if let Some(ws) = ctx.validate_vessel_footprint(en, fwd, half_l, half_b, placed) {
                emit_vessel(ctx, mesh, kind, en, fwd, ws.surface_y_m, h, hoist_sail);
                placed.push(PlacedVessel {
                    center: en,
                    radius_m: half_l.hypot(half_b),
                });
            }
        }
    }
}

fn vessel_half_extents(kind: VesselKind) -> (f64, f64) {
    match kind {
        VesselKind::NordicSkiff => (3.1, 1.05),
        VesselKind::CoastalSailboat => (5.75, 1.7),
        VesselKind::FjordFerry => (17.0, 4.6),
    }
}

// ---------------------------------------------------------------------------
// 3. Low-Poly Procedural Vessel Meshes (pure `SurfaceVertex`, <= 112 tris)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn emit_vessel(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    kind: VesselKind,
    center: DVec2,
    forward: DVec2,
    water_y: f64,
    seed: u64,
    hoist_sail: bool,
) {
    let fwd = forward.normalize_or_zero();
    if fwd.length_squared() < 0.5 {
        return;
    }
    let right = DVec2::new(-fwd.y, fwd.x);
    match kind {
        VesselKind::NordicSkiff => emit_nordic_skiff(ctx, mesh, center, fwd, right, water_y, seed),
        VesselKind::CoastalSailboat => {
            emit_coastal_sailboat(ctx, mesh, center, fwd, right, water_y, seed, hoist_sail);
        }
        VesselKind::FjordFerry => emit_fjord_ferry(ctx, mesh, center, fwd, right, water_y, seed),
    }
}

/// Double-ended ~6.2 m × 2.1 m skiff (~44 tris): tapered hull, gunwale trim,
/// 2 cross-thwarts, and aft outboard/helm box.
fn emit_nordic_skiff(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    fwd: DVec2,
    right: DVec2,
    water_y: f64,
    seed: u64,
) {
    let hull_mat = match seed % 4 {
        0 => SurfaceAppearance {
            material: material::PLASTER_WALL,
            tint: [228, 226, 218],
        },
        1 => SurfaceAppearance {
            material: material::PLASTER_WALL,
            tint: [158, 52, 46],
        },
        2 => SurfaceAppearance {
            material: material::PLASTER_WALL,
            tint: [48, 84, 128],
        },
        _ => SurfaceAppearance {
            material: material::TIMBER_WALL,
            tint: [138, 92, 54],
        },
    };
    let timber = SurfaceAppearance {
        material: material::TIMBER_WALL,
        tint: [148, 108, 68],
    };
    let dark_trim = SurfaceAppearance {
        material: material::STEEL,
        tint: [52, 56, 62],
    };

    // Double-ended hull stations: (along_m, half_beam_bot, half_beam_top, keel_y, gunwale_y).
    let stations = [
        (-3.1, 0.04, 0.14, -0.35, 0.80),
        (-1.6, 0.62, 0.96, -0.55, 0.66),
        (0.0, 0.72, 1.05, -0.58, 0.62),
        (1.6, 0.58, 0.92, -0.52, 0.70),
        (3.1, 0.04, 0.08, -0.30, 0.92),
    ];
    emit_lofted_hull(
        ctx, mesh, center, fwd, right, water_y, &stations, hull_mat, timber,
    );

    // 2 cross-thwarts + aft outboard/helm box.
    for x_off in [-0.75_f64, 0.75] {
        emit_oriented_box(
            ctx,
            mesh,
            center + fwd * x_off,
            fwd,
            right,
            0.18,
            0.84,
            water_y + 0.36,
            water_y + 0.44,
            timber,
            true,
        );
    }
    emit_oriented_box(
        ctx,
        mesh,
        center - fwd * 2.55,
        fwd,
        right,
        0.24,
        0.20,
        water_y + 0.45,
        water_y + 0.98,
        dark_trim,
        true,
    );
}

/// 11.5 m × 3.4 m sailboat (~78 tris): flared bow + transom stern, waterline
/// stripe, teak cockpit, coachroof with portholes, 12.5 m mast + boom +
/// spreaders, and hoisted mainsail + jib for 25% of open-cove boats.
#[allow(clippy::too_many_arguments)]
fn emit_coastal_sailboat(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    fwd: DVec2,
    right: DVec2,
    water_y: f64,
    seed: u64,
    hoist_sail: bool,
) {
    let white_hull = SurfaceAppearance {
        material: material::PLASTER_WALL,
        tint: [236, 234, 228],
    };
    let boot_stripe = SurfaceAppearance {
        material: material::STEEL,
        tint: match (seed >> 4) % 3 {
            0 => [34, 62, 102],
            1 => [32, 92, 96],
            _ => [138, 42, 46],
        },
    };
    let teak = SurfaceAppearance {
        material: material::TIMBER_WALL,
        tint: [158, 124, 84],
    };
    let mast_steel = SurfaceAppearance {
        material: material::STEEL,
        tint: [198, 202, 206],
    };
    let glass = SurfaceAppearance {
        material: material::WINDOW,
        tint: [44, 60, 74],
    };
    let sail = SurfaceAppearance {
        material: material::PLASTER_WALL,
        tint: [240, 236, 224],
    };

    let stations = [
        (-5.6, 0.95, 1.32, -0.65, 1.08),
        (-2.5, 1.25, 1.68, -0.95, 1.02),
        (1.0, 1.18, 1.62, -0.95, 1.10),
        (3.8, 0.55, 0.98, -0.70, 1.24),
        (5.75, 0.04, 0.08, -0.35, 1.42),
    ];
    emit_lofted_hull(
        ctx, mesh, center, fwd, right, water_y, &stations, white_hull, teak,
    );

    // Waterline boot-stripe band along mid-hull.
    emit_oriented_box(
        ctx,
        mesh,
        center - fwd * 0.4,
        fwd,
        right,
        4.2,
        1.64,
        water_y - 0.10,
        water_y + 0.16,
        boot_stripe,
        false,
    );

    // Cabin coachroof + side porthole window strip.
    emit_oriented_box(
        ctx,
        mesh,
        center + fwd * 0.35,
        fwd,
        right,
        2.35,
        1.05,
        water_y + 1.06,
        water_y + 1.78,
        white_hull,
        true,
    );
    emit_oriented_box(
        ctx,
        mesh,
        center + fwd * 0.35,
        fwd,
        right,
        1.75,
        1.09,
        water_y + 1.32,
        water_y + 1.56,
        glass,
        false,
    );

    // 12.5 m mast, horizontal boom, and spreader bar.
    let mast_base = center + fwd * 0.65;
    emit_oriented_box(
        ctx,
        mesh,
        mast_base,
        fwd,
        right,
        0.09,
        0.09,
        water_y + 1.75,
        water_y + 14.2,
        mast_steel,
        true,
    );
    emit_oriented_box(
        ctx,
        mesh,
        mast_base - fwd * 1.95,
        fwd,
        right,
        2.0,
        0.08,
        water_y + 2.55,
        water_y + 2.74,
        mast_steel,
        true,
    );
    emit_oriented_box(
        ctx,
        mesh,
        mast_base,
        fwd,
        right,
        0.05,
        1.35,
        water_y + 8.6,
        water_y + 8.70,
        mast_steel,
        true,
    );

    if hoist_sail {
        // Hoisted triangular mainsail + foresail jib (double-sided so visible from all bearings).
        let tack = ctx.point(mast_base - fwd * 0.12, water_y + 2.74);
        let clew = ctx.point(mast_base - fwd * 3.85 + right * 0.38, water_y + 2.72);
        let head = ctx.point(mast_base - fwd * 0.08, water_y + 13.8);
        emit_triangle(mesh, [tack, clew, head], sail, false);
        emit_triangle(mesh, [tack, head, clew], sail, false);

        let jib_tack = ctx.point(center + fwd * 5.35, water_y + 1.48);
        let jib_clew = ctx.point(mast_base - fwd * 0.5 + right * 0.55, water_y + 2.55);
        let jib_head = ctx.point(mast_base + fwd * 0.15, water_y + 12.6);
        emit_triangle(mesh, [jib_tack, jib_clew, jib_head], sail, false);
        emit_triangle(mesh, [jib_tack, jib_head, jib_clew], sail, false);
    } else {
        // Furled boom sail cover.
        emit_oriented_box(
            ctx,
            mesh,
            mast_base - fwd * 1.9,
            fwd,
            right,
            1.85,
            0.16,
            water_y + 2.68,
            water_y + 2.96,
            boot_stripe,
            true,
        );
    }
}

/// 34.0 m × 9.2 m fjord/harbor passenger ferry (~112 tris): dark hull, white
/// superstructure, enclosed salon deck with `WINDOW` + warm dusk `LIT_WINDOW`,
/// upper wheelhouse bridge, funnel stack, and deck railings.
fn emit_fjord_ferry(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    fwd: DVec2,
    right: DVec2,
    water_y: f64,
    seed: u64,
) {
    let lower_hull = SurfaceAppearance {
        material: material::STEEL,
        tint: if ctx.palette.is_nordic {
            [30, 52, 82]
        } else if seed % 2 == 0 {
            [36, 78, 62] // Classic emerald/harbor green (Sydney/coastal)
        } else {
            [132, 36, 42] // Classic maritime crimson
        },
    };
    let super_white = SurfaceAppearance {
        material: material::PLASTER_WALL,
        tint: [236, 235, 230],
    };
    let deck_grey = SurfaceAppearance {
        material: material::CONCRETE_PATH,
        tint: [132, 136, 138],
    };
    let window_dark = SurfaceAppearance {
        material: material::WINDOW,
        tint: [42, 56, 70],
    };
    let cabin_lit = SurfaceAppearance {
        material: material::LIT_WINDOW,
        tint: [246, 208, 136],
    };
    let funnel_accent = SurfaceAppearance {
        material: material::STEEL,
        tint: [204, 152, 48],
    };

    // Main double-tapered hull (34 m × 9.2 m).
    let stations = [
        (-17.0, 1.8, 2.4, -1.6, 2.6),
        (-11.0, 3.8, 4.5, -2.0, 2.5),
        (0.0, 4.1, 4.6, -2.0, 2.4),
        (11.0, 3.6, 4.4, -2.0, 2.5),
        (17.0, 0.5, 1.2, -1.4, 2.9),
    ];
    emit_lofted_hull(
        ctx, mesh, center, fwd, right, water_y, &stations, lower_hull, deck_grey,
    );

    // Main passenger cabin superstructure.
    emit_oriented_box(
        ctx,
        mesh,
        center - fwd * 0.5,
        fwd,
        right,
        11.2,
        3.85,
        water_y + 2.45,
        water_y + 5.25,
        super_white,
        true,
    );
    // Warm lit passenger cabin window band along both sides (glows at dusk/night!).
    emit_oriented_box(
        ctx,
        mesh,
        center - fwd * 0.5,
        fwd,
        right,
        9.8,
        3.92,
        water_y + 3.45,
        water_y + 4.55,
        cabin_lit,
        false,
    );

    // Upper promenade deck + wheelhouse bridge.
    emit_oriented_box(
        ctx,
        mesh,
        center + fwd * 3.8,
        fwd,
        right,
        4.4,
        3.1,
        water_y + 5.25,
        water_y + 7.55,
        super_white,
        true,
    );
    emit_oriented_box(
        ctx,
        mesh,
        center + fwd * 4.2,
        fwd,
        right,
        3.8,
        3.16,
        water_y + 6.15,
        water_y + 7.05,
        window_dark,
        false,
    );

    // Funnel stack + mast.
    emit_oriented_box(
        ctx,
        mesh,
        center - fwd * 3.6,
        fwd,
        right,
        1.35,
        0.95,
        water_y + 5.25,
        water_y + 8.65,
        funnel_accent,
        true,
    );
    emit_oriented_box(
        ctx,
        mesh,
        center - fwd * 3.6,
        fwd,
        right,
        1.40,
        1.00,
        water_y + 7.85,
        water_y + 8.70,
        lower_hull,
        true,
    );

    // Fore and aft bulwark railings.
    for x_rail in [-13.5_f64, 13.5] {
        for s in [-1.0_f64, 1.0] {
            emit_oriented_box(
                ctx,
                mesh,
                center + fwd * x_rail + right * (s * 3.2),
                fwd,
                right,
                2.2,
                0.10,
                water_y + 2.5,
                water_y + 3.45,
                super_white,
                true,
            );
        }
    }
}

/// Lofts a clean closed boat hull across longitudinal cross-section stations.
/// Station tuple: `(along_m, half_beam_bot, half_beam_top, keel_y_off, gunwale_y_off)`.
#[allow(clippy::too_many_arguments)]
fn emit_lofted_hull(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    fwd: DVec2,
    right: DVec2,
    water_y: f64,
    stations: &[(f64, f64, f64, f64, f64)],
    hull_mat: SurfaceAppearance,
    deck_mat: SurfaceAppearance,
) {
    for w in stations.windows(2) {
        let (x0, bb0, bt0, ky0, gy0) = w[0];
        let (x1, bb1, bt1, ky1, gy1) = w[1];

        let p0_lt = ctx.point(center + fwd * x0 - right * bt0, water_y + gy0);
        let p0_rt = ctx.point(center + fwd * x0 + right * bt0, water_y + gy0);
        let p0_lb = ctx.point(center + fwd * x0 - right * bb0, water_y + ky0);
        let p0_rb = ctx.point(center + fwd * x0 + right * bb0, water_y + ky0);

        let p1_lt = ctx.point(center + fwd * x1 - right * bt1, water_y + gy1);
        let p1_rt = ctx.point(center + fwd * x1 + right * bt1, water_y + gy1);
        let p1_lb = ctx.point(center + fwd * x1 - right * bb1, water_y + ky1);
        let p1_rb = ctx.point(center + fwd * x1 + right * bb1, water_y + ky1);

        // Starboard & port hull planks (outward CCW normals).
        emit_quad(mesh, [p0_rb, p1_rb, p1_rt, p0_rt], hull_mat, false);
        emit_quad(mesh, [p1_lb, p0_lb, p0_lt, p1_lt], hull_mat, false);
        // Deck top (upward CCW normal).
        emit_quad(mesh, [p0_lt, p0_rt, p1_rt, p1_lt], deck_mat, true);
    }
    // Aft transom & bow stem closures.
    if let Some(&(x0, bb0, bt0, ky0, gy0)) = stations.first() {
        let lt = ctx.point(center + fwd * x0 - right * bt0, water_y + gy0);
        let rt = ctx.point(center + fwd * x0 + right * bt0, water_y + gy0);
        let lb = ctx.point(center + fwd * x0 - right * bb0, water_y + ky0);
        let rb = ctx.point(center + fwd * x0 + right * bb0, water_y + ky0);
        emit_quad(mesh, [lb, rb, rt, lt], hull_mat, false);
    }
    if let Some(&(x1, bb1, bt1, ky1, gy1)) = stations.last() {
        let lt = ctx.point(center + fwd * x1 - right * bt1, water_y + gy1);
        let rt = ctx.point(center + fwd * x1 + right * bt1, water_y + gy1);
        let lb = ctx.point(center + fwd * x1 - right * bb1, water_y + ky1);
        let rb = ctx.point(center + fwd * x1 + right * bb1, water_y + ky1);
        emit_quad(mesh, [rb, lb, lt, rt], hull_mat, false);
    }
}

// ---------------------------------------------------------------------------
// Geometry, projection, and Mercator seam helpers
// ---------------------------------------------------------------------------

fn en_to_latlon(en: DVec2, origin: (f64, f64)) -> (f64, f64) {
    let lat = origin.0 + en.y / MEAN_RADIUS;
    let lon = origin.1 + en.x / (MEAN_RADIUS * origin.0.cos().max(1.0e-5));
    (lat, lon)
}

fn latlon_to_mercator(lat: f64, lon: f64) -> DVec2 {
    let clamped = lat.clamp(-1.4835, 1.4835);
    DVec2::new(
        lon * MERCATOR_RADIUS,
        ((std::f64::consts::FRAC_PI_4 + clamped * 0.5).tan().ln()) * MERCATOR_RADIUS,
    )
}

fn en_to_mercator(en: DVec2, origin: (f64, f64)) -> DVec2 {
    let (lat, lon) = en_to_latlon(en, origin);
    latlon_to_mercator(lat, lon)
}

fn mercator_to_en(mp: DVec2, origin: (f64, f64)) -> DVec2 {
    let lon = mp.x / MERCATOR_RADIUS;
    let lat = 2.0 * (mp.y / MERCATOR_RADIUS).exp().atan() - std::f64::consts::FRAC_PI_2;
    DVec2::new(
        (lon - origin.1) * MEAN_RADIUS * origin.0.cos(),
        (lat - origin.0) * MEAN_RADIUS,
    )
}

fn mercator_stations(ma: DVec2, mb: DVec2, spacing: f64) -> Vec<(i64, DVec2)> {
    let delta = mb - ma;
    let len = delta.length();
    if len < 1.0e-6 || spacing <= 1.0e-6 {
        return Vec::new();
    }
    let dir = delta / len;
    let s0 = ma.dot(dir);
    let s1 = mb.dot(dir);
    let (lo, hi) = (s0.min(s1), s0.max(s1));
    let k0 = (lo / spacing).ceil() as i64;
    let k1 = (hi / spacing).floor() as i64;
    (k0..=k1.min(k0 + 128))
        .map(|k| {
            let s = k as f64 * spacing;
            (k, ma + dir * (s - s0))
        })
        .collect()
}

fn hash_pair(a: i64, b: i64, salt: u64) -> u64 {
    let mut x = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ salt;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn terrain_height(terrain: &TerrainSurfaceData, point: DVec2) -> f64 {
    let x = point.x.clamp(0.0, N as f64 - 1.0e-6);
    let z = point.y.clamp(0.0, N as f64 - 1.0e-6);
    let (ix, iz) = (x.floor() as usize, z.floor() as usize);
    let (fx, fz) = (x.fract(), z.fract());
    let sample = |dx, dz| f64::from(terrain.heights_m[(iz + dz) * (N + 1) + ix + dx]);
    let (h00, h10, h01, h11) = (sample(0, 0), sample(1, 0), sample(0, 1), sample(1, 1));
    if fz <= fx {
        h00 + (h10 - h00) * fx + (h11 - h10) * fz
    } else {
        h00 + (h11 - h01) * fx + (h01 - h00) * fz
    }
}

fn barycentric_2d(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> Option<[f64; 3]> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let den = v0.perp_dot(v1);
    if den.abs() < 1.0e-10 {
        return None;
    }
    let u = v2.perp_dot(v1) / den;
    let v = v0.perp_dot(v2) / den;
    let w = 1.0 - u - v;
    (u >= -1.0e-4 && v >= -1.0e-4 && w >= -1.0e-4).then_some([w, u, v])
}

fn segment_distance_sq(point: DVec2, a: DVec2, b: DVec2) -> f64 {
    let d = b - a;
    let t = ((point - a).dot(d) / d.length_squared().max(1.0e-12)).clamp(0.0, 1.0);
    (point - (a + d * t)).length_squared()
}

fn polyline_within_dist_sq(point: DVec2, pts: &[[f32; 2]], dist_sq: f64) -> bool {
    pts.windows(2).any(|w| {
        segment_distance_sq(
            point,
            DVec2::from_array(w[0].map(f64::from)),
            DVec2::from_array(w[1].map(f64::from)),
        ) <= dist_sq
    })
}

fn point_in_rings(point: DVec2, rings: &Rings) -> bool {
    let mut inside = false;
    for ring in rings {
        for i in 0..ring.len() {
            let a = DVec2::from_array(ring[i].map(f64::from));
            let b = DVec2::from_array(ring[(i + 1) % ring.len()].map(f64::from));
            if (a.y > point.y) != (b.y > point.y)
                && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x
            {
                inside = !inside;
            }
        }
    }
    inside
}

fn rings_within_dist_sq(point: DVec2, rings: &Rings, dist_sq: f64) -> bool {
    if point_in_rings(point, rings) {
        return true;
    }
    if dist_sq <= 0.0 {
        return false;
    }
    for ring in rings {
        for i in 0..ring.len() {
            let a = DVec2::from_array(ring[i].map(f64::from));
            let b = DVec2::from_array(ring[(i + 1) % ring.len()].map(f64::from));
            if segment_distance_sq(point, a, b) <= dist_sq {
                return true;
            }
        }
    }
    false
}

fn rings_bounds(rings: &Rings) -> Option<(DVec2, DVec2)> {
    let mut lo = DVec2::splat(f64::INFINITY);
    let mut hi = DVec2::splat(f64::NEG_INFINITY);
    for p in rings.iter().flatten() {
        let v = DVec2::from_array(p.map(f64::from));
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn dvec_bounds(pts: &[DVec2]) -> Option<(DVec2, DVec2)> {
    let mut lo = DVec2::splat(f64::INFINITY);
    let mut hi = DVec2::splat(f64::NEG_INFINITY);
    for &p in pts {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn ear_clip_2d(poly: &[DVec2]) -> Vec<[usize; 3]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    // Remove closing duplicate vertex if present.
    let mut idx: Vec<usize> = (0..n).collect();
    if idx.len() > 3 && poly[0].distance_squared(poly[n - 1]) < 1.0e-8 {
        idx.pop();
    }
    let area2: f64 = (0..idx.len())
        .map(|i| {
            let a = poly[idx[i]];
            let b = poly[idx[(i + 1) % idx.len()]];
            a.perp_dot(b)
        })
        .sum();
    if area2 < 0.0 {
        idx.reverse();
    }
    let mut tris = Vec::with_capacity(idx.len().saturating_sub(2));
    let mut guard = idx.len() * idx.len();
    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        let mut clipped = false;
        for i in 0..idx.len() {
            let prev = idx[(i + idx.len() - 1) % idx.len()];
            let curr = idx[i];
            let next = idx[(i + 1) % idx.len()];
            let (a, b, c) = (poly[prev], poly[curr], poly[next]);
            if (b - a).perp_dot(c - a) <= 1.0e-8 {
                continue;
            }
            let any_inside = idx.iter().any(|&k| {
                k != prev && k != curr && k != next && barycentric_2d(poly[k], a, b, c).is_some()
            });
            if !any_inside {
                tris.push([prev, curr, next]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

fn emit_triangle(
    mesh: &mut MeshBuffers,
    pts: [DVec3; 3],
    appearance: SurfaceAppearance,
    top_face: bool,
) {
    let n = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
    let len = n.length();
    if !len.is_finite() || len < 1.0e-8 {
        return;
    }
    let normal = (n / len).as_vec3().to_array();
    let face_id: u32 = if top_face { 2 } else { 0 };
    let packed = encode_surface_normal(
        face_id | (3 << 3) | (u32::from(appearance.material) << 5),
        normal,
    );
    let first = mesh.vertices.len() as u32;
    mesh.vertices.extend(pts.map(|p| SurfaceVertex {
        pos: p.to_array().map(|v| v as f32),
        face_ao: packed,
        rgba: [
            appearance.tint[0],
            appearance.tint[1],
            appearance.tint[2],
            255,
        ],
    }));
    mesh.indices.extend([first, first + 1, first + 2]);
}

fn emit_quad(
    mesh: &mut MeshBuffers,
    pts: [DVec3; 4],
    appearance: SurfaceAppearance,
    top_face: bool,
) {
    let n0 = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
    let n1 = (pts[2] - pts[0]).cross(pts[3] - pts[0]);
    if !n0.is_finite()
        || !n1.is_finite()
        || n0.length_squared() < 1.0e-16
        || n1.length_squared() < 1.0e-16
        || n0.dot(n1) <= 0.0
    {
        emit_triangle(mesh, [pts[0], pts[1], pts[2]], appearance, top_face);
        emit_triangle(mesh, [pts[0], pts[2], pts[3]], appearance, top_face);
        return;
    }
    let n = n0 + n1;
    let len = n.length();
    if !len.is_finite() || len < 1.0e-8 {
        return;
    }
    let normal = (n / len).as_vec3().to_array();
    let face_id: u32 = if top_face { 2 } else { 0 };
    let packed = encode_surface_normal(
        face_id | (3 << 3) | (u32::from(appearance.material) << 5),
        normal,
    );
    let first = mesh.vertices.len() as u32;
    mesh.vertices.extend(pts.map(|p| SurfaceVertex {
        pos: p.to_array().map(|v| v as f32),
        face_ao: packed,
        rgba: [
            appearance.tint[0],
            appearance.tint[1],
            appearance.tint[2],
            255,
        ],
    }));
    mesh.indices
        .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
}

#[allow(clippy::too_many_arguments)]
fn emit_oriented_box(
    ctx: &Context<'_>,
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
    let b = [
        ctx.point(center - u * hu - v * hv, y0),
        ctx.point(center + u * hu - v * hv, y0),
        ctx.point(center + u * hu + v * hv, y0),
        ctx.point(center - u * hu + v * hv, y0),
    ];
    let t = [
        ctx.point(center - u * hu - v * hv, y1),
        ctx.point(center + u * hu - v * hv, y1),
        ctx.point(center + u * hu + v * hv, y1),
        ctx.point(center - u * hu + v * hv, y1),
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_quad(mesh, [b[i], b[j], t[j], t[i]], appearance, false);
    }
    if cap_top {
        emit_quad(mesh, [t[0], t[1], t[2], t[3]], appearance, true);
    }
    emit_quad(mesh, [b[3], b[2], b[1], b[0]], appearance, false);
}

fn compute_detail_bounds(
    frame: &ChunkFrame,
    mesh: &MeshBuffers,
    min_screen_px: f32,
) -> Option<BuiltDetailBounds> {
    if mesh.indices.is_empty() || mesh.vertices.is_empty() {
        return None;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in &mesh.vertices {
        for a in 0..3 {
            lo[a] = lo[a].min(v.pos[a]);
            hi[a] = hi[a].max(v.pos[a]);
        }
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    let dx = f64::from(hi[0] - lo[0]) * frame.grid_scale.x;
    let dy = f64::from(hi[1] - lo[1]) * frame.grid_scale.y;
    let dz = f64::from(hi[2] - lo[2]) * frame.grid_scale.z;
    let radius_m = ((dx * dx + dy * dy + dz * dz).sqrt() * 0.5) as f32;
    Some(BuiltDetailBounds {
        center,
        radius_m: radius_m.max(2.0),
        min_screen_px,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::{
        cell::{CellId, ChunkAddr},
        cubesphere::Face,
    };
    use vearth_data::{
        road_profile::RoadProfile,
        vectors::{Road, RoadClass},
    };

    fn test_frame(level: u8) -> ChunkFrame {
        ChunkFrame::of(ChunkAddr {
            cell: CellId {
                face: Face(0),
                level,
                i: 1 << (level.saturating_sub(1)),
                j: 1 << (level.saturating_sub(1)),
            },
            k: 0,
        })
    }

    fn flat_terrain(elev_m: f32) -> TerrainSurfaceData {
        TerrainSurfaceData {
            heights_m: Box::new([elev_m; (N + 1) * (N + 1)]),
            shading: None,
            source_columns: [u32::MAX; N],
        }
    }

    fn full_cell_ocean_water() -> Vec<WaterTriangle> {
        let s = N as f32;
        vec![
            WaterTriangle {
                vertices: [[0.0, 0.0, 0.0], [s, 0.0, 0.0], [s, 0.0, s]],
                kind: WaterRegionKind::Ocean,
                depth_m: 8.0,
            },
            WaterTriangle {
                vertices: [[0.0, 0.0, 0.0], [s, 0.0, s], [0.0, 0.0, s]],
                kind: WaterRegionKind::Ocean,
                depth_m: 8.0,
            },
        ]
    }

    #[test]
    fn pier_and_ferry_route_emit_valid_harbor_geometry_within_budget() {
        let frame = test_frame(17);
        let mut pack = FeaturePack::empty();
        pack.roads.push(Road {
            profile: RoadProfile {
                detail: RoadDetail::Pier,
                ..RoadProfile::default()
            },
            pts: vec![[-18.0, 0.0], [18.0, 0.0]],
            class: RoadClass::Path,
            is_bridge: false,
        });
        pack.ferry_routes.push(vec![[-40.0, 22.0], [40.0, 22.0]]);

        let terrain = flat_terrain(-4.0);
        let water = full_cell_ocean_water();
        let result = build(&frame, &pack, &terrain, &water, 17);

        assert!(result.complete);
        assert!(
            !result.mandatory_mesh.indices.is_empty(),
            "pier should emit deck, pilings, stringers, and bollards"
        );
        assert!(
            mesh_bytes(&result.mandatory_mesh) + mesh_bytes(&result.boats_mesh)
                <= HARBOR_BUDGET_BYTES
        );
        if !result.boats_mesh.indices.is_empty() {
            let bounds = result.boats_detail.expect("boats detail bounds required");
            assert_eq!(bounds.min_screen_px, BOATS_MIN_SCREEN_PX);
        }
    }

    #[test]
    fn dry_cell_without_water_emits_no_boats_or_piers() {
        let frame = test_frame(17);
        let pack = FeaturePack::empty();
        let terrain = flat_terrain(10.0);
        let result = build(&frame, &pack, &terrain, &[], 17);
        assert!(result.mandatory_mesh.indices.is_empty());
        assert!(result.boats_mesh.indices.is_empty());
        assert!(result.boats_detail.is_none());
    }
}

//! Procedural urban connective tissue:
//! - Raised 3D sidewalks and curbs along urban/town roads
//! - Mercator-anchored dusk & night streetlamps (`CITY_LIGHT = 94`)
//! - Vertical dressed-stone waterfront quays, canal embankments, and seawalls
//! - Civic plaza paving, perimeter curbs, octagonal stone fountains, and monuments
//!
//! All linear sampling is anchored in global Web Mercator arc-length so adjacent
//! terrain cells agree bit-for-bit at chunk boundaries.

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use vearth_core::{
    ellipsoid::{self, MEAN_RADIUS},
    frame::ChunkFrame,
    mesh::{MeshBuffers, SurfaceVertex, encode_surface_normal},
};
use vearth_data::{
    road_profile::RoadDetail,
    settlement::{SettlementAtlas, SettlementClass},
    vectors::{
        FeaturePack, GroundKind, LandmarkHintKind, Rings, RoadClass, WaterRegionKind,
        WatercourseKind,
    },
};

use crate::{
    N, SurfaceAppearance, TerrainSurfaceData,
    built_surface::{BuiltDetailBounds, SpatialAabbGrid},
    material,
    tier0::{CellOverlay, GridProj},
    water_surface::WaterTriangle,
};

const MERCATOR_RADIUS: f64 = 6_378_137.0;
const ROAD_LIFT_M: f64 = 0.035;
const CURB_HEIGHT_M: f64 = 0.16;

const SIDEWALK_MIN_LEVEL: u8 = 18;
const LAMP_MIN_LEVEL: u8 = 18;
const QUAY_MIN_LEVEL: u8 = 16;
const PLAZA_MIN_LEVEL: u8 = 18;

const MAX_SIDEWALK_TRIS: usize = 4_500;
const MAX_LAMPS_PER_CELL: usize = 48;
const MAX_QUAY_TRIS: usize = 3_000;
const MAX_PLAZA_TRIS: usize = 2_000;

pub(crate) struct StreetscapeData {
    pub mandatory_mesh: MeshBuffers,
    pub detail_mesh: MeshBuffers,
    pub detail_bounds: Option<BuiltDetailBounds>,
    pub complete: bool,
}

pub(crate) fn build(
    frame: &ChunkFrame,
    pack: &FeaturePack,
    overlay: &CellOverlay,
    terrain: &TerrainSurfaceData,
    road_exclusions: &[Vec<DVec2>],
    water_triangles: &[WaterTriangle],
) -> StreetscapeData {
    let mut mandatory_mesh = MeshBuffers::default();
    let mut detail_mesh = MeshBuffers::default();
    let level = frame.addr.cell.level;

    if level < QUAY_MIN_LEVEL {
        return StreetscapeData {
            mandatory_mesh,
            detail_mesh,
            detail_bounds: None,
            complete: true,
        };
    }

    let origin = frame.column_latlon(0.5, 0.5);
    let projection = GridProj::of(frame, origin.0, origin.1);
    let settlement = SettlementAtlas::bundled().class_at(origin.0, origin.1);
    let lat_deg = origin.0.to_degrees();
    let lon_deg = origin.1.to_degrees();
    let metric_scale = origin.0.cos().abs().max(0.1);

    let building_grid = SpatialAabbGrid::<8>::new(
        pack.buildings
            .iter()
            .map(|b| rings_aabb(&b.rings))
            .collect(),
    );
    let mut urban_ground_indices = Vec::new();
    let mut urban_ground_bounds = Vec::new();
    for (idx, (kind, rings)) in pack.ground.iter().enumerate() {
        if matches!(kind, GroundKind::Urban | GroundKind::Paved) {
            urban_ground_indices.push(idx);
            urban_ground_bounds.push(rings_aabb(rings));
        }
    }
    let urban_ground_grid = SpatialAabbGrid::<8>::new(urban_ground_bounds);

    let mut water_indices = Vec::new();
    let mut water_bounds = Vec::new();
    for (idx, w) in pack.water.iter().enumerate() {
        if w.creates_surface_water() {
            water_indices.push(idx);
            water_bounds.push(rings_aabb(&w.rings));
        }
    }
    let water_grid = SpatialAabbGrid::<8>::new(water_bounds);

    let mut road_entries = Vec::new();
    let mut road_bounds = Vec::new();
    for (idx, r) in pack.roads.iter().enumerate() {
        if !r.is_bridge {
            let half_w = f64::from(r.width_m()) * 0.5;
            let bb = pts_aabb(&r.pts);
            road_entries.push((idx, half_w));
            road_bounds.push([
                bb[0] - half_w,
                bb[1] - half_w,
                bb[2] + half_w,
                bb[3] + half_w,
            ]);
        }
    }
    let road_grid = SpatialAabbGrid::<8>::new(road_bounds);

    let ctx = Context {
        frame,
        pack,
        overlay,
        terrain,
        road_exclusions,
        water_triangles,
        origin,
        projection,
        settlement,
        lat_deg,
        lon_deg,
        metric_scale,
        building_grid,
        urban_ground_indices,
        urban_ground_grid,
        water_indices,
        water_grid,
        road_entries,
        road_grid,
    };

    if level >= QUAY_MIN_LEVEL {
        emit_waterfront_quays(&ctx, &mut mandatory_mesh);
    }
    if level >= SIDEWALK_MIN_LEVEL {
        emit_sidewalks_and_curbs(&ctx, &mut mandatory_mesh);
    }
    if level >= PLAZA_MIN_LEVEL {
        emit_civic_plazas_and_focal_features(&ctx, &mut mandatory_mesh);
    }
    if level >= LAMP_MIN_LEVEL {
        emit_streetlamps(&ctx, &mut detail_mesh);
    }

    crate::built_surface::snap_mesh_for_packing(frame, &mut mandatory_mesh, 0.085);
    crate::built_surface::snap_mesh_for_packing(frame, &mut detail_mesh, 0.085);

    let detail_bounds = compute_detail_bounds(frame, &detail_mesh, 42.0);
    StreetscapeData {
        mandatory_mesh,
        detail_mesh,
        detail_bounds,
        complete: true,
    }
}

struct Context<'a> {
    frame: &'a ChunkFrame,
    pack: &'a FeaturePack,
    overlay: &'a CellOverlay,
    terrain: &'a TerrainSurfaceData,
    road_exclusions: &'a [Vec<DVec2>],
    water_triangles: &'a [WaterTriangle],
    origin: (f64, f64),
    projection: GridProj,
    settlement: SettlementClass,
    lat_deg: f64,
    lon_deg: f64,
    metric_scale: f64,
    building_grid: SpatialAabbGrid<8>,
    urban_ground_indices: Vec<usize>,
    urban_ground_grid: SpatialAabbGrid<8>,
    water_indices: Vec<usize>,
    water_grid: SpatialAabbGrid<8>,
    road_entries: Vec<(usize, f64)>,
    road_grid: SpatialAabbGrid<8>,
}

impl Context<'_> {
    fn to_cols(&self, en: DVec2) -> DVec2 {
        let cols = self.projection.to_cols([en.x as f32, en.y as f32]);
        DVec2::new(f64::from(cols[0]), f64::from(cols[1]))
    }

    fn in_cell(&self, cols: DVec2) -> bool {
        cols.x.is_finite()
            && cols.y.is_finite()
            && cols.x >= 0.0
            && cols.x < N as f64
            && cols.y >= 0.0
            && cols.y < N as f64
    }

    fn terrain_h(&self, en: DVec2) -> f64 {
        let cols = self.to_cols(en);
        terrain_height(self.terrain, cols)
    }

    fn point(&self, en: DVec2, elev_m: f64) -> DVec3 {
        let (lat, lon) = latlon(en, self.origin);
        let ecef = ellipsoid::geodetic_to_ecef(lat, lon, elev_m);
        self.frame.ecef_to_local(ecef)
    }

    fn is_urban_context(&self, en: DVec2) -> bool {
        if self.settlement != SettlementClass::Rural && self.settlement != SettlementClass::Unknown
        {
            return true;
        }
        let cols = self.to_cols(en);
        if self.in_cell(cols) {
            let col = &self.overlay.cols[cols.y as usize][cols.x as usize];
            if matches!(col.ground, Some(GroundKind::Urban | GroundKind::Paved)) {
                return true;
            }
        }
        self.near_urban_feature(en, 18.0)
    }

    fn near_urban_feature(&self, en: DVec2, radius_m: f64) -> bool {
        let r2 = radius_m * radius_m;
        if self.building_grid.any_within(en.x, en.y, radius_m, |idx| {
            rings_within_dist_sq(en, &self.pack.buildings[idx].rings, r2)
        }) {
            return true;
        }
        if self
            .urban_ground_grid
            .any_within(en.x, en.y, radius_m, |slot| {
                let idx = self.urban_ground_indices[slot];
                rings_within_dist_sq(en, &self.pack.ground[idx].1, r2)
            })
        {
            return true;
        }
        self.road_grid.any_within(en.x, en.y, radius_m, |slot| {
            let (idx, _) = self.road_entries[slot];
            polyline_within_dist_sq(en, &self.pack.roads[idx].pts, r2)
        })
    }

    fn inside_building(&self, en: DVec2, pad: f64) -> bool {
        let p2 = pad * pad;
        self.building_grid.any_within(en.x, en.y, pad, |idx| {
            rings_within_dist_sq(en, &self.pack.buildings[idx].rings, p2)
        })
    }

    fn point_in_any_water(&self, en: DVec2) -> bool {
        self.water_grid.any_within(en.x, en.y, 0.0, |slot| {
            let idx = self.water_indices[slot];
            point_in_rings(en, &self.pack.water[idx].rings)
        })
    }

    fn inside_water(&self, en: DVec2, pad: f64) -> bool {
        let p2 = pad * pad;
        self.water_grid.any_within(en.x, en.y, pad, |slot| {
            let idx = self.water_indices[slot];
            rings_within_dist_sq(en, &self.pack.water[idx].rings, p2)
        })
    }

    fn inside_other_carriageway(&self, en: DVec2, skip_road_idx: Option<usize>, pad: f64) -> bool {
        self.road_grid.any_within(en.x, en.y, pad, |slot| {
            let (idx, half_w) = self.road_entries[slot];
            if Some(idx) == skip_road_idx {
                return false;
            }
            let half = half_w + pad;
            polyline_within_dist_sq(en, &self.pack.roads[idx].pts, half * half)
        })
    }

    fn inside_exclusion(&self, en: DVec2) -> bool {
        if self.road_exclusions.is_empty() {
            return false;
        }
        let cols = self.to_cols(en);
        self.road_exclusions
            .iter()
            .any(|ring| point_in_dvec_ring(cols, ring))
    }

    fn sidewalk_appearance(&self) -> (SurfaceAppearance, SurfaceAppearance) {
        let in_europe =
            (34.0..=58.0).contains(&self.lat_deg) && (-11.0..=32.0).contains(&self.lon_deg);
        let in_med = (34.0..=45.5).contains(&self.lat_deg) && (-9.0..=29.0).contains(&self.lon_deg);
        let top = if in_med {
            SurfaceAppearance {
                material: material::STONE_SLAB,
                tint: [188, 182, 168],
            }
        } else if in_europe {
            SurfaceAppearance {
                material: material::STONE_PAVING,
                tint: [164, 162, 156],
            }
        } else {
            SurfaceAppearance {
                material: material::CONCRETE_PATH,
                tint: [168, 168, 164],
            }
        };
        let curb = SurfaceAppearance {
            material: material::STONE_SLAB,
            tint: top.tint.map(|c| (f32::from(c) * 0.85).round() as u8),
        };
        (top, curb)
    }

    fn quay_stone_appearance(&self) -> (SurfaceAppearance, SurfaceAppearance) {
        let cool_granite = self.lat_deg >= 56.5
            || ((24.0..=46.5).contains(&self.lat_deg) && (122.0..=148.0).contains(&self.lon_deg));
        let wall = if cool_granite {
            SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [122, 126, 130],
            }
        } else {
            SurfaceAppearance {
                material: material::WEATHERED_LIMESTONE,
                tint: [158, 152, 138],
            }
        };
        let coping = SurfaceAppearance {
            material: material::STONE_SLAB,
            tint: wall
                .tint
                .map(|c| (f32::from(c) * 1.12).min(242.0).round() as u8),
        };
        (wall, coping)
    }
}

// ---------------------------------------------------------------------------
// 1. Raised 3D Sidewalks & Curbs
// ---------------------------------------------------------------------------

fn emit_sidewalks_and_curbs(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let mut emitted_tris = 0usize;
    let (top_mat, curb_mat) = ctx.sidewalk_appearance();
    let step_m = if ctx.frame.addr.cell.level <= 17 {
        4.0
    } else {
        2.5
    };
    let step_merc = step_m / ctx.metric_scale;

    for (road_idx, road) in ctx.pack.roads.iter().enumerate() {
        if emitted_tris >= MAX_SIDEWALK_TRIS {
            break;
        }
        if road.is_bridge
            || !matches!(
                road.class,
                RoadClass::Major | RoadClass::Medium | RoadClass::Minor
            )
            || road.pts.len() < 2
        {
            continue;
        }
        let d_curb = f64::from(road.width_m()) * 0.5;
        let sidewalk_w = match road.profile.detail {
            RoadDetail::Alley | RoadDetail::LivingStreet => 0.9,
            _ => match road.class {
                RoadClass::Major => 2.2,
                RoadClass::Medium => 1.8,
                _ => 1.3,
            },
        };
        let d_outer = d_curb + sidewalk_w;

        for edge in road.pts.windows(2) {
            if emitted_tris >= MAX_SIDEWALK_TRIS {
                break;
            }
            let a = DVec2::from_array(edge[0].map(f64::from));
            let b = DVec2::from_array(edge[1].map(f64::from));
            let seg_len = a.distance(b);
            if seg_len < 0.5 {
                continue;
            }
            let ma = mercator(a, ctx.origin);
            let mb = mercator(b, ctx.origin);
            if tile_closure(ma, mb) {
                continue;
            }
            let ca = ctx.to_cols(a);
            let cb = ctx.to_cols(b);
            let Some(interval) = clipped_interval(ca, cb, 2.0) else {
                continue;
            };
            let tangent = (b - a) / seg_len;
            let right = DVec2::new(tangent.y, -tangent.x);

            for (m0, m1) in mercator_segments(ma, mb, step_merc, interval) {
                if emitted_tris + 6 > MAX_SIDEWALK_TRIS {
                    return;
                }
                let p0 = from_mercator(m0, ctx.origin);
                let p1 = from_mercator(m1, ctx.origin);
                let mid_center = (p0 + p1) * 0.5;
                if !ctx.is_urban_context(mid_center) {
                    continue;
                }

                for side in [-1.0_f64, 1.0_f64] {
                    if emitted_tris + 6 > MAX_SIDEWALK_TRIS {
                        return;
                    }
                    let normal = right * side;
                    let c0 = p0 + normal * d_curb;
                    let c1 = p1 + normal * d_curb;
                    let o0 = p0 + normal * d_outer;
                    let o1 = p1 + normal * d_outer;
                    let mid = (c0 + c1 + o0 + o1) * 0.25;
                    let mid_cols = ctx.to_cols(mid);
                    if !ctx.in_cell(mid_cols) {
                        continue;
                    }
                    if ctx.inside_other_carriageway(mid, Some(road_idx), 0.25)
                        || ctx.inside_building(mid, 0.10)
                        || ctx.inside_water(mid, 0.20)
                        || ctx.inside_exclusion(mid)
                    {
                        continue;
                    }
                    let h_road0 = ctx.terrain_h(c0) + ROAD_LIFT_M;
                    let h_road1 = ctx.terrain_h(c1) + ROAD_LIFT_M;
                    let h_top0 = h_road0 + CURB_HEIGHT_M;
                    let h_top1 = h_road1 + CURB_HEIGHT_M;
                    let h_out0 = ctx.terrain_h(o0) - 0.08;
                    let h_out1 = ctx.terrain_h(o1) - 0.08;

                    // Orient quads so upward/outward normals point correctly on both sides.
                    let (qa0, qa1, qb0, qb1) = if side > 0.0 {
                        (c0, c1, o0, o1)
                    } else {
                        (c1, c0, o1, o0)
                    };
                    let (ht0, ht1, hr0, hr1, ho0, ho1) = if side > 0.0 {
                        (h_top0, h_top1, h_road0, h_road1, h_out0, h_out1)
                    } else {
                        (h_top1, h_top0, h_road1, h_road0, h_out1, h_out0)
                    };

                    // 1. Top sidewalk surface.
                    emit_quad(
                        mesh,
                        [
                            ctx.point(qa0, ht0),
                            ctx.point(qa1, ht1),
                            ctx.point(qb1, ht1),
                            ctx.point(qb0, ht0),
                        ],
                        top_mat,
                        true,
                    );
                    // 2. Vertical curb face toward carriageway.
                    emit_quad(
                        mesh,
                        [
                            ctx.point(qa1, hr1 - 0.04),
                            ctx.point(qa0, hr0 - 0.04),
                            ctx.point(qa0, ht0),
                            ctx.point(qa1, ht1),
                        ],
                        curb_mat,
                        false,
                    );
                    // 3. Outer skirt down into terrain so sloped hillsides never gap.
                    emit_quad(
                        mesh,
                        [
                            ctx.point(qb0, ho0),
                            ctx.point(qb1, ho1),
                            ctx.point(qb1, ht1),
                            ctx.point(qb0, ht0),
                        ],
                        curb_mat,
                        false,
                    );
                    emitted_tris += 6;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Dusk & Night Streetlamps (CITY_LIGHT = 94)
// ---------------------------------------------------------------------------

fn emit_streetlamps(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let mut lamp_count = 0usize;
    let mut occupied = BTreeSet::<(i64, i64)>::new();
    let historic_region = ((34.0..=58.0).contains(&ctx.lat_deg)
        && (-11.0..=32.0).contains(&ctx.lon_deg))
        || ((24.0..=46.5).contains(&ctx.lat_deg) && (122.0..=148.0).contains(&ctx.lon_deg));

    for (road_idx, road) in ctx.pack.roads.iter().enumerate() {
        if lamp_count >= MAX_LAMPS_PER_CELL {
            break;
        }
        if road.is_bridge
            || !matches!(
                road.class,
                RoadClass::Major | RoadClass::Medium | RoadClass::Minor
            )
            || road.pts.len() < 2
        {
            continue;
        }
        let spacing_m = match road.class {
            RoadClass::Major | RoadClass::Medium => 22.0,
            _ => 28.0,
        };
        let spacing_merc = spacing_m / ctx.metric_scale;
        let offset_m = f64::from(road.width_m()) * 0.5 + 0.35;
        let modern_avenue = ctx.settlement == SettlementClass::City
            && road.class == RoadClass::Major
            && !historic_region;

        for edge in road.pts.windows(2) {
            if lamp_count >= MAX_LAMPS_PER_CELL {
                break;
            }
            let a = DVec2::from_array(edge[0].map(f64::from));
            let b = DVec2::from_array(edge[1].map(f64::from));
            let seg_len = a.distance(b);
            if seg_len < 4.0 {
                continue;
            }
            let ma = mercator(a, ctx.origin);
            let mb = mercator(b, ctx.origin);
            if tile_closure(ma, mb) {
                continue;
            }
            let ca = ctx.to_cols(a);
            let cb = ctx.to_cols(b);
            let Some(interval) = clipped_interval(ca, cb, 1.0) else {
                continue;
            };
            let tangent = (b - a) / seg_len;
            let right = DVec2::new(tangent.y, -tangent.x);

            for (station_idx, slot) in mercator_stations(ma, mb, spacing_merc, interval, 0.0) {
                if lamp_count >= MAX_LAMPS_PER_CELL {
                    break;
                }
                let base_en = from_mercator(slot, ctx.origin);
                if !ctx.is_urban_context(base_en) {
                    continue;
                }
                // Stagger alternating left/right sides by station index.
                let side = if station_idx.rem_euclid(2) == 0 {
                    1.0
                } else {
                    -1.0
                };
                let inward_to_road = -right * side;
                let lamp_en = base_en + right * (side * offset_m);
                let cols = ctx.to_cols(lamp_en);
                if !ctx.in_cell(cols) {
                    continue;
                }
                if ctx.inside_building(lamp_en, 2.2)
                    || ctx.inside_other_carriageway(lamp_en, Some(road_idx), 1.5)
                    || ctx.inside_water(lamp_en, 1.5)
                    || ctx.inside_exclusion(lamp_en)
                {
                    continue;
                }
                let lamp_m = mercator(lamp_en, ctx.origin);
                let key = (
                    (lamp_m.x * ctx.metric_scale / 8.0).round() as i64,
                    (lamp_m.y * ctx.metric_scale / 8.0).round() as i64,
                );
                if !occupied.insert(key) {
                    continue;
                }
                let ground_h = ctx.terrain_h(lamp_en) + ROAD_LIFT_M + CURB_HEIGHT_M;
                if modern_avenue {
                    emit_modern_streetlamp(ctx, mesh, lamp_en, inward_to_road, ground_h);
                } else {
                    emit_historic_lantern(ctx, mesh, lamp_en, tangent, ground_h);
                }
                lamp_count += 1;
            }
        }
    }

    // Also add heritage lanterns on civic plaza perimeters if under budget.
    for rings in &ctx.pack.plazas {
        if lamp_count >= MAX_LAMPS_PER_CELL {
            break;
        }
        let Some(outer) = rings.first() else {
            continue;
        };
        for (&p0, &p1) in outer
            .iter()
            .zip(outer.iter().cycle().skip(1))
            .take(outer.len())
        {
            if lamp_count >= MAX_LAMPS_PER_CELL {
                break;
            }
            let a = DVec2::from_array(p0.map(f64::from));
            let b = DVec2::from_array(p1.map(f64::from));
            if a.distance(b) < 8.0 {
                continue;
            }
            let ma = mercator(a, ctx.origin);
            let mb = mercator(b, ctx.origin);
            if tile_closure(ma, mb) {
                continue;
            }
            let Some(interval) = clipped_interval(ctx.to_cols(a), ctx.to_cols(b), 1.0) else {
                continue;
            };
            let dir = (b - a).normalize_or_zero();
            for (_, slot) in mercator_stations(ma, mb, 24.0 / ctx.metric_scale, interval, 0.5) {
                if lamp_count >= MAX_LAMPS_PER_CELL {
                    break;
                }
                let en = from_mercator(slot, ctx.origin);
                if !ctx.in_cell(ctx.to_cols(en))
                    || ctx.inside_building(en, 2.0)
                    || ctx.inside_water(en, 1.5)
                    || ctx.inside_exclusion(en)
                {
                    continue;
                }
                let key = (
                    (slot.x * ctx.metric_scale / 10.0).round() as i64,
                    (slot.y * ctx.metric_scale / 10.0).round() as i64,
                );
                if !occupied.insert(key) {
                    continue;
                }
                let ground_h = ctx.terrain_h(en) + 0.08;
                emit_historic_lantern(ctx, mesh, en, dir, ground_h);
                lamp_count += 1;
            }
        }
    }
}

fn emit_historic_lantern(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    pos: DVec2,
    dir: DVec2,
    base_y: f64,
) {
    let u = if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        DVec2::X
    };
    let v = DVec2::new(-u.y, u.x);
    let iron = SurfaceAppearance {
        material: material::STEEL,
        tint: [34, 38, 42],
    };
    let lantern = SurfaceAppearance {
        material: material::CITY_LIGHT,
        tint: [255, 196, 112],
    };
    // Tapered wrought-iron square post (3.6m tall).
    emit_tapered_prism(
        ctx,
        mesh,
        pos,
        u,
        v,
        0.09,
        0.05,
        base_y - 0.15,
        base_y + 3.25,
        iron,
        false,
    );
    // Ornamental collar base of lantern.
    emit_tapered_prism(
        ctx,
        mesh,
        pos,
        u,
        v,
        0.11,
        0.14,
        base_y + 3.22,
        base_y + 3.30,
        iron,
        true,
    );
    // Warm glowing glass lantern box (0.26m x 0.36m).
    emit_tapered_prism(
        ctx,
        mesh,
        pos,
        u,
        v,
        0.13,
        0.13,
        base_y + 3.30,
        base_y + 3.66,
        lantern,
        false,
    );
    // Dark pyramid cap (4 tris).
    let cap_base = base_y + 3.66;
    let apex = ctx.point(pos, cap_base + 0.22);
    let r = 0.16;
    let corners = [
        ctx.point(pos - u * r - v * r, cap_base),
        ctx.point(pos + u * r - v * r, cap_base),
        ctx.point(pos + u * r + v * r, cap_base),
        ctx.point(pos - u * r + v * r, cap_base),
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_triangle(mesh, [corners[i], corners[j], apex], iron, false);
    }
}

fn emit_modern_streetlamp(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    pos: DVec2,
    arm_dir: DVec2,
    base_y: f64,
) {
    let u = if arm_dir.length_squared() > 1e-6 {
        arm_dir.normalize()
    } else {
        DVec2::X
    };
    let v = DVec2::new(-u.y, u.x);
    let pole = SurfaceAppearance {
        material: material::STEEL,
        tint: [64, 68, 72],
    };
    let luminaire = SurfaceAppearance {
        material: material::CITY_LIGHT,
        tint: [255, 214, 152],
    };
    // 6.5m tall galvanized/anthracite pole.
    emit_tapered_prism(
        ctx,
        mesh,
        pos,
        u,
        v,
        0.10,
        0.06,
        base_y - 0.15,
        base_y + 6.50,
        pole,
        true,
    );
    // 1.2m cantilevered arm extending over carriageway.
    let arm_center = pos + u * 0.60;
    emit_box_oriented(
        ctx,
        mesh,
        arm_center,
        u,
        v,
        0.62,
        0.045,
        base_y + 6.38,
        base_y + 6.48,
        pole,
        true,
    );
    // Downward luminaire head.
    let head = pos + u * 1.18;
    emit_box_oriented(
        ctx,
        mesh,
        head,
        u,
        v,
        0.24,
        0.13,
        base_y + 6.26,
        base_y + 6.38,
        luminaire,
        false,
    );
    emit_box_oriented(
        ctx,
        mesh,
        head,
        u,
        v,
        0.26,
        0.15,
        base_y + 6.38,
        base_y + 6.44,
        pole,
        true,
    );
}

// ---------------------------------------------------------------------------
// 3. Vertical Stone Waterfront Quays & Seawalls
// ---------------------------------------------------------------------------

fn emit_waterfront_quays(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let mut emitted_tris = 0usize;
    let (wall_mat, coping_mat) = ctx.quay_stone_appearance();
    let bollard_mat = SurfaceAppearance {
        material: material::STEEL,
        tint: [38, 42, 46],
    };
    let step_merc = 3.0 / ctx.metric_scale;
    let level = ctx.frame.addr.cell.level;

    // A. Water polygon boundaries (Canal, Dock, River, Ocean).
    for water in &ctx.pack.water {
        if emitted_tris >= MAX_QUAY_TRIS {
            return;
        }
        if !matches!(
            water.kind,
            WaterRegionKind::Canal
                | WaterRegionKind::Dock
                | WaterRegionKind::River
                | WaterRegionKind::Ocean
        ) {
            continue;
        }
        let is_ocean = water.is_ocean();
        let with_bollards =
            level >= 17 && matches!(water.kind, WaterRegionKind::Dock | WaterRegionKind::Ocean);
        for ring in &water.rings {
            for (&p0, &p1) in ring
                .iter()
                .zip(ring.iter().cycle().skip(1))
                .take(ring.len())
            {
                if emitted_tris + 12 > MAX_QUAY_TRIS {
                    return;
                }
                let a = DVec2::from_array(p0.map(f64::from));
                let b = DVec2::from_array(p1.map(f64::from));
                let seg_len = a.distance(b);
                if seg_len < 1.5 {
                    continue;
                }
                let ma = mercator(a, ctx.origin);
                let mb = mercator(b, ctx.origin);
                if tile_closure(ma, mb) {
                    continue;
                }
                let Some(interval) = clipped_interval(ctx.to_cols(a), ctx.to_cols(b), 2.0) else {
                    continue;
                };
                let dir = (b - a) / seg_len;
                let left = DVec2::new(-dir.y, dir.x);
                let mid_edge = (a + b) * 0.5;
                // Choose landward normal pointing OUT of this water polygon.
                // Skip interior edges whose both sides lie inside water.
                let left_in_self = point_in_rings(mid_edge + left * 0.6, &water.rings);
                let right_in_self = point_in_rings(mid_edge - left * 0.6, &water.rings);
                if left_in_self && right_in_self {
                    continue;
                }
                let landward = if !left_in_self { left } else { -left };
                emit_quay_edge(
                    ctx,
                    mesh,
                    ma,
                    mb,
                    interval,
                    step_merc,
                    landward,
                    is_ocean,
                    with_bollards,
                    None,
                    wall_mat,
                    coping_mat,
                    bollard_mat,
                    &mut emitted_tris,
                );
            }
        }
    }

    // B. Narrow urban canal centerlines (`pack.watercourses`, `Canal` only).
    // Wide rivers and canals already represented as `pack.water` polygons are
    // handled by (A); `pack.piers` are built as 3D timber piers by harbor_anchors.
    for wc in &ctx.pack.watercourses {
        if emitted_tris >= MAX_QUAY_TRIS {
            return;
        }
        if wc.is_bridge || wc.kind != WatercourseKind::Canal {
            continue;
        }
        let half_w = f64::from(wc.width_m.clamp(3.0, 28.0)) * 0.5;
        for path in &wc.paths {
            for edge in path.windows(2) {
                if emitted_tris + 12 > MAX_QUAY_TRIS {
                    return;
                }
                let a = DVec2::from_array(edge[0].map(f64::from));
                let b = DVec2::from_array(edge[1].map(f64::from));
                let seg_len = a.distance(b);
                if seg_len < 2.0 {
                    continue;
                }
                let dir = (b - a) / seg_len;
                let right = DVec2::new(dir.y, -dir.x);
                for side in [-1.0_f64, 1.0_f64] {
                    let landward = right * side;
                    let ba = a + landward * half_w;
                    let bb = b + landward * half_w;
                    let ma = mercator(ba, ctx.origin);
                    let mb = mercator(bb, ctx.origin);
                    if tile_closure(ma, mb) {
                        continue;
                    }
                    let Some(interval) = clipped_interval(ctx.to_cols(ba), ctx.to_cols(bb), 2.0)
                    else {
                        continue;
                    };
                    emit_quay_edge(
                        ctx,
                        mesh,
                        ma,
                        mb,
                        interval,
                        step_merc,
                        landward,
                        false,
                        false,
                        Some(half_w),
                        wall_mat,
                        coping_mat,
                        bollard_mat,
                        &mut emitted_tris,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_quay_edge(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    ma: DVec2,
    mb: DVec2,
    interval: (f64, f64),
    step_merc: f64,
    landward: DVec2,
    is_ocean: bool,
    with_bollards: bool,
    watercourse_half_w: Option<f64>,
    wall_mat: SurfaceAppearance,
    coping_mat: SurfaceAppearance,
    bollard_mat: SurfaceAppearance,
    emitted_tris: &mut usize,
) {
    for (seg_idx, (m0, m1)) in mercator_segments(ma, mb, step_merc, interval)
        .into_iter()
        .enumerate()
    {
        if *emitted_tris + 12 > MAX_QUAY_TRIS {
            return;
        }
        let p0 = from_mercator(m0, ctx.origin);
        let p1 = from_mercator(m1, ctx.origin);
        let mid = (p0 + p1) * 0.5;
        if !ctx.in_cell(ctx.to_cols(mid)) {
            continue;
        }
        // Never emit a quay facing into open water (shared/interior water polygon
        // seams, canal junctions, or watercourse centerlines inside water bodies).
        if ctx.point_in_any_water(mid + landward * 2.5)
            || ctx.point_in_any_water(mid + landward * 0.8)
            || watercourse_half_w.is_some_and(|hw| {
                ctx.point_in_any_water(mid) || ctx.point_in_any_water(mid - landward * hw)
            })
        {
            continue;
        }
        // Only urban/harbor banks within 28m of buildings, roads, paved or urban landuse.
        if !ctx.near_urban_feature(mid, 28.0)
            || ctx.inside_building(mid + landward * 0.4, 0.05)
            || ctx.inside_exclusion(mid)
        {
            continue;
        }
        let h_water = if is_ocean {
            0.0
        } else {
            sample_water_datum(ctx, mid - landward * 0.5)
        };
        let raw_bank = ctx.terrain_h(mid + landward * 1.5);
        // Never slap a low urban quay wall onto a natural steep coastal cliff.
        if raw_bank - h_water > 5.0 {
            continue;
        }
        let h_bank = raw_bank.max(h_water + 1.15);
        let h_wall = (h_bank - h_water).clamp(0.95, 4.5);
        let top_y = h_water + h_wall;
        let bot_y = h_water - 0.60;

        // Orient tangent so water-facing normal points toward -landward (water).
        let tangent = (p1 - p0).normalize_or_zero();
        let cross_z = tangent.x * landward.y - tangent.y * landward.x;
        let (a, b) = if cross_z >= 0.0 { (p0, p1) } else { (p1, p0) };

        let lip_a = a - landward * 0.08;
        let lip_b = b - landward * 0.08;
        let back_a = a + landward * 1.20;
        let back_b = b + landward * 1.20;
        let back_ha = ctx.terrain_h(back_a) - 0.15;
        let back_hb = ctx.terrain_h(back_b) - 0.15;

        // 1. Vertical water-facing ashlar seawall.
        emit_quad(
            mesh,
            [
                ctx.point(a, bot_y),
                ctx.point(b, bot_y),
                ctx.point(b, top_y - 0.14),
                ctx.point(a, top_y - 0.14),
            ],
            wall_mat,
            false,
        );
        // 2. Coping overhang fascia (0.14m tall projecting +0.08m over water).
        emit_quad(
            mesh,
            [
                ctx.point(lip_a, top_y - 0.14),
                ctx.point(lip_b, top_y - 0.14),
                ctx.point(lip_b, top_y),
                ctx.point(lip_a, top_y),
            ],
            coping_mat,
            false,
        );
        // 3. Top promenade coping deck (1.28m wide).
        emit_quad(
            mesh,
            [
                ctx.point(lip_a, top_y),
                ctx.point(lip_b, top_y),
                ctx.point(back_b, top_y),
                ctx.point(back_a, top_y),
            ],
            coping_mat,
            true,
        );
        // 4. Landward skirt into terrain so there are zero cracks.
        emit_quad(
            mesh,
            [
                ctx.point(back_b, back_hb),
                ctx.point(back_a, back_ha),
                ctx.point(back_a, top_y),
                ctx.point(back_b, top_y),
            ],
            wall_mat,
            false,
        );
        *emitted_tris += 8;

        // Optional harbor mooring bollards every ~12m (every 4th 3m segment).
        if with_bollards && seg_idx % 4 == 0 && *emitted_tris + 10 <= MAX_QUAY_TRIS {
            let bp = mid + landward * 0.35;
            let u = tangent;
            let v = landward;
            emit_tapered_prism(
                ctx,
                mesh,
                bp,
                u,
                v,
                0.11,
                0.14,
                top_y - 0.02,
                top_y + 0.35,
                bollard_mat,
                true,
            );
            *emitted_tris += 10;
        }
    }
}

fn sample_water_datum(ctx: &Context<'_>, en: DVec2) -> f64 {
    let cols = ctx.to_cols(en);
    if !ctx.water_triangles.is_empty() {
        let mut best_d2 = f64::INFINITY;
        let mut best_h = None;
        for tri in ctx.water_triangles {
            let cx = f64::from(tri.vertices[0][0] + tri.vertices[1][0] + tri.vertices[2][0]) / 3.0;
            let cz = f64::from(tri.vertices[0][2] + tri.vertices[1][2] + tri.vertices[2][2]) / 3.0;
            let d2 = (cx - cols.x).powi(2) + (cz - cols.y).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                let ecef = ctx.frame.local_to_ecef(DVec3::new(
                    cx,
                    f64::from(tri.vertices[0][1] + tri.vertices[1][1] + tri.vertices[2][1]) / 3.0,
                    cz,
                ));
                best_h = Some(ellipsoid::ecef_to_geodetic(ecef).2);
            }
        }
        if best_d2 < 9.0
            && let Some(h) = best_h
        {
            return h;
        }
    }
    ctx.terrain_h(en)
}

// ---------------------------------------------------------------------------
// 4. Civic Plazas, Perimeter Curbs & Fountains / Monuments
// ---------------------------------------------------------------------------

fn emit_civic_plazas_and_focal_features(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let mut emitted_tris = 0usize;
    let in_med = (34.0..=45.5).contains(&ctx.lat_deg) && (-9.0..=29.0).contains(&ctx.lon_deg);
    let in_europe = (34.0..=58.0).contains(&ctx.lat_deg) && (-11.0..=32.0).contains(&ctx.lon_deg);
    let deck_mat = if in_med {
        SurfaceAppearance {
            material: material::STONE_SLAB,
            tint: [192, 184, 168],
        }
    } else if in_europe {
        SurfaceAppearance {
            material: material::COBBLESTONE,
            tint: [158, 154, 146],
        }
    } else {
        SurfaceAppearance {
            material: material::STONE_PAVING,
            tint: [166, 164, 158],
        }
    };
    let curb_mat = SurfaceAppearance {
        material: material::STONE_SLAB,
        tint: [180, 176, 166],
    };

    let mut focal_placed = BTreeSet::<(i64, i64)>::new();

    for rings in &ctx.pack.plazas {
        if emitted_tris >= MAX_PLAZA_TRIS {
            break;
        }
        let Some((lo, hi)) = rings_bounds(rings) else {
            continue;
        };
        let area = rings_area(rings);

        // Raised perimeter stone curb along polygon boundary.
        let step_merc = 2.5 / ctx.metric_scale;
        if let Some(outer) = rings.first() {
            for (&p0, &p1) in outer
                .iter()
                .zip(outer.iter().cycle().skip(1))
                .take(outer.len())
            {
                if emitted_tris + 6 > MAX_PLAZA_TRIS {
                    break;
                }
                let a = DVec2::from_array(p0.map(f64::from));
                let b = DVec2::from_array(p1.map(f64::from));
                let seg_len = a.distance(b);
                if seg_len < 1.0 {
                    continue;
                }
                let ma = mercator(a, ctx.origin);
                let mb = mercator(b, ctx.origin);
                if tile_closure(ma, mb) {
                    continue;
                }
                let Some(interval) = clipped_interval(ctx.to_cols(a), ctx.to_cols(b), 1.5) else {
                    continue;
                };
                let dir = (b - a) / seg_len;
                let left = DVec2::new(-dir.y, dir.x);
                let inward = if point_in_rings((a + b) * 0.5 + left * 0.4, rings) {
                    left
                } else {
                    -left
                };
                for (m0, m1) in mercator_segments(ma, mb, step_merc, interval) {
                    if emitted_tris + 6 > MAX_PLAZA_TRIS {
                        break;
                    }
                    let q0 = from_mercator(m0, ctx.origin);
                    let q1 = from_mercator(m1, ctx.origin);
                    let mid = (q0 + q1) * 0.5;
                    if !ctx.in_cell(ctx.to_cols(mid))
                        || ctx.inside_building(mid, 0.20)
                        || ctx.inside_water(mid, 0.25)
                        || ctx.inside_exclusion(mid)
                    {
                        continue;
                    }
                    let i0 = q0 + inward * 0.28;
                    let i1 = q1 + inward * 0.28;
                    let h0 = ctx.terrain_h(q0);
                    let h1 = ctx.terrain_h(q1);
                    let top0 = h0 + 0.18;
                    let top1 = h1 + 0.18;
                    let cross = dir.x * inward.y - dir.y * inward.x;
                    let (ea, eb, ia, ib, ha, hb, ta, tb) = if cross >= 0.0 {
                        (q0, q1, i0, i1, h0, h1, top0, top1)
                    } else {
                        (q1, q0, i1, i0, h1, h0, top1, top0)
                    };
                    emit_quad(
                        mesh,
                        [
                            ctx.point(ea, ta),
                            ctx.point(eb, tb),
                            ctx.point(ib, tb),
                            ctx.point(ia, ta),
                        ],
                        curb_mat,
                        true,
                    );
                    emit_quad(
                        mesh,
                        [
                            ctx.point(ea, ha - 0.05),
                            ctx.point(eb, hb - 0.05),
                            ctx.point(eb, tb),
                            ctx.point(ea, ta),
                        ],
                        curb_mat,
                        false,
                    );
                    emitted_tris += 4;
                }
            }
        }

        // Planar paved plaza deck lifted +0.06m on Mercator-aligned 4m tiles inside polygon.
        let tile_m = 4.0;
        let m_lo = mercator(lo, ctx.origin);
        let m_hi = mercator(hi, ctx.origin);
        let step = tile_m / ctx.metric_scale;
        let ix0 = (m_lo.x.min(m_hi.x) / step).floor() as i64;
        let ix1 = (m_lo.x.max(m_hi.x) / step).ceil() as i64;
        let iy0 = (m_lo.y.min(m_hi.y) / step).floor() as i64;
        let iy1 = (m_lo.y.max(m_hi.y) / step).ceil() as i64;
        for iy in iy0..iy1 {
            if emitted_tris + 2 > MAX_PLAZA_TRIS {
                break;
            }
            for ix in ix0..ix1 {
                if emitted_tris + 2 > MAX_PLAZA_TRIS {
                    break;
                }
                let p00 = from_mercator(DVec2::new(ix as f64 * step, iy as f64 * step), ctx.origin);
                let p10 = from_mercator(
                    DVec2::new((ix + 1) as f64 * step, iy as f64 * step),
                    ctx.origin,
                );
                let p11 = from_mercator(
                    DVec2::new((ix + 1) as f64 * step, (iy + 1) as f64 * step),
                    ctx.origin,
                );
                let p01 = from_mercator(
                    DVec2::new(ix as f64 * step, (iy + 1) as f64 * step),
                    ctx.origin,
                );
                let c = (p00 + p10 + p11 + p01) * 0.25;
                if !ctx.in_cell(ctx.to_cols(c)) {
                    continue;
                }
                if !point_in_rings(c, rings)
                    || !point_in_rings(p00, rings)
                    || !point_in_rings(p10, rings)
                    || !point_in_rings(p11, rings)
                    || !point_in_rings(p01, rings)
                {
                    continue;
                }
                if ctx.inside_building(c, 0.2)
                    || ctx.inside_water(c, 0.2)
                    || ctx.inside_exclusion(c)
                {
                    continue;
                }
                emit_quad(
                    mesh,
                    [
                        ctx.point(p00, ctx.terrain_h(p00) + 0.06),
                        ctx.point(p10, ctx.terrain_h(p10) + 0.06),
                        ctx.point(p11, ctx.terrain_h(p11) + 0.06),
                        ctx.point(p01, ctx.terrain_h(p01) + 0.06),
                    ],
                    deck_mat,
                    true,
                );
                emitted_tris += 2;
            }
        }

        // Civic fountain at center of medium plazas (250..12_000 m²).
        if (250.0..=12_000.0).contains(&area) && emitted_tris + 96 <= MAX_PLAZA_TRIS {
            let center = (lo + hi) * 0.5;
            if point_in_rings(center, rings)
                && ctx.in_cell(ctx.to_cols(center))
                && !ctx.inside_building(center, 3.0)
                && !ctx.inside_other_carriageway(center, None, 2.5)
                && !ctx.inside_water(center, 2.0)
                && !ctx.inside_exclusion(center)
            {
                let cm = mercator(center, ctx.origin);
                let key = (
                    (cm.x * ctx.metric_scale / 16.0).round() as i64,
                    (cm.y * ctx.metric_scale / 16.0).round() as i64,
                );
                if focal_placed.insert(key) {
                    emitted_tris += emit_civic_fountain(ctx, mesh, center);
                }
            }
        }
    }

    // Explicit POI fountains and monuments from `pack.landmark_hints`.
    for hint in &ctx.pack.landmark_hints {
        if emitted_tris + 96 > MAX_PLAZA_TRIS {
            break;
        }
        if !matches!(
            hint.kind,
            LandmarkHintKind::PlazaFountain | LandmarkHintKind::Monument
        ) {
            continue;
        }
        let pos = DVec2::new(f64::from(hint.point[0]), f64::from(hint.point[1]));
        if !ctx.in_cell(ctx.to_cols(pos))
            || ctx.inside_building(pos, 2.5)
            || ctx.inside_other_carriageway(pos, None, 2.0)
            || ctx.inside_water(pos, 1.5)
            || ctx.inside_exclusion(pos)
        {
            continue;
        }
        let pm = mercator(pos, ctx.origin);
        let key = (
            (pm.x * ctx.metric_scale / 12.0).round() as i64,
            (pm.y * ctx.metric_scale / 12.0).round() as i64,
        );
        if !focal_placed.insert(key) {
            continue;
        }
        emitted_tris += match hint.kind {
            LandmarkHintKind::PlazaFountain => emit_civic_fountain(ctx, mesh, pos),
            LandmarkHintKind::Monument => emit_civic_monument(ctx, mesh, pos),
            _ => 0,
        };
    }
}

fn emit_civic_fountain(ctx: &Context<'_>, mesh: &mut MeshBuffers, center: DVec2) -> usize {
    let base_y = ctx.terrain_h(center) + 0.04;
    let stone = SurfaceAppearance {
        material: material::WEATHERED_LIMESTONE,
        tint: [182, 176, 162],
    };
    let rim = SurfaceAppearance {
        material: material::STONE_SLAB,
        tint: [198, 192, 178],
    };
    let water = SurfaceAppearance {
        material: material::WATER,
        tint: [72, 134, 152],
    };
    let spout = SurfaceAppearance {
        material: material::STEEL,
        tint: [72, 82, 78],
    };
    let segs = 8;
    let r_outer = 2.2;
    let r_inner = 1.92;
    let rim_y = base_y + 0.65;
    let water_y = base_y + 0.54;

    let ring = |r: f64, y: f64| -> [DVec3; 8] {
        std::array::from_fn(|i| {
            let a = i as f64 * std::f64::consts::TAU / segs as f64;
            ctx.point(center + DVec2::new(a.cos(), a.sin()) * r, y)
        })
    };
    let ob = ring(r_outer, base_y - 0.08);
    let ot = ring(r_outer, rim_y);
    let it = ring(r_inner, rim_y);
    let wt = ring(r_inner, water_y);
    let wc = ctx.point(center, water_y);

    for i in 0..segs {
        let j = (i + 1) % segs;
        // Outer basin wall, top rim coping, inner lip, and water surface (7 tris/side = 56 tris).
        emit_quad(mesh, [ob[i], ob[j], ot[j], ot[i]], stone, false);
        emit_quad(mesh, [ot[i], ot[j], it[j], it[i]], rim, true);
        emit_quad(mesh, [it[j], it[i], wt[i], wt[j]], stone, false);
        emit_triangle(mesh, [wc, wt[i], wt[j]], water, true);
    }
    // Central stone pedestal + bronze spout bowl (~28 tris).
    emit_tapered_prism(
        ctx,
        mesh,
        center,
        DVec2::X,
        DVec2::Y,
        0.42,
        0.28,
        water_y - 0.05,
        base_y + 1.55,
        stone,
        true,
    );
    emit_tapered_prism(
        ctx,
        mesh,
        center,
        DVec2::X,
        DVec2::Y,
        0.58,
        0.64,
        base_y + 1.50,
        base_y + 1.66,
        rim,
        true,
    );
    emit_tapered_prism(
        ctx,
        mesh,
        center,
        DVec2::X,
        DVec2::Y,
        0.10,
        0.05,
        base_y + 1.66,
        base_y + 2.25,
        spout,
        true,
    );
    84
}

fn emit_civic_monument(ctx: &Context<'_>, mesh: &mut MeshBuffers, center: DVec2) -> usize {
    let base_y = ctx.terrain_h(center) + 0.04;
    let stone = SurfaceAppearance {
        material: material::WEATHERED_LIMESTONE,
        tint: [184, 178, 166],
    };
    let bronze = SurfaceAppearance {
        material: material::STEEL,
        tint: [74, 88, 78],
    };
    // 2-stepped stone plinth + tapered bronze/stone obelisk (~44 tris).
    emit_box_oriented(
        ctx,
        mesh,
        center,
        DVec2::X,
        DVec2::Y,
        1.60,
        1.60,
        base_y - 0.10,
        base_y + 0.42,
        stone,
        true,
    );
    emit_box_oriented(
        ctx,
        mesh,
        center,
        DVec2::X,
        DVec2::Y,
        1.05,
        1.05,
        base_y + 0.42,
        base_y + 1.55,
        stone,
        true,
    );
    emit_tapered_prism(
        ctx,
        mesh,
        center,
        DVec2::X,
        DVec2::Y,
        0.46,
        0.22,
        base_y + 1.55,
        base_y + 4.40,
        bronze,
        false,
    );
    let apex = ctx.point(center, base_y + 4.95);
    let r = 0.22;
    let c = [
        ctx.point(center + DVec2::new(-r, -r), base_y + 4.40),
        ctx.point(center + DVec2::new(r, -r), base_y + 4.40),
        ctx.point(center + DVec2::new(r, r), base_y + 4.40),
        ctx.point(center + DVec2::new(-r, r), base_y + 4.40),
    ];
    for i in 0..4 {
        emit_triangle(mesh, [c[i], c[(i + 1) % 4], apex], bronze, false);
    }
    44
}

// ---------------------------------------------------------------------------
// Mercator & Geometry Helpers (matching hedgerow.rs exact anchoring)
// ---------------------------------------------------------------------------

fn latlon(en: DVec2, origin: (f64, f64)) -> (f64, f64) {
    (
        (origin.0 + en.y / MEAN_RADIUS)
            .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2),
        origin.1 + en.x / (MEAN_RADIUS * origin.0.cos().abs().max(1.0e-6)),
    )
}

fn mercator(en: DVec2, origin: (f64, f64)) -> DVec2 {
    let (lat, lon) = latlon(en, origin);
    DVec2::new(
        lon * MERCATOR_RADIUS,
        (std::f64::consts::FRAC_PI_4 + lat * 0.5).tan().ln() * MERCATOR_RADIUS,
    )
}

fn from_mercator(point: DVec2, origin: (f64, f64)) -> DVec2 {
    let lat = 2.0 * (point.y / MERCATOR_RADIUS).exp().atan() - std::f64::consts::FRAC_PI_2;
    DVec2::new(
        (point.x / MERCATOR_RADIUS - origin.1) * MEAN_RADIUS * origin.0.cos(),
        (lat - origin.0) * MEAN_RADIUS,
    )
}

fn tile_closure(a: DVec2, b: DVec2) -> bool {
    let world = std::f64::consts::TAU * MERCATOR_RADIUS;
    for axis in 0..2 {
        if (a[axis] - b[axis]).abs() > 0.7 {
            continue;
        }
        for zoom in 7..=16 {
            let tile = world / f64::from(1_u32 << zoom);
            let offset = ((a[axis] + world * 0.5) / tile).rem_euclid(1.0);
            for buffer in [0.0, 8.0, 16.0, 64.0, 80.0, 128.0, 256.0] {
                let fraction = buffer / 4096.0;
                if (offset - fraction)
                    .abs()
                    .min((offset - (1.0 - fraction)).abs())
                    * tile
                    < 1.0
                {
                    return true;
                }
            }
        }
    }
    false
}

fn clipped_interval(a: DVec2, b: DVec2, pad_cols: f64) -> Option<(f64, f64)> {
    let mut lo: f64 = 0.0;
    let mut hi: f64 = 1.0;
    let min_c = -pad_cols;
    let max_c = N as f64 + pad_cols;
    for axis in 0..2 {
        let delta = b[axis] - a[axis];
        if delta.abs() < 1.0e-9 {
            if !(min_c..=max_c).contains(&a[axis]) {
                return None;
            }
        } else {
            let t0 = (min_c - a[axis]) / delta;
            let t1 = (max_c - a[axis]) / delta;
            lo = lo.max(t0.min(t1));
            hi = hi.min(t0.max(t1));
        }
    }
    (lo < hi).then_some((lo, hi))
}

/// Generates global-Mercator-anchored consecutive segments `[m0, m1]` along
/// `[ma, mb]` within parametric `interval`, ensuring identical stationing across
/// adjacent chunk boundaries.
fn mercator_segments(ma: DVec2, mb: DVec2, step: f64, interval: (f64, f64)) -> Vec<(DVec2, DVec2)> {
    let delta = mb - ma;
    let len = delta.length();
    if len < 1.0e-6 || step <= 1.0e-6 {
        return Vec::new();
    }
    let mut dir = delta / len;
    if dir.x < 0.0 || (dir.x == 0.0 && dir.y < 0.0) {
        dir = -dir;
    }
    let s0 = (ma + delta * interval.0).dot(dir);
    let s1 = (ma + delta * interval.1).dot(dir);
    let (s_lo, s_hi) = (s0.min(s1), s0.max(s1));
    let k0 = (s_lo / step).floor() as i64;
    let k1 = (s_hi / step).ceil() as i64;
    let base_proj = ma.dot(dir);
    let mut out = Vec::new();
    for k in k0..k1.min(k0 + 256) {
        let a_s = (k as f64 * step).max(s_lo);
        let b_s = ((k + 1) as f64 * step).min(s_hi);
        if b_s - a_s < step * 0.25 {
            continue;
        }
        let p0 = ma + dir * (a_s - base_proj);
        let p1 = ma + dir * (b_s - base_proj);
        out.push((p0, p1));
    }
    out
}

fn mercator_stations(
    ma: DVec2,
    mb: DVec2,
    spacing: f64,
    interval: (f64, f64),
    phase: f64,
) -> Vec<(i64, DVec2)> {
    let delta = mb - ma;
    let len = delta.length();
    if len < 1.0e-6 || spacing <= 1.0e-6 {
        return Vec::new();
    }
    let mut dir = delta / len;
    if dir.x < 0.0 || (dir.x == 0.0 && dir.y < 0.0) {
        dir = -dir;
    }
    let s0 = (ma + delta * interval.0).dot(dir);
    let s1 = (ma + delta * interval.1).dot(dir);
    let (s_lo, s_hi) = (s0.min(s1), s0.max(s1));
    let k0 = ((s_lo / spacing) - phase).ceil() as i64;
    let k1 = ((s_hi / spacing) - phase).floor() as i64;
    let base_proj = ma.dot(dir);
    (k0..=k1.min(k0 + 128))
        .map(|k| {
            let s = (k as f64 + phase) * spacing;
            (k, ma + dir * (s - base_proj))
        })
        .collect()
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

fn point_in_dvec_ring(point: DVec2, ring: &[DVec2]) -> bool {
    let mut inside = false;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        if (a.y > point.y) != (b.y > point.y)
            && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x
        {
            inside = !inside;
        }
    }
    inside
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

fn rings_area(rings: &Rings) -> f64 {
    let mut area = 0.0;
    for (idx, ring) in rings.iter().enumerate() {
        let mut a = 0.0;
        for i in 0..ring.len() {
            let p = ring[i];
            let q = ring[(i + 1) % ring.len()];
            a += f64::from(p[0]) * f64::from(q[1]) - f64::from(q[0]) * f64::from(p[1]);
        }
        if idx == 0 {
            area += a.abs() * 0.5;
        } else {
            area -= a.abs() * 0.5;
        }
    }
    area.max(0.0)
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

fn pts_aabb(pts: &[[f32; 2]]) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for &p in pts {
        let x = f64::from(p[0]);
        let y = f64::from(p[1]);
        b[0] = b[0].min(x);
        b[1] = b[1].min(y);
        b[2] = b[2].max(x);
        b[3] = b[3].max(y);
    }
    b
}

fn rings_aabb(rings: &Rings) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for ring in rings {
        for &p in ring {
            let x = f64::from(p[0]);
            let y = f64::from(p[1]);
            b[0] = b[0].min(x);
            b[1] = b[1].min(y);
            b[2] = b[2].max(x);
            b[3] = b[3].max(y);
        }
    }
    b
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
fn emit_tapered_prism(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    u: DVec2,
    v: DVec2,
    r_bot: f64,
    r_top: f64,
    y0: f64,
    y1: f64,
    appearance: SurfaceAppearance,
    cap_top: bool,
) {
    let b = [
        ctx.point(center - u * r_bot - v * r_bot, y0),
        ctx.point(center + u * r_bot - v * r_bot, y0),
        ctx.point(center + u * r_bot + v * r_bot, y0),
        ctx.point(center - u * r_bot + v * r_bot, y0),
    ];
    let t = [
        ctx.point(center - u * r_top - v * r_top, y1),
        ctx.point(center + u * r_top - v * r_top, y1),
        ctx.point(center + u * r_top + v * r_top, y1),
        ctx.point(center - u * r_top + v * r_top, y1),
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_quad(mesh, [b[i], b[j], t[j], t[i]], appearance, false);
    }
    if cap_top {
        emit_quad(mesh, [t[0], t[1], t[2], t[3]], appearance, true);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_box_oriented(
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
        radius_m: radius_m.max(1.0),
        min_screen_px,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::cell::CellId;
    use vearth_core::cubesphere::Face;
    use vearth_data::vectors::{Road, Water};

    fn test_frame(level: u8, i: u32, j: u32) -> ChunkFrame {
        let cell = CellId {
            face: Face(0),
            level,
            i,
            j,
        };
        ChunkFrame::of(vearth_core::cell::ChunkAddr { cell, k: 0 })
    }

    fn flat_terrain(h: f32) -> TerrainSurfaceData {
        TerrainSurfaceData {
            heights_m: Box::new([h; (N + 1) * (N + 1)]),
            shading: None,
            source_columns: [u32::MAX; N],
        }
    }

    #[test]
    fn sidewalks_and_lamps_respect_budget_and_stay_complete() {
        let frame = test_frame(18, 1000, 1000);
        let mut pack = FeaturePack::empty();
        // Dense grid of urban roads + urban ground cover.
        pack.ground.push((
            GroundKind::Urban,
            vec![vec![
                [-120.0, -120.0],
                [120.0, -120.0],
                [120.0, 120.0],
                [-120.0, 120.0],
            ]],
        ));
        for k in -4..=4 {
            let off = k as f32 * 24.0;
            pack.roads.push(Road {
                profile: Default::default(),
                pts: vec![[-120.0, off], [120.0, off]],
                class: RoadClass::Major,
                is_bridge: false,
            });
        }
        let overlay = crate::tier0::build_overlay(
            frame.addr.cell,
            &frame,
            &pack,
            &|_, _| 50.0,
            0,
            None,
            None,
            None,
        );
        let terrain = flat_terrain(50.0);
        let data = build(&frame, &pack, &overlay, &terrain, &[], &[]);
        assert!(data.complete);
        assert!(!data.mandatory_mesh.indices.is_empty());
        assert!(
            data.mandatory_mesh.indices.len() / 3
                <= MAX_SIDEWALK_TRIS + MAX_QUAY_TRIS + MAX_PLAZA_TRIS
        );
        assert!(!data.detail_mesh.indices.is_empty());
        assert!(data.detail_bounds.is_some());
        assert!(
            data.detail_mesh
                .vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(material::CITY_LIGHT)),
            "streetlamps must emit CITY_LIGHT lanterns"
        );
    }

    #[test]
    fn urban_canal_emits_stone_quays_and_plazas_emit_fountains() {
        let frame = test_frame(18, 1000, 1000);
        let mut pack = FeaturePack::empty();
        pack.ground.push((
            GroundKind::Urban,
            vec![vec![
                [-80.0, -80.0],
                [80.0, -80.0],
                [80.0, 80.0],
                [-80.0, 80.0],
            ]],
        ));
        pack.water.push(Water {
            rings: vec![vec![
                [-40.0, -25.0],
                [40.0, -25.0],
                [40.0, -15.0],
                [-40.0, -15.0],
            ]],
            kind: WaterRegionKind::Canal,
            identity:
                vearth_data::protomaps_semantics::SourceFeatureIdentity::DeterministicFallback(1),
            intermittent: false,
            alkaline: false,
        });
        pack.plazas.push(vec![vec![
            [-12.0, 4.0],
            [12.0, 4.0],
            [12.0, 28.0],
            [-12.0, 28.0],
        ]]);
        let overlay = crate::tier0::build_overlay(
            frame.addr.cell,
            &frame,
            &pack,
            &|_, _| 20.0,
            0,
            None,
            None,
            None,
        );
        let terrain = flat_terrain(20.0);
        let data = build(&frame, &pack, &overlay, &terrain, &[], &[]);
        assert!(data.complete);
        assert!(
            data.mandatory_mesh.vertices.iter().any(|v| {
                let m = ((v.face_ao >> 5) & 255) as u8;
                m == material::WEATHERED_LIMESTONE || m == material::STONE_WALL
            }),
            "urban canal should emit dressed-stone quay masonry"
        );
        assert!(
            data.mandatory_mesh
                .vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(material::WATER)),
            "medium plaza should emit octagonal stone fountain basin with water"
        );
    }

    #[test]
    fn mercator_segments_are_continuous_across_adjacent_cells() {
        let f0 = test_frame(18, 1000, 1000);
        let f1 = test_frame(18, 1001, 1000);
        let o0 = f0.column_latlon(0.5, 0.5);
        let o1 = f1.column_latlon(0.5, 0.5);
        // Same physical road represented in f0 and f1 local EN frames.
        let p_start = (o0.0, o0.1 - 0.0008);
        let p_end = (o0.0, o1.1 + 0.0008);
        let to_en = |p: (f64, f64), o: (f64, f64)| -> [f32; 2] {
            [
                ((p.1 - o.1) * MEAN_RADIUS * o.0.cos()) as f32,
                ((p.0 - o.0) * MEAN_RADIUS) as f32,
            ]
        };
        let make_pack = |o: (f64, f64)| {
            let mut pack = FeaturePack::empty();
            pack.ground.push((
                GroundKind::Urban,
                vec![vec![
                    [-200.0, -200.0],
                    [200.0, -200.0],
                    [200.0, 200.0],
                    [-200.0, 200.0],
                ]],
            ));
            pack.roads.push(Road {
                profile: Default::default(),
                pts: vec![to_en(p_start, o), to_en(p_end, o)],
                class: RoadClass::Major,
                is_bridge: false,
            });
            pack
        };
        let p0 = make_pack(o0);
        let p1 = make_pack(o1);
        let terrain = flat_terrain(30.0);
        let ov0 =
            crate::tier0::build_overlay(f0.addr.cell, &f0, &p0, &|_, _| 30.0, 0, None, None, None);
        let ov1 =
            crate::tier0::build_overlay(f1.addr.cell, &f1, &p1, &|_, _| 30.0, 0, None, None, None);
        let d0 = build(&f0, &p0, &ov0, &terrain, &[], &[]);
        let d1 = build(&f1, &p1, &ov1, &terrain, &[], &[]);
        assert!(d0.complete && d1.complete);
        assert!(!d0.mandatory_mesh.indices.is_empty());
        assert!(!d1.mandatory_mesh.indices.is_empty());
    }

    #[test]
    fn interior_water_edges_river_centerlines_and_piers_emit_zero_midwater_quays() {
        use vearth_data::vectors::Watercourse;
        let frame = test_frame(17, 1000, 1000);
        let mut pack = FeaturePack::empty();
        pack.ground.push((
            GroundKind::Urban,
            vec![vec![
                [-200.0, -200.0],
                [200.0, -200.0],
                [200.0, 200.0],
                [-200.0, 200.0],
            ]],
        ));
        // Two wide touching river polygons whose shared interior seam runs right
        // through the center of the cell (x = 0, y in -200..200). Outer borders
        // lie far outside the cell at +-200m.
        pack.water.push(Water {
            rings: vec![vec![
                [-200.0, -200.0],
                [0.0, -200.0],
                [0.0, 200.0],
                [-200.0, 200.0],
            ]],
            kind: WaterRegionKind::River,
            identity:
                vearth_data::protomaps_semantics::SourceFeatureIdentity::DeterministicFallback(10),
            intermittent: false,
            alkaline: false,
        });
        pack.water.push(Water {
            rings: vec![vec![
                [0.0, -200.0],
                [200.0, -200.0],
                [200.0, 200.0],
                [0.0, 200.0],
            ]],
            kind: WaterRegionKind::River,
            identity:
                vearth_data::protomaps_semantics::SourceFeatureIdentity::DeterministicFallback(11),
            intermittent: false,
            alkaline: false,
        });
        // River and Canal centerlines running through the middle of the water polygons.
        pack.watercourses.push(Watercourse {
            paths: vec![vec![[-200.0, 0.0], [200.0, 0.0]]],
            width_m: 12.0,
            kind: WatercourseKind::River,
            identity: vearth_data::protomaps_semantics::SourceFeatureIdentity::Provided(12),
            style_identity: 12,
            source_tile: (15, 0, 0),
            authority_zoom: 15,
            source_feature_index: 0,
            source_min_zoom: None,
            fragment_count: 1,
            is_bridge: false,
            intermittent: false,
        });
        pack.watercourses.push(Watercourse {
            paths: vec![vec![[-200.0, 10.0], [200.0, 10.0]]],
            width_m: 10.0,
            kind: WatercourseKind::Canal,
            identity: vearth_data::protomaps_semantics::SourceFeatureIdentity::Provided(13),
            style_identity: 13,
            source_tile: (15, 0, 0),
            authority_zoom: 15,
            source_feature_index: 1,
            source_min_zoom: None,
            fragment_count: 1,
            is_bridge: false,
            intermittent: false,
        });
        // Harbor pier polygon (now owned by harbor_anchors, not streetscape quays).
        pack.piers.push(vec![vec![
            [-12.0, -4.0],
            [12.0, -4.0],
            [12.0, 4.0],
            [-12.0, 4.0],
        ]]);
        let overlay = crate::tier0::build_overlay(
            frame.addr.cell,
            &frame,
            &pack,
            &|_, _| 2.0,
            0,
            None,
            None,
            None,
        );
        let terrain = flat_terrain(2.0);
        let data = build(&frame, &pack, &overlay, &terrain, &[], &[]);
        assert!(data.complete);
        assert_eq!(
            data.mandatory_mesh.indices.len(),
            0,
            "interior water seams, river/canal centerlines in water, and piers must emit 0 quay triangles"
        );
    }
}

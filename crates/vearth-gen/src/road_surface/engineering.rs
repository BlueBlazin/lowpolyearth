//! Engineered 3D road and railway infrastructure appended to `road_surface`:
//! - Mercator-anchored lane markings (dashed centerlines, solid edge lines)
//!   and zebra crosswalks suppressed cleanly at intersections (`L >= 16`)
//! - Mountain switchback cut-and-fill stone retaining walls, uphill breast
//!   walls, galvanized W-beam guardrails, and Alpine stone bollards (`L >= 16`)
//! - Full ballasted railways: trapezoidal crushed-stone ballast prism (`L >= 15`),
//!   extruded twin standard-gauge steel rails (`L >= 15`), overhead catenary masts
//!   (`L >= 16`), and Mercator-anchored sleepers/crossties + contact wire (`L >= 17`)
//!
//! All periodic features anchor in global Web Mercator arclength so adjacent
//! terrain cells align seamlessly across chunk borders.

use glam::{DVec2, DVec3};
use vearth_core::{
    ellipsoid::{self, MEAN_RADIUS},
    frame::ChunkFrame,
    mesh::{MeshBuffers, SurfaceVertex, encode_surface_normal},
};
use vearth_data::{
    admin_regions::AdminRegionAtlas,
    road_profile::RoadDetail,
    settlement::{SettlementAtlas, SettlementClass},
    vectors::{FeaturePack, GroundKind, Rings, RoadClass},
};

use super::{RAIL_OFFSET_M, ROAD_LIFT_M, crown_height_m};
use crate::{
    N, SurfaceAppearance, TerrainSurfaceData,
    architecture_catalog::{RegionalFamily, family_for_context},
    built_surface::SpatialAabbGrid,
    material, road_catalog, road_materials,
    tier0::GridProj,
    water_surface::WaterTriangle,
};

const MERCATOR_RADIUS: f64 = 6_378_137.0;
const RAIL_MIN_LEVEL: u8 = 15;
const ENGINEERING_MIN_LEVEL: u8 = 18;
const SLEEPER_MIN_LEVEL: u8 = 18;

const MAX_MARKING_TRIS: usize = 4_000;
const MAX_WALL_TRIS: usize = 4_000;
const MAX_RAIL_TRIS: usize = 5_000;

pub(super) fn build(
    frame: &ChunkFrame,
    pack: &FeaturePack,
    terrain: &TerrainSurfaceData,
    exclusions: &[Vec<DVec2>],
    water: &[WaterTriangle],
) -> MeshBuffers {
    let mut mesh = MeshBuffers::default();
    let level = frame.addr.cell.level;
    if level < RAIL_MIN_LEVEL || pack.roads.is_empty() {
        return mesh;
    }

    let origin = frame.column_latlon(0.5, 0.5);
    let projection = GridProj::of(frame, origin.0, origin.1);
    let o_col = DVec2::from_array(projection.to_cols([0.0, 0.0]).map(f64::from));
    let e_col = DVec2::from_array(projection.to_cols([100.0, 0.0]).map(f64::from)) - o_col;
    let n_col = DVec2::from_array(projection.to_cols([0.0, 100.0]).map(f64::from)) - o_col;
    let flip_winding = e_col.perp_dot(n_col) < 0.0;
    let metric_scale = origin.0.cos().abs().max(0.1);
    let admin = AdminRegionAtlas::bundled().context_at(origin.0, origin.1);
    let family = admin.and_then(family_for_context);
    let settlement = SettlementAtlas::bundled().class_at(origin.0, origin.1);
    let materials = road_materials::Resolver::new(frame, pack);

    let mut water_indices = Vec::new();
    let mut water_bounds = Vec::new();
    for (idx, w) in pack.water.iter().enumerate() {
        if w.creates_surface_water() {
            water_indices.push(idx);
            water_bounds.push(rings_aabb(&w.rings));
        }
    }
    let water_grid = SpatialAabbGrid::<8>::new(water_bounds);

    let water_tri_bounds: Vec<[f64; 4]> = water
        .iter()
        .map(|tri| {
            let mut b = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            for v in &tri.vertices {
                let x = f64::from(v[0]);
                let z = f64::from(v[2]);
                b[0] = b[0].min(x);
                b[1] = b[1].min(z);
                b[2] = b[2].max(x);
                b[3] = b[3].max(z);
            }
            b
        })
        .collect();
    let water_tri_grid = SpatialAabbGrid::<8>::new(water_tri_bounds);

    let all_building_bounds: Vec<[f64; 4]> = pack
        .buildings
        .iter()
        .map(|b| rings_aabb(&b.rings))
        .collect();
    let mut ground_building_indices = Vec::new();
    let mut ground_building_bounds = Vec::new();
    for (idx, b) in pack.buildings.iter().enumerate() {
        if b.min_height_m <= 0.5 {
            ground_building_indices.push(idx);
            ground_building_bounds.push(all_building_bounds[idx]);
        }
    }
    let all_building_grid = SpatialAabbGrid::<8>::new(all_building_bounds);
    let ground_building_grid = SpatialAabbGrid::<8>::new(ground_building_bounds);

    let mut urban_ground_indices = Vec::new();
    let mut urban_ground_bounds = Vec::new();
    for (idx, (kind, rings)) in pack.ground.iter().enumerate() {
        if matches!(kind, GroundKind::Urban | GroundKind::Paved) {
            urban_ground_indices.push(idx);
            urban_ground_bounds.push(rings_aabb(rings));
        }
    }
    let urban_ground_grid = SpatialAabbGrid::<8>::new(urban_ground_bounds);

    let mut road_entries = Vec::new();
    let mut road_bounds = Vec::new();
    for (idx, r) in pack.roads.iter().enumerate() {
        if !r.is_bridge && r.class != RoadClass::Rail && r.profile.detail != RoadDetail::Pier {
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
        terrain,
        exclusions,
        water,
        origin,
        projection,
        flip_winding,
        metric_scale,
        family,
        settlement,
        admin,
        materials,
        level,
        water_indices,
        water_grid,
        water_tri_grid,
        all_building_grid,
        ground_building_indices,
        ground_building_grid,
        urban_ground_indices,
        urban_ground_grid,
        road_entries,
        road_grid,
    };

    emit_ballasted_railways(&ctx, &mut mesh);
    if level >= ENGINEERING_MIN_LEVEL {
        let intersections = detect_intersections(pack);
        emit_lane_markings_and_crosswalks(&ctx, &intersections, &mut mesh);
        emit_mountain_retaining_walls_and_guardrails(&ctx, &mut mesh);
    }

    mesh
}

struct Context<'a> {
    frame: &'a ChunkFrame,
    pack: &'a FeaturePack,
    terrain: &'a TerrainSurfaceData,
    exclusions: &'a [Vec<DVec2>],
    water: &'a [WaterTriangle],
    origin: (f64, f64),
    projection: GridProj,
    flip_winding: bool,
    metric_scale: f64,
    family: Option<RegionalFamily>,
    settlement: SettlementClass,
    admin: Option<vearth_data::admin_regions::AdminRegionContext>,
    materials: road_materials::Resolver<'a>,
    level: u8,
    water_indices: Vec<usize>,
    water_grid: SpatialAabbGrid<8>,
    water_tri_grid: SpatialAabbGrid<8>,
    all_building_grid: SpatialAabbGrid<8>,
    ground_building_indices: Vec<usize>,
    ground_building_grid: SpatialAabbGrid<8>,
    urban_ground_indices: Vec<usize>,
    urban_ground_grid: SpatialAabbGrid<8>,
    road_entries: Vec<(usize, f64)>,
    road_grid: SpatialAabbGrid<8>,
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

    fn terrain_h(&self, en: DVec2) -> f64 {
        let cols = self.to_cols(en);
        terrain_height(self.terrain, cols)
    }

    fn point(&self, en: DVec2, elev_m: f64) -> DVec3 {
        let (lat, lon) = latlon(en, self.origin);
        let ecef = ellipsoid::geodetic_to_ecef(lat, lon, elev_m);
        self.frame.ecef_to_local(ecef)
    }

    fn inside_exclusion(&self, en: DVec2) -> bool {
        if self.exclusions.is_empty() {
            return false;
        }
        let cols = self.to_cols(en);
        self.exclusions
            .iter()
            .any(|ring| point_in_dvec_ring(cols, ring))
    }

    fn inside_water(&self, en: DVec2, pad: f64) -> bool {
        let p2 = pad * pad;
        if self.water_grid.any_within(en.x, en.y, pad, |slot| {
            let idx = self.water_indices[slot];
            rings_within_dist_sq(en, &self.pack.water[idx].rings, p2)
        }) {
            return true;
        }
        if !self.water.is_empty() {
            let cols = self.to_cols(en);
            if self
                .water_tri_grid
                .any_within(cols.x, cols.y, 0.0, |tri_idx| {
                    let tri = &self.water[tri_idx];
                    let a =
                        DVec2::new(f64::from(tri.vertices[0][0]), f64::from(tri.vertices[0][2]));
                    let b =
                        DVec2::new(f64::from(tri.vertices[1][0]), f64::from(tri.vertices[1][2]));
                    let c =
                        DVec2::new(f64::from(tri.vertices[2][0]), f64::from(tri.vertices[2][2]));
                    point_in_triangle_2d(cols, a, b, c)
                })
            {
                return true;
            }
        }
        false
    }

    fn inside_building(&self, en: DVec2, pad: f64) -> bool {
        let p2 = pad * pad;
        self.ground_building_grid
            .any_within(en.x, en.y, pad, |slot| {
                let idx = self.ground_building_indices[slot];
                rings_within_dist_sq(en, &self.pack.buildings[idx].rings, p2)
            })
    }

    fn inside_other_road(&self, en: DVec2, skip_idx: Option<usize>, pad: f64) -> bool {
        self.road_grid.any_within(en.x, en.y, pad, |slot| {
            let (idx, half_w) = self.road_entries[slot];
            if Some(idx) == skip_idx {
                return false;
            }
            let half = half_w + pad;
            polyline_within_dist_sq(en, &self.pack.roads[idx].pts, half * half)
        })
    }

    fn inside_higher_priority_road(&self, en: DVec2, road_idx: usize, class: RoadClass) -> bool {
        let rank = |c: RoadClass| match c {
            RoadClass::Highway => 3u8,
            RoadClass::Major => 2,
            RoadClass::Medium => 1,
            _ => 0,
        };
        let my_rank = rank(class);
        self.road_grid.any_within(en.x, en.y, 0.25, |slot| {
            let (idx, half_w) = self.road_entries[slot];
            if idx == road_idx {
                return false;
            }
            let other = &self.pack.roads[idx];
            if other.is_bridge || other.profile.detail == RoadDetail::Pier {
                return false;
            }
            let other_rank = rank(other.class);
            if other_rank < my_rank || (other_rank == my_rank && idx > road_idx) {
                return false;
            }
            let half = (half_w - 0.15).max(0.5);
            polyline_within_dist_sq(en, &other.pts, half * half)
        })
    }

    fn is_urban_area(&self, en: DVec2) -> bool {
        if matches!(
            self.settlement,
            SettlementClass::City | SettlementClass::Town
        ) {
            return true;
        }
        let r = 28.0;
        let r2 = r * r;
        if self.all_building_grid.any_within(en.x, en.y, r, |idx| {
            rings_within_dist_sq(en, &self.pack.buildings[idx].rings, r2)
        }) {
            return true;
        }
        self.urban_ground_grid.any_within(en.x, en.y, r, |slot| {
            let idx = self.urban_ground_indices[slot];
            rings_within_dist_sq(en, &self.pack.ground[idx].1, r2)
        })
    }

    fn is_north_america(&self) -> bool {
        matches!(
            self.family,
            Some(
                RegionalFamily::NorthAmerican
                    | RegionalFamily::NewEngland
                    | RegionalFamily::NorthAmericanSouth
                    | RegionalFamily::PacificNorthwest
                    | RegionalFamily::NorthAmericanDry
                    | RegionalFamily::Quebec
            )
        )
    }

    fn is_mountain_parapet_region(&self) -> bool {
        matches!(
            self.family,
            Some(
                RegionalFamily::Alpine
                    | RegionalFamily::JulianAlpine
                    | RegionalFamily::Nordic
                    | RegionalFamily::Italian
                    | RegionalFamily::Mediterranean
                    | RegionalFamily::Adriatic
                    | RegionalFamily::Iberian
                    | RegionalFamily::PortugueseAtlantic
                    | RegionalFamily::BritishIsles
                    | RegionalFamily::Japanese
                    | RegionalFamily::JapaneseSnow
            )
        )
    }

    fn retaining_wall_appearance(&self) -> (SurfaceAppearance, SurfaceAppearance) {
        let recipe = road_catalog::recipe(self.origin.0, self.origin.1, self.admin);
        let stone_rgb = recipe.colors[road_catalog::Finish::Stone.index()];
        let clamp = |v: f32| v.clamp(32.0, 236.0).round() as u8;
        let cool_granite = matches!(
            self.family,
            Some(
                RegionalFamily::Alpine
                    | RegionalFamily::JulianAlpine
                    | RegionalFamily::Nordic
                    | RegionalFamily::PacificNorthwest
                    | RegionalFamily::Japanese
                    | RegionalFamily::JapaneseSnow
            )
        );
        let wall = SurfaceAppearance {
            material: if cool_granite {
                material::STONE_WALL
            } else {
                material::WEATHERED_LIMESTONE
            },
            tint: [
                clamp(stone_rgb[0] * 0.90),
                clamp(stone_rgb[1] * 0.90),
                clamp(stone_rgb[2] * 0.90),
            ],
        };
        let coping = SurfaceAppearance {
            material: material::STONE_SLAB,
            tint: [
                clamp(stone_rgb[0] * 1.08),
                clamp(stone_rgb[1] * 1.08),
                clamp(stone_rgb[2] * 1.08),
            ],
        };
        (wall, coping)
    }
}

// ---------------------------------------------------------------------------
// 1. Intersection Detection, Lane Markings & Zebra Crosswalks (L >= 16)
// ---------------------------------------------------------------------------

struct IntersectionNode {
    en: DVec2,
    suppress_r: f64,
    major_or_medium: bool,
}

fn detect_intersections(pack: &FeaturePack) -> Vec<IntersectionNode> {
    struct Seg {
        road_idx: usize,
        a: DVec2,
        b: DVec2,
        half_w: f64,
        major_or_medium: bool,
    }
    let mut segs = Vec::new();
    for (idx, road) in pack.roads.iter().enumerate() {
        if road.is_bridge
            || road.class == RoadClass::Rail
            || road.class == RoadClass::Path
            || road.profile.detail == RoadDetail::Pier
            || road.pts.len() < 2
        {
            continue;
        }
        let half_w = f64::from(road.width_m()) * 0.5;
        let major_or_medium = matches!(road.class, RoadClass::Major | RoadClass::Medium);
        for pair in road.pts.windows(2) {
            let a = DVec2::from_array(pair[0].map(f64::from));
            let b = DVec2::from_array(pair[1].map(f64::from));
            if a.is_finite() && b.is_finite() && a.distance_squared(b) > 0.25 {
                segs.push(Seg {
                    road_idx: idx,
                    a,
                    b,
                    half_w,
                    major_or_medium,
                });
            }
        }
    }
    let mut nodes: Vec<IntersectionNode> = Vec::new();
    let max_segs = segs.len().min(1024);
    for i in 0..max_segs {
        let a0 = segs[i].a;
        let a1 = segs[i].b;
        let a_min = a0.min(a1) - DVec2::splat(1.25);
        let a_max = a0.max(a1) + DVec2::splat(1.25);
        for j in (i + 1)..max_segs {
            if segs[i].road_idx == segs[j].road_idx {
                continue;
            }
            let b0 = segs[j].a;
            let b1 = segs[j].b;
            let b_min = b0.min(b1);
            let b_max = b0.max(b1);
            if b_max.x < a_min.x || b_min.x > a_max.x || b_max.y < a_min.y || b_min.y > a_max.y {
                continue;
            }
            let hit = segment_intersection_or_near(a0, a1, b0, b1, 1.2);
            let Some(pt) = hit else {
                continue;
            };
            let suppress_r = segs[i].half_w.max(segs[j].half_w) + 2.0;
            let major_or_medium = segs[i].major_or_medium || segs[j].major_or_medium;
            if let Some(existing) = nodes.iter_mut().find(|n| n.en.distance_squared(pt) < 16.0) {
                existing.suppress_r = existing.suppress_r.max(suppress_r);
                existing.major_or_medium |= major_or_medium;
            } else {
                nodes.push(IntersectionNode {
                    en: pt,
                    suppress_r,
                    major_or_medium,
                });
            }
        }
    }
    nodes
}

fn emit_lane_markings_and_crosswalks(
    ctx: &Context<'_>,
    intersections: &[IntersectionNode],
    mesh: &mut MeshBuffers,
) {
    let mut emitted_tris = 0usize;
    let white_paint = SurfaceAppearance {
        material: material::CONCRETE_PATH,
        tint: [224, 222, 214],
    };
    let center_paint = if ctx.is_north_america() {
        SurfaceAppearance {
            material: material::CONCRETE_PATH,
            tint: [218, 178, 76],
        }
    } else {
        white_paint
    };

    let near_intersection = |en: DVec2, extra: f64| -> bool {
        intersections.iter().any(|n| {
            let r = n.suppress_r + extra;
            n.en.distance_squared(en) < r * r
        })
    };

    let stripe_half_w = 0.09;
    let edge_step_merc = 8.0 / ctx.metric_scale;
    let dash_period_merc = 9.0 / ctx.metric_scale;
    let highway_crown = crown_height_m(RoadClass::Highway, ctx.level);

    for (road_idx, road) in ctx.pack.roads.iter().enumerate() {
        if emitted_tris >= MAX_MARKING_TRIS {
            break;
        }
        if road.is_bridge || road.profile.detail == RoadDetail::Pier || road.pts.len() < 2 {
            continue;
        }

        // Explicit zebra crossing way (`RoadDetail::Crossing`).
        if road.profile.detail == RoadDetail::Crossing {
            for pair in road.pts.windows(2) {
                if emitted_tris + 24 > MAX_MARKING_TRIS {
                    break;
                }
                let a = DVec2::from_array(pair[0].map(f64::from));
                let b = DVec2::from_array(pair[1].map(f64::from));
                let len = a.distance(b);
                if !len.is_finite() || len < 1.5 {
                    continue;
                }
                let dir = (b - a) / len;
                let right = DVec2::new(dir.y, -dir.x);
                let bars = ((len / 1.0).floor() as usize).clamp(2, 16);
                for k in 0..bars {
                    if emitted_tris + 6 > MAX_MARKING_TRIS {
                        break;
                    }
                    let s0 = (k as f64 + 0.25) * (len / bars as f64);
                    let s1 = (s0 + 0.50).min(len);
                    let p0 = a + dir * s0;
                    let p1 = a + dir * s1;
                    let mid = (p0 + p1) * 0.5;
                    if ctx.inside_water(mid, 0.2)
                        || ctx.inside_building(mid, 0.1)
                        || ctx.inside_exclusion(mid)
                    {
                        continue;
                    }
                    let lift = ROAD_LIFT_M + highway_crown + 0.032;
                    emitted_tris +=
                        emit_stripe_quad(ctx, mesh, p0, p1, right * 1.2, lift, white_paint);
                }
            }
            continue;
        }

        // Centerlines & edge lines on ASPHALT Highway/Major/Medium roads only.
        if !matches!(
            road.class,
            RoadClass::Highway | RoadClass::Major | RoadClass::Medium
        ) {
            continue;
        }
        if ctx.materials.appearance(road).material != material::ASPHALT {
            continue;
        }
        let half_w = f64::from(road.width_m()) * 0.5;
        let crown = crown_height_m(road.class, ctx.level);
        let draw_edge_lines = matches!(road.class, RoadClass::Highway | RoadClass::Major);

        for pair in road.pts.windows(2) {
            if emitted_tris >= MAX_MARKING_TRIS {
                break;
            }
            let a = DVec2::from_array(pair[0].map(f64::from));
            let b = DVec2::from_array(pair[1].map(f64::from));
            let seg_len = a.distance(b);
            if !seg_len.is_finite() || seg_len < 2.0 {
                continue;
            }
            let ma = mercator(a, ctx.origin);
            let mb = mercator(b, ctx.origin);
            let Some(interval) = clipped_interval(ctx.to_cols(a), ctx.to_cols(b), 1.0) else {
                continue;
            };
            let dir = (b - a) / seg_len;
            let right = DVec2::new(dir.y, -dir.x);

            // Dashed centerline: 3.0m paint / 6.0m gap anchored in Mercator arclength.
            for (m0, m1) in mercator_dashes(ma, mb, dash_period_merc, 3.0 / 9.0, interval) {
                if emitted_tris + 8 > MAX_MARKING_TRIS {
                    break;
                }
                let p0 = from_mercator(m0, ctx.origin);
                let p1 = from_mercator(m1, ctx.origin);
                let mid = (p0 + p1) * 0.5;
                if near_intersection(mid, 0.0)
                    || ctx.inside_higher_priority_road(mid, road_idx, road.class)
                    || ctx.inside_water(mid, 0.25)
                    || ctx.inside_building(mid, 0.15)
                    || ctx.inside_exclusion(mid)
                {
                    continue;
                }
                let lift = ROAD_LIFT_M + crown + 0.028;
                emitted_tris +=
                    emit_stripe_quad(ctx, mesh, p0, p1, right * stripe_half_w, lift, center_paint);
            }

            // Solid edge lines on Highway and Major roads.
            if draw_edge_lines && half_w > 2.2 {
                let edge_off = half_w - 0.35;
                let u_edge = ((edge_off / half_w - 0.55) / 0.45).clamp(0.0, 1.0);
                let edge_lift = ROAD_LIFT_M + crown * (1.0 - u_edge) + 0.028;
                for (m0, m1) in mercator_segments(ma, mb, edge_step_merc, interval) {
                    if emitted_tris + 24 > MAX_MARKING_TRIS {
                        break;
                    }
                    let p0 = from_mercator(m0, ctx.origin);
                    let p1 = from_mercator(m1, ctx.origin);
                    let mid = (p0 + p1) * 0.5;
                    if near_intersection(mid, 0.5)
                        || ctx.inside_higher_priority_road(mid, road_idx, road.class)
                    {
                        continue;
                    }
                    for side in [-1.0_f64, 1.0_f64] {
                        let e0 = p0 + right * (side * edge_off);
                        let e1 = p1 + right * (side * edge_off);
                        let emid = (e0 + e1) * 0.5;
                        if ctx.inside_higher_priority_road(emid, road_idx, road.class)
                            || ctx.inside_water(emid, 0.20)
                            || ctx.inside_building(emid, 0.10)
                            || ctx.inside_exclusion(emid)
                        {
                            continue;
                        }
                        emitted_tris += emit_stripe_quad(
                            ctx,
                            mesh,
                            e0,
                            e1,
                            right * stripe_half_w,
                            edge_lift,
                            white_paint,
                        );
                    }
                }
            }

            // Automatic zebra crosswalks at urban Major/Medium intersection throats (L >= 17).
            if ctx.level >= SLEEPER_MIN_LEVEL
                && matches!(road.class, RoadClass::Major | RoadClass::Medium)
            {
                for node in intersections {
                    if emitted_tris + 48 > MAX_MARKING_TRIS {
                        break;
                    }
                    if !node.major_or_medium {
                        continue;
                    }
                    let proj = (node.en - a).dot(dir);
                    if proj < -2.0 || proj > seg_len + 2.0 {
                        continue;
                    }
                    let closest = a + dir * proj.clamp(0.0, seg_len);
                    if closest.distance_squared(node.en) > (half_w + 1.5).powi(2) {
                        continue;
                    }
                    for sign in [-1.0_f64, 1.0_f64] {
                        let throat_s = proj + sign * (node.suppress_r + 0.8);
                        if throat_s < 1.5 || throat_s > seg_len - 1.5 {
                            continue;
                        }
                        let center = a + dir * throat_s;
                        if !ctx.is_urban_area(center)
                            || ctx.inside_water(center, 0.5)
                            || ctx.inside_building(center, 0.2)
                            || ctx.inside_exclusion(center)
                            || ctx.inside_other_road(center, Some(road_idx), 0.2)
                        {
                            continue;
                        }
                        let usable_half = (half_w - 0.6).max(1.0);
                        let span = usable_half * 2.0;
                        let bar_count = ((span / 1.0).floor() as usize).clamp(2, 12);
                        let step = span / bar_count as f64;
                        let lift = ROAD_LIFT_M + crown + 0.032;
                        for b_idx in 0..bar_count {
                            if emitted_tris + 6 > MAX_MARKING_TRIS {
                                break;
                            }
                            let lat = -usable_half + (b_idx as f64 + 0.5) * step;
                            let bar_c = center + right * lat;
                            let bar_a = bar_c - dir * 1.3;
                            let bar_b = bar_c + dir * 1.3;
                            emitted_tris += emit_stripe_quad(
                                ctx,
                                mesh,
                                bar_a,
                                bar_b,
                                right * 0.25,
                                lift,
                                white_paint,
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Mountain Switchback Cut-and-Fill Retaining Walls & Guardrails (L >= 16)
// ---------------------------------------------------------------------------

fn emit_mountain_retaining_walls_and_guardrails(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let mut emitted_tris = 0usize;
    let (wall_mat, coping_mat) = ctx.retaining_wall_appearance();
    let steel_rail = SurfaceAppearance {
        material: material::STEEL,
        tint: [134, 140, 144],
    };
    let timber_rail = SurfaceAppearance {
        material: material::TIMBER_WALL,
        tint: [106, 82, 60],
    };
    let step_merc = 4.0 / ctx.metric_scale;
    let mountain_parapet = ctx.is_mountain_parapet_region();

    for (road_idx, road) in ctx.pack.roads.iter().enumerate() {
        if emitted_tris >= MAX_WALL_TRIS {
            break;
        }
        if road.is_bridge
            || road.profile.detail == RoadDetail::Pier
            || matches!(road.class, RoadClass::Rail | RoadClass::Path)
            || road.pts.len() < 2
        {
            continue;
        }
        let half_w = f64::from(road.width_m()) * 0.5;
        let use_steel_guardrail = matches!(
            road.class,
            RoadClass::Highway | RoadClass::Major | RoadClass::Medium
        );

        for pair in road.pts.windows(2) {
            if emitted_tris >= MAX_WALL_TRIS {
                break;
            }
            let a = DVec2::from_array(pair[0].map(f64::from));
            let b = DVec2::from_array(pair[1].map(f64::from));
            let seg_len = a.distance(b);
            if !seg_len.is_finite() || seg_len < 1.5 {
                continue;
            }
            let ma = mercator(a, ctx.origin);
            let mb = mercator(b, ctx.origin);
            let Some(interval) = clipped_interval(ctx.to_cols(a), ctx.to_cols(b), 1.5) else {
                continue;
            };
            let dir = (b - a) / seg_len;
            let right = DVec2::new(dir.y, -dir.x);

            for (seg_idx, (m0, m1)) in mercator_segments(ma, mb, step_merc, interval)
                .into_iter()
                .enumerate()
            {
                if emitted_tris + 24 > MAX_WALL_TRIS {
                    return;
                }
                let p0 = from_mercator(m0, ctx.origin);
                let p1 = from_mercator(m1, ctx.origin);

                for side in [-1.0_f64, 1.0_f64] {
                    if emitted_tris + 24 > MAX_WALL_TRIS {
                        return;
                    }
                    let outward = right * side;
                    let e0 = p0 + outward * half_w;
                    let e1 = p1 + outward * half_w;
                    let mid_edge = (e0 + e1) * 0.5;
                    if !ctx.in_cell(ctx.to_cols(mid_edge))
                        || ctx.inside_water(mid_edge, 0.5)
                        || ctx.inside_building(mid_edge + outward * 0.5, 0.25)
                        || ctx.inside_other_road(mid_edge + outward * 0.5, Some(road_idx), 0.3)
                        || ctx.inside_exclusion(mid_edge)
                    {
                        continue;
                    }

                    // Sample perpendicular slope strictly inside the cell to prevent edge artifacts.
                    let h_edge = ctx.terrain_h(mid_edge);
                    let near_pt = mid_edge + outward * 2.0;
                    let far_pt = mid_edge + outward * 6.0;
                    if !ctx.in_cell(ctx.to_cols(near_pt)) {
                        continue;
                    }
                    let h_near = ctx.terrain_h(near_pt);
                    let (sample_far_h, dist_far) = if ctx.in_cell(ctx.to_cols(far_pt)) {
                        (ctx.terrain_h(far_pt), 6.0)
                    } else {
                        (h_near, 2.0)
                    };
                    let fill_drop = h_edge - h_near;
                    let outward_slope = (h_edge - sample_far_h) / dist_far;
                    let cut_rise = h_near - h_edge;
                    let inward_slope = (sample_far_h - h_edge) / dist_far;

                    let (a_pt, b_pt) = if side > 0.0 { (e0, e1) } else { (e1, e0) };
                    let h0 = ctx.terrain_h(a_pt) + ROAD_LIFT_M;
                    let h1 = ctx.terrain_h(b_pt) + ROAD_LIFT_M;

                    // A. Downhill battered stone retaining wall (1:8 outward batter).
                    if fill_drop > 0.75 || outward_slope > 0.38 {
                        let foot_h0 = (ctx.terrain_h(a_pt + outward * 2.0).min(h0 - 1.4)) - 1.5;
                        let foot_h1 = (ctx.terrain_h(b_pt + outward * 2.0).min(h1 - 1.4)) - 1.5;
                        let wall_h0 = (h0 - foot_h0).clamp(1.2, 12.0);
                        let wall_h1 = (h1 - foot_h1).clamp(1.2, 12.0);
                        let batter0 = (wall_h0 / 8.0).min(1.4);
                        let batter1 = (wall_h1 / 8.0).min(1.4);

                        let top_in0 = a_pt;
                        let top_in1 = b_pt;
                        let top_out0 = a_pt + outward * 0.55;
                        let top_out1 = b_pt + outward * 0.55;
                        let bot_out0 = top_out0 + outward * batter0;
                        let bot_out1 = top_out1 + outward * batter1;

                        // Outer battered masonry face (darkened base AO = 1).
                        emit_quad_oriented(
                            ctx,
                            mesh,
                            [
                                ctx.point(bot_out0, h0 - wall_h0),
                                ctx.point(bot_out1, h1 - wall_h1),
                                ctx.point(top_out1, h1),
                                ctx.point(top_out0, h0),
                            ],
                            wall_mat,
                            [1, 1, 3, 3],
                            false,
                        );
                        // Coping cap strip (0.65m x 0.16m) along top of retaining wall.
                        let cap_out0 = a_pt + outward * 0.65;
                        let cap_out1 = b_pt + outward * 0.65;
                        emit_quad_oriented(
                            ctx,
                            mesh,
                            [
                                ctx.point(top_out0, h0 - 0.02),
                                ctx.point(top_out1, h1 - 0.02),
                                ctx.point(cap_out1, h1 + 0.14),
                                ctx.point(cap_out0, h0 + 0.14),
                            ],
                            coping_mat,
                            [3, 3, 3, 3],
                            false,
                        );
                        emit_quad_up(
                            mesh,
                            [
                                ctx.point(top_in0, h0 + 0.14),
                                ctx.point(top_in1, h1 + 0.14),
                                ctx.point(cap_out1, h1 + 0.14),
                                ctx.point(cap_out0, h0 + 0.14),
                            ],
                            coping_mat,
                            [3, 3, 3, 3],
                        );
                        emitted_tris += 6;

                        // Guardrail or Alpine stone bollards on steep drop-offs.
                        if fill_drop > 1.30 || outward_slope > 0.42 {
                            let g0 = a_pt + outward * 0.30;
                            let g1 = b_pt + outward * 0.30;
                            if use_steel_guardrail {
                                // Galvanized W-beam rail (+0.72m, 0.28m tall) + post.
                                emit_beam_en(
                                    ctx,
                                    mesh,
                                    g0,
                                    h0 + 0.72,
                                    g1,
                                    h1 + 0.72,
                                    0.12,
                                    0.28,
                                    steel_rail,
                                );
                                emit_vertical_post(
                                    ctx,
                                    mesh,
                                    g0,
                                    dir,
                                    outward,
                                    0.07,
                                    0.07,
                                    h0 - 0.05,
                                    h0 + 0.86,
                                    steel_rail,
                                );
                                emitted_tris += 20;
                            } else if mountain_parapet {
                                // Alpine stone bollards (0.26x0.26x0.90m) + timber rail.
                                emit_vertical_post(
                                    ctx,
                                    mesh,
                                    g0,
                                    dir,
                                    outward,
                                    0.13,
                                    0.13,
                                    h0 - 0.05,
                                    h0 + 0.90,
                                    if seg_idx % 2 == 0 {
                                        wall_mat
                                    } else {
                                        coping_mat
                                    },
                                );
                                emit_beam_en(
                                    ctx,
                                    mesh,
                                    g0,
                                    h0 + 0.68,
                                    g1,
                                    h1 + 0.68,
                                    0.14,
                                    0.16,
                                    timber_rail,
                                );
                                emitted_tris += 20;
                            }
                        }
                    } else if (cut_rise > 1.25 || inward_slope > 0.45)
                        && matches!(
                            road.class,
                            RoadClass::Major | RoadClass::Medium | RoadClass::Minor
                        )
                    {
                        // B. Uphill cut-bank stone breast wall (1.4..3.2m tall, 1:10 batter).
                        let wall_h = ((sample_far_h - h_edge) * 0.75).clamp(1.4, 3.2);
                        let batter = wall_h / 10.0;
                        let bot0 = a_pt + outward * 0.35;
                        let bot1 = b_pt + outward * 0.35;
                        let top0 = bot0 + outward * batter;
                        let top1 = bot1 + outward * batter;
                        let cap_back0 = top0 + outward * 0.45;
                        let cap_back1 = top1 + outward * 0.45;
                        // Road-facing battered masonry face.
                        emit_quad_oriented(
                            ctx,
                            mesh,
                            [
                                ctx.point(bot1, h1 - 0.20),
                                ctx.point(bot0, h0 - 0.20),
                                ctx.point(top0, h0 + wall_h),
                                ctx.point(top1, h1 + wall_h),
                            ],
                            wall_mat,
                            [1, 1, 3, 3],
                            false,
                        );
                        // Stone coping top into hillside.
                        emit_quad_up(
                            mesh,
                            [
                                ctx.point(top0, h0 + wall_h),
                                ctx.point(top1, h1 + wall_h),
                                ctx.point(cap_back1, h1 + wall_h),
                                ctx.point(cap_back0, h0 + wall_h),
                            ],
                            coping_mat,
                            [3, 3, 3, 3],
                        );
                        emitted_tris += 4;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Full Ballasted Railways: Ballast, Sleepers, Extruded Rails & Catenary
// ---------------------------------------------------------------------------

fn emit_ballasted_railways(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let mut emitted_tris = 0usize;
    let ballast_mat = SurfaceAppearance {
        material: material::GRAVEL_PATH,
        tint: [112, 110, 106],
    };
    let rail_mat = SurfaceAppearance {
        material: material::STEEL,
        tint: [168, 174, 178],
    };
    let mast_mat = SurfaceAppearance {
        material: material::STEEL,
        tint: [94, 100, 106],
    };
    let urban_corridor = matches!(
        ctx.settlement,
        SettlementClass::City | SettlementClass::Town
    );
    let sleeper_mat = if urban_corridor {
        SurfaceAppearance {
            material: material::CONCRETE_PATH,
            tint: [156, 155, 150],
        }
    } else {
        SurfaceAppearance {
            material: material::TIMBER_WALL,
            tint: [76, 62, 50],
        }
    };

    let seg_step_m = if ctx.level <= 16 { 8.0 } else { 4.0 };
    let seg_step_merc = seg_step_m / ctx.metric_scale;
    let sleeper_step_merc = 0.68 / ctx.metric_scale;
    let mast_step_merc = 48.0 / ctx.metric_scale;

    for (road_idx, road) in ctx.pack.roads.iter().enumerate() {
        if emitted_tris >= MAX_RAIL_TRIS {
            break;
        }
        if road.is_bridge || road.class != RoadClass::Rail || road.pts.len() < 2 {
            continue;
        }
        for pair in road.pts.windows(2) {
            if emitted_tris >= MAX_RAIL_TRIS {
                break;
            }
            let a = DVec2::from_array(pair[0].map(f64::from));
            let b = DVec2::from_array(pair[1].map(f64::from));
            let seg_len = a.distance(b);
            if !seg_len.is_finite() || seg_len < 1.0 {
                continue;
            }
            let ma = mercator(a, ctx.origin);
            let mb = mercator(b, ctx.origin);
            let Some(interval) = clipped_interval(ctx.to_cols(a), ctx.to_cols(b), 1.5) else {
                continue;
            };
            let dir = (b - a) / seg_len;
            let right = DVec2::new(dir.y, -dir.x);

            // A. Ballast prism + extruded twin steel rails + overhead wire (`L >= 15`).
            for (m0, m1) in mercator_segments(ma, mb, seg_step_merc, interval) {
                if emitted_tris + 26 > MAX_RAIL_TRIS {
                    return;
                }
                let p0 = from_mercator(m0, ctx.origin);
                let p1 = from_mercator(m1, ctx.origin);
                let mid = (p0 + p1) * 0.5;
                if !ctx.in_cell(ctx.to_cols(mid))
                    || ctx.inside_water(mid, 0.3)
                    || ctx.inside_building(mid, 0.2)
                    || ctx.inside_exclusion(mid)
                    // Keep flush steel rails only inside at-grade road crossings!
                    || ctx.inside_other_road(mid, Some(road_idx), 0.6)
                {
                    continue;
                }
                let h0 = ctx.terrain_h(p0);
                let h1 = ctx.terrain_h(p1);
                let top0 = h0 + 0.32;
                let top1 = h1 + 0.32;
                let bot0 = h0 - 0.25;
                let bot1 = h1 - 0.25;

                // Trapezoidal ballast bed: 2.6m top (±1.3m), 3.9m base (±1.95m).
                let bl0 = ctx.point(p0 - right * 1.95, bot0);
                let bl1 = ctx.point(p1 - right * 1.95, bot1);
                let tl0 = ctx.point(p0 - right * 1.30, top0);
                let tl1 = ctx.point(p1 - right * 1.30, top1);
                let tr0 = ctx.point(p0 + right * 1.30, top0);
                let tr1 = ctx.point(p1 + right * 1.30, top1);
                let br0 = ctx.point(p0 + right * 1.95, bot0);
                let br1 = ctx.point(p1 + right * 1.95, bot1);
                // Top bed (ao = 3) + left/right darkened crushed-stone slopes (ao = 1 at toe).
                emit_quad_up(mesh, [tl0, tl1, tr1, tr0], ballast_mat, [3, 3, 3, 3]);
                emit_quad_up(mesh, [bl0, bl1, tl1, tl0], ballast_mat, [1, 1, 3, 3]);
                emit_quad_up(mesh, [tr0, tr1, br1, br0], ballast_mat, [3, 3, 1, 1]);
                emitted_tris += 6;

                // Extruded twin steel rails (0.11m wide x 0.16m tall at ±0.7175m gauge).
                for side in [-RAIL_OFFSET_M, RAIL_OFFSET_M] {
                    let r0 = p0 + right * side;
                    let r1 = p1 + right * side;
                    emit_beam_en(
                        ctx,
                        mesh,
                        r0,
                        top0 + 0.14,
                        r1,
                        top1 + 0.14,
                        0.11,
                        0.16,
                        rail_mat,
                    );
                    emitted_tris += 8;
                }

                // Thin overhead catenary contact wire at L >= 17.
                if ctx.level >= SLEEPER_MIN_LEVEL && emitted_tris + 8 <= MAX_RAIL_TRIS {
                    emit_beam_en(
                        ctx,
                        mesh,
                        p0,
                        top0 + 5.50,
                        p1,
                        top1 + 5.50,
                        0.05,
                        0.05,
                        mast_mat,
                    );
                    emitted_tris += 8;
                }
            }

            // B. Mercator-anchored sleepers / crossties (0.68m spacing, L >= 18).
            // Single raised 1-quad (2-tri) tie cuts sleeper geometry by 80%.
            if ctx.level >= SLEEPER_MIN_LEVEL {
                for (_, slot) in mercator_stations(ma, mb, sleeper_step_merc, interval, 0.0) {
                    if emitted_tris + 2 > MAX_RAIL_TRIS {
                        break;
                    }
                    let en = from_mercator(slot, ctx.origin);
                    if !ctx.in_cell(ctx.to_cols(en))
                        || ctx.inside_water(en, 0.3)
                        || ctx.inside_building(en, 0.2)
                        || ctx.inside_exclusion(en)
                        || ctx.inside_other_road(en, Some(road_idx), 0.6)
                    {
                        continue;
                    }
                    let tie_y = ctx.terrain_h(en) + 0.40;
                    let hu = dir * 0.11;
                    let hv = right * 1.225;
                    emit_quad_up(
                        mesh,
                        [
                            ctx.point(en - hu - hv, tie_y),
                            ctx.point(en + hu - hv, tie_y),
                            ctx.point(en + hu + hv, tie_y),
                            ctx.point(en - hu + hv, tie_y),
                        ],
                        sleeper_mat,
                        [3, 3, 3, 3],
                    );
                    emitted_tris += 2;
                }
            }

            // C. Overhead catenary H-beam steel masts every 48m (L >= 16).
            if ctx.level >= ENGINEERING_MIN_LEVEL {
                for (_, slot) in mercator_stations(ma, mb, mast_step_merc, interval, 0.25) {
                    if emitted_tris + 32 > MAX_RAIL_TRIS {
                        break;
                    }
                    let track_en = from_mercator(slot, ctx.origin);
                    let mast_en = track_en + right * 2.3;
                    if !ctx.in_cell(ctx.to_cols(mast_en))
                        || ctx.inside_water(mast_en, 0.4)
                        || ctx.inside_building(mast_en, 0.5)
                        || ctx.inside_exclusion(mast_en)
                        || ctx.inside_other_road(mast_en, Some(road_idx), 0.5)
                    {
                        continue;
                    }
                    let base_y = ctx.terrain_h(mast_en) - 0.20;
                    let track_y = ctx.terrain_h(track_en) + 0.32;
                    // 6.8m tall H-beam steel mast (0.22m x 0.22m).
                    emit_vertical_post(
                        ctx,
                        mesh,
                        mast_en,
                        dir,
                        right,
                        0.11,
                        0.11,
                        base_y,
                        track_y + 6.80,
                        mast_mat,
                    );
                    // 2.6m cantilevered registration arm at +5.6m reaching across track.
                    let arm_end = mast_en - right * 2.6;
                    emit_beam_en(
                        ctx,
                        mesh,
                        mast_en,
                        track_y + 5.60,
                        arm_end,
                        track_y + 5.60,
                        0.10,
                        0.12,
                        mast_mat,
                    );
                    // Diagonal steady brace from +6.55m mast down to +5.60m arm.
                    let brace_end = mast_en - right * 2.2;
                    emit_beam_en(
                        ctx,
                        mesh,
                        mast_en,
                        track_y + 6.55,
                        brace_end,
                        track_y + 5.60,
                        0.08,
                        0.08,
                        mast_mat,
                    );
                    emitted_tris += 28;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry & Mercator Helpers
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
        out.push((ma + dir * (a_s - base_proj), ma + dir * (b_s - base_proj)));
    }
    out
}

fn mercator_dashes(
    ma: DVec2,
    mb: DVec2,
    period: f64,
    duty: f64,
    interval: (f64, f64),
) -> Vec<(DVec2, DVec2)> {
    let delta = mb - ma;
    let len = delta.length();
    if len < 1.0e-6 || period <= 1.0e-6 {
        return Vec::new();
    }
    let mut dir = delta / len;
    if dir.x < 0.0 || (dir.x == 0.0 && dir.y < 0.0) {
        dir = -dir;
    }
    let s0 = (ma + delta * interval.0).dot(dir);
    let s1 = (ma + delta * interval.1).dot(dir);
    let (s_lo, s_hi) = (s0.min(s1), s0.max(s1));
    let k0 = (s_lo / period).floor() as i64;
    let k1 = (s_hi / period).ceil() as i64;
    let base_proj = ma.dot(dir);
    let mut out = Vec::new();
    for k in k0..k1.min(k0 + 192) {
        let dash_a = (k as f64 * period).max(s_lo);
        let dash_b = ((k as f64 + duty) * period).min(s_hi);
        if dash_b - dash_a < period * 0.06 {
            continue;
        }
        out.push((
            ma + dir * (dash_a - base_proj),
            ma + dir * (dash_b - base_proj),
        ));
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
    (k0..=k1.min(k0 + 512))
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

fn segment_intersection_or_near(
    a0: DVec2,
    a1: DVec2,
    b0: DVec2,
    b1: DVec2,
    tol: f64,
) -> Option<DVec2> {
    let r = a1 - a0;
    let s = b1 - b0;
    let denom = r.perp_dot(s);
    if denom.abs() > 1.0e-6 {
        let t = (b0 - a0).perp_dot(s) / denom;
        let u = (b0 - a0).perp_dot(r) / denom;
        if (-0.05..=1.05).contains(&t) && (-0.05..=1.05).contains(&u) {
            return Some(a0 + r * t.clamp(0.0, 1.0));
        }
    }
    let tol2 = tol * tol;
    for pt in [a0, a1] {
        if segment_distance_sq(pt, b0, b1) <= tol2 {
            return Some(pt);
        }
    }
    for pt in [b0, b1] {
        if segment_distance_sq(pt, a0, a1) <= tol2 {
            return Some(pt);
        }
    }
    None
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

fn point_in_triangle_2d(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let d1 = (b - a).perp_dot(p - a);
    let d2 = (c - b).perp_dot(p - b);
    let d3 = (a - c).perp_dot(p - c);
    let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(has_neg && has_pos)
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

fn emit_triangle_ao(
    mesh: &mut MeshBuffers,
    pts: [DVec3; 3],
    appearance: SurfaceAppearance,
    aos: [u32; 3],
    top_face: bool,
) {
    let n = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
    let len = n.length();
    if !len.is_finite() || len < 1.0e-8 {
        return;
    }
    let normal = (n / len).as_vec3().to_array();
    let face_id: u32 = if top_face { 2 } else { 0 };
    let first = mesh.vertices.len() as u32;
    for i in 0..3 {
        let packed = encode_surface_normal(
            face_id | ((aos[i] & 3) << 3) | (u32::from(appearance.material) << 5),
            normal,
        );
        mesh.vertices.push(SurfaceVertex {
            pos: pts[i].to_array().map(|v| v as f32),
            face_ao: packed,
            rgba: [
                appearance.tint[0],
                appearance.tint[1],
                appearance.tint[2],
                255,
            ],
        });
    }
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

fn emit_quad_ao(
    mesh: &mut MeshBuffers,
    pts: [DVec3; 4],
    appearance: SurfaceAppearance,
    aos: [u32; 4],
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
        emit_triangle_ao(
            mesh,
            [pts[0], pts[1], pts[2]],
            appearance,
            [aos[0], aos[1], aos[2]],
            top_face,
        );
        emit_triangle_ao(
            mesh,
            [pts[0], pts[2], pts[3]],
            appearance,
            [aos[0], aos[2], aos[3]],
            top_face,
        );
        return;
    }
    let n = n0 + n1;
    let len = n.length();
    if !len.is_finite() || len < 1.0e-8 {
        return;
    }
    let normal = (n / len).as_vec3().to_array();
    let face_id: u32 = if top_face { 2 } else { 0 };
    let first = mesh.vertices.len() as u32;
    for i in 0..4 {
        let packed = encode_surface_normal(
            face_id | ((aos[i] & 3) << 3) | (u32::from(appearance.material) << 5),
            normal,
        );
        mesh.vertices.push(SurfaceVertex {
            pos: pts[i].to_array().map(|v| v as f32),
            face_ao: packed,
            rgba: [
                appearance.tint[0],
                appearance.tint[1],
                appearance.tint[2],
                255,
            ],
        });
    }
    mesh.indices
        .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
}

fn emit_quad_oriented(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    mut pts: [DVec3; 4],
    appearance: SurfaceAppearance,
    mut aos: [u32; 4],
    top_face: bool,
) {
    if ctx.flip_winding {
        pts.reverse();
        aos.reverse();
    }
    emit_quad_ao(mesh, pts, appearance, aos, top_face);
}

fn emit_quad_up(
    mesh: &mut MeshBuffers,
    pts: [DVec3; 4],
    appearance: SurfaceAppearance,
    aos: [u32; 4],
) {
    let n = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
    if n.y >= 0.0 {
        emit_quad_ao(mesh, pts, appearance, aos, true);
    } else {
        emit_quad_ao(
            mesh,
            [pts[0], pts[3], pts[2], pts[1]],
            appearance,
            [aos[0], aos[3], aos[2], aos[1]],
            true,
        );
    }
}

/// Clips a 2D `(en, cols)` polygon strictly to the cell domain `[0..=N, 0..=N]`
/// so road markings never overhang or duplicate across adjacent chunk borders.
fn clip_stripe_to_cell(poly: &[(DVec2, DVec2)]) -> Vec<(DVec2, DVec2)> {
    let n = N as f64;
    let mut cur = poly.to_vec();
    let mut next = Vec::with_capacity(8);
    // Clip planes: x >= 0, x <= N, z >= 0, z <= N.
    for plane in 0..4 {
        if cur.len() < 3 {
            return Vec::new();
        }
        next.clear();
        let eval = |c: DVec2| match plane {
            0 => c.x,
            1 => n - c.x,
            2 => c.y,
            _ => n - c.y,
        };
        let mut prev = cur[cur.len() - 1];
        let mut prev_d = eval(prev.1);
        for &v in &cur {
            let d = eval(v.1);
            let prev_in = prev_d >= 0.0;
            let cur_in = d >= 0.0;
            if prev_in != cur_in {
                let denom = prev_d - d;
                let t = if denom.abs() > 1.0e-12 {
                    (prev_d / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                next.push((prev.0.lerp(v.0, t), prev.1.lerp(v.1, t)));
            }
            if cur_in {
                next.push(v);
            }
            prev = v;
            prev_d = d;
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Subdivides a marking stripe to terrain-grid pitch (~1.2 m at L18) and clips
/// every sub-quad strictly to the cell `[0..N, 0..N]` so stripes track convex
/// road grades and never overlap across adjacent chunk seams.
fn emit_stripe_quad(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    p0: DVec2,
    p1: DVec2,
    half_side: DVec2,
    lift_m: f64,
    mat: SurfaceAppearance,
) -> usize {
    let seg_len = p0.distance(p1);
    if !seg_len.is_finite() || seg_len < 1.0e-3 {
        return 0;
    }
    let step_m = ctx.frame.sample_pitch_m().clamp(0.8, 1.5);
    let steps = ((seg_len / step_m).ceil() as usize).clamp(1, 16);
    let mut tris = 0usize;
    for s in 0..steps {
        let t0 = s as f64 / steps as f64;
        let t1 = (s + 1) as f64 / steps as f64;
        let q0 = p0.lerp(p1, t0);
        let q1 = p0.lerp(p1, t1);
        let corners_en = [
            q0 - half_side,
            q1 - half_side,
            q1 + half_side,
            q0 + half_side,
        ];
        let poly: [(DVec2, DVec2); 4] = corners_en.map(|en| (en, ctx.to_cols(en)));
        let clipped = clip_stripe_to_cell(&poly);
        if clipped.len() < 3 {
            continue;
        }
        let pts: Vec<DVec3> = clipped
            .iter()
            .map(|&(en, cols)| ctx.point(en, terrain_height(ctx.terrain, cols) + lift_m))
            .collect();
        for i in 1..(pts.len() - 1) {
            let mut tri = [pts[0], pts[i], pts[i + 1]];
            if (tri[1] - tri[0]).cross(tri[2] - tri[0]).y < 0.0 {
                tri.swap(1, 2);
            }
            emit_triangle_ao(mesh, tri, mat, [3, 3, 3], true);
            tris += 1;
        }
    }
    tris
}

#[allow(clippy::too_many_arguments)]
fn emit_vertical_post(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    u: DVec2,
    v: DVec2,
    hu: f64,
    hv: f64,
    y0: f64,
    y1: f64,
    mat: SurfaceAppearance,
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
    let mid = (b[0] + b[2] + t[0] + t[2]) * 0.25;
    for i in 0..4 {
        let j = (i + 1) % 4;
        let q = [b[i], b[j], t[j], t[i]];
        let fc = (q[0] + q[1] + q[2] + q[3]) * 0.25;
        let n = (q[1] - q[0]).cross(q[2] - q[0]);
        if n.dot(fc - mid) >= 0.0 {
            emit_quad_ao(mesh, q, mat, [2, 2, 3, 3], false);
        } else {
            emit_quad_ao(mesh, [q[0], q[3], q[2], q[1]], mat, [2, 3, 3, 2], false);
        }
    }
    emit_quad_up(mesh, [t[0], t[1], t[2], t[3]], mat, [3, 3, 3, 3]);
}

#[allow(clippy::too_many_arguments)]
fn emit_beam_en(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    a_en: DVec2,
    ay: f64,
    b_en: DVec2,
    by: f64,
    width: f64,
    height: f64,
    mat: SurfaceAppearance,
) {
    let d_en = b_en - a_en;
    let len_en = d_en.length();
    if len_en < 1.0e-5 && (by - ay).abs() < 1.0e-5 {
        return;
    }
    let side_en = if len_en > 1.0e-5 {
        DVec2::new(-d_en.y, d_en.x) / len_en
    } else {
        DVec2::X
    } * (width * 0.5);
    let hh = height * 0.5;
    let r0 = [
        ctx.point(a_en - side_en, ay - hh),
        ctx.point(a_en + side_en, ay - hh),
        ctx.point(a_en + side_en, ay + hh),
        ctx.point(a_en - side_en, ay + hh),
    ];
    let r1 = [
        ctx.point(b_en - side_en, by - hh),
        ctx.point(b_en + side_en, by - hh),
        ctx.point(b_en + side_en, by + hh),
        ctx.point(b_en - side_en, by + hh),
    ];
    let center = (r0[0] + r0[2] + r1[0] + r1[2]) * 0.25;
    for i in 0..4 {
        let j = (i + 1) % 4;
        let q = [r0[i], r1[i], r1[j], r0[j]];
        let fc = (q[0] + q[1] + q[2] + q[3]) * 0.25;
        let n = (q[1] - q[0]).cross(q[2] - q[0]);
        let top = i == 2;
        if n.dot(fc - center) >= 0.0 {
            emit_quad_ao(mesh, q, mat, [3, 3, 3, 3], top);
        } else {
            emit_quad_ao(mesh, [q[0], q[3], q[2], q[1]], mat, [3, 3, 3, 3], top);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::{
        cell::{CellId, ChunkAddr},
        ellipsoid::geodetic_to_ecef,
    };
    use vearth_data::vectors::Road;

    fn frame(level: u8, lat: f64, lon: f64) -> ChunkFrame {
        let cell = CellId::from_dir(
            geodetic_to_ecef(lat.to_radians(), lon.to_radians(), 0.0).normalize(),
            level,
        );
        ChunkFrame::of(ChunkAddr { cell, k: 0 })
    }

    fn flat_terrain(h: f32) -> TerrainSurfaceData {
        TerrainSurfaceData {
            heights_m: Box::new([h; (N + 1) * (N + 1)]),
            shading: None,
            source_columns: [u32::MAX; N],
        }
    }

    #[test]
    fn steep_mountain_road_emits_stone_retaining_wall_and_guardrail() {
        // Trollstigen / Norwegian fjord steep lateral slope (~45 deg perpendicular to road).
        let frame = frame(18, 62.456, 7.667);
        let mut heights = [100.0_f32; (N + 1) * (N + 1)];
        let (lat0, lon0) = frame.column_latlon(0.5, 0.5);
        for z in 0..=N {
            for x in 0..=N {
                let (lat, _) = frame.column_latlon(x as f64 / N as f64, z as f64 / N as f64);
                let north_m = (lat - lat0) * MEAN_RADIUS;
                // Steep mountainside dropping northward (~0.95 m/m perpendicular to E-W road).
                heights[z * (N + 1) + x] = (400.0 - north_m * 0.95) as f32;
            }
        }
        let _ = lon0;
        let terrain = TerrainSurfaceData {
            heights_m: Box::new(heights),
            shading: None,
            source_columns: [u32::MAX; N],
        };
        let mut pack = FeaturePack::empty();
        pack.roads.push(Road {
            profile: Default::default(),
            pts: vec![[-120.0, 0.0], [120.0, 0.0]],
            class: RoadClass::Major,
            is_bridge: false,
        });
        let mesh = build(&frame, &pack, &terrain, &[], &[]);
        assert!(!mesh.indices.is_empty());
        assert!(
            mesh.vertices.iter().any(|v| {
                let m = ((v.face_ao >> 5) & 255) as u8;
                m == material::STONE_WALL || m == material::WEATHERED_LIMESTONE
            }),
            "steep mountain switchback must emit stone retaining wall"
        );
        assert!(
            mesh.vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(material::STEEL)),
            "steep Major mountain road must emit steel guardrail"
        );
        // Minor Alpine/Nordic mountain road should emit stone bollards + timber rail.
        pack.roads[0].class = RoadClass::Minor;
        let minor_mesh = build(&frame, &pack, &terrain, &[], &[]);
        assert!(
            minor_mesh
                .vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(material::TIMBER_WALL)),
            "steep Minor Alpine/Nordic road must emit stone bollards with timber rail"
        );
    }

    #[test]
    fn ballasted_railway_emits_gravel_sleepers_steel_and_catenary_at_l18() {
        let terrain = flat_terrain(800.0);
        let mut pack = FeaturePack::empty();
        pack.roads.push(Road {
            profile: Default::default(),
            pts: vec![[-200.0, 0.0], [200.0, 0.0]],
            class: RoadClass::Rail,
            is_bridge: false,
        });
        let mesh17 = build(&frame(17, 46.59, 7.91), &pack, &terrain, &[], &[]);
        assert!(
            mesh17
                .vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(material::GRAVEL_PATH)),
            "missing crushed-stone ballast at L17"
        );
        assert!(
            mesh17
                .vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(material::STEEL)),
            "missing extruded steel rails / catenary at L17"
        );
        let mesh = build(&frame(18, 46.59, 7.91), &pack, &terrain, &[], &[]);
        let has_mat = |m: u8| {
            mesh.vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(m))
        };
        assert!(
            has_mat(material::GRAVEL_PATH),
            "missing crushed-stone ballast"
        );
        assert!(
            has_mat(material::STEEL),
            "missing extruded steel rails / catenary"
        );
        assert!(
            has_mat(material::TIMBER_WALL) || has_mat(material::CONCRETE_PATH),
            "missing sleepers / crossties at L18"
        );
    }

    #[test]
    fn asphalt_highway_emits_lane_markings_suppressed_at_intersection() {
        let frame = frame(18, 48.8566, 2.3522);
        let terrain = flat_terrain(35.0);
        let mut pack = FeaturePack::empty();
        pack.roads.push(Road {
            profile: Default::default(),
            pts: vec![[-200.0, 0.0], [200.0, 0.0]],
            class: RoadClass::Major,
            is_bridge: false,
        });
        pack.roads.push(Road {
            profile: Default::default(),
            pts: vec![[0.0, -200.0], [0.0, 200.0]],
            class: RoadClass::Medium,
            is_bridge: false,
        });
        let mesh = build(&frame, &pack, &terrain, &[], &[]);
        assert!(
            mesh.vertices
                .iter()
                .any(|v| ((v.face_ao >> 5) & 255) == u32::from(material::CONCRETE_PATH)),
            "asphalt Major/Medium roads should emit painted lane markings"
        );
        // Verify no paint vertex lies inside the intersection box center (< 5.0m from origin).
        let (lat, lon) = frame.column_latlon(0.5, 0.5);
        let proj = GridProj::of(&frame, lat, lon);
        let c = proj.to_cols([0.0, 0.0]);
        for v in &mesh.vertices {
            if ((v.face_ao >> 5) & 255) == u32::from(material::CONCRETE_PATH) {
                let dx_m = (f64::from(v.pos[0]) - f64::from(c[0])) * proj.step_m;
                let dz_m = (f64::from(v.pos[2]) - f64::from(c[1])) * proj.step_m;
                assert!(
                    dx_m.hypot(dz_m) > 4.0,
                    "lane marking leaked into intersection center at ({dx_m:.2}, {dz_m:.2})"
                );
            }
        }
    }
}

use super::{
    FeaturePack, GroundKind, SurfaceLayer, point_in_rings, point_segment_distance_squared,
    source_surface_with,
};
use crate::built_surface::SpatialAabbGrid;
use glam::DVec3;
use std::cell::OnceCell;
use vearth_data::{protomaps_semantics::LandcoverKind, vectors::Rings};

/// Maximum signed-distance search radius (metres) for biome ecotones.
pub(crate) const ECOTONE_MAX_RADIUS_M: f32 = 36.0;
/// Hard-edge cultural/water exclusion distance (metres): never warp or feather
/// across paved, farmland, farmyard, rail, airport, water, building, or road edges.
pub(crate) const HARD_EDGE_LOCK_M: f32 = 3.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct EcotoneSample {
    /// Warped signed distance to mapped Forest/RegionalForest (+ inside, - outside), metres.
    pub s_forest: f32,
    /// Warped signed distance to mapped Scrub/RegionalScrub (+ inside, - outside), metres.
    pub s_scrub: f32,
    /// Warped signed distance to mapped Sand (+ inside, - outside), metres.
    pub s_sand: f32,
    /// Warped signed distance to mapped Urban/RegionalUrban (+ inside, - outside), metres.
    pub s_urban: f32,
    /// True when within [`HARD_EDGE_LOCK_M`] of a cultural or water boundary.
    pub hard_edge_locked: bool,
}

impl Default for EcotoneSample {
    fn default() -> Self {
        Self {
            s_forest: -ECOTONE_MAX_RADIUS_M,
            s_scrub: -ECOTONE_MAX_RADIUS_M,
            s_sand: -ECOTONE_MAX_RADIUS_M,
            s_urban: -ECOTONE_MAX_RADIUS_M,
            hard_edge_locked: false,
        }
    }
}

#[inline]
fn ecotone_hash3(i: i32, j: i32, k: i32, salt: u32) -> f32 {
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
fn ecotone_noise_ecef(ecef_pos: DVec3, cell_m: f32, salt: u32) -> f32 {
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
    let c = |dx, dy, dz| ecotone_hash3(ix + dx, iy + dy, iz + dz, salt);
    let x00 = c(0, 0, 0) + (c(1, 0, 0) - c(0, 0, 0)) * ux;
    let x10 = c(0, 1, 0) + (c(1, 1, 0) - c(0, 1, 0)) * ux;
    let x01 = c(0, 0, 1) + (c(1, 0, 1) - c(0, 0, 1)) * ux;
    let x11 = c(0, 1, 1) + (c(1, 1, 1) - c(0, 1, 1)) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

#[inline]
fn rings_within_radius(point: [f32; 2], rings: &Rings, radius: f32) -> bool {
    if point_in_rings(point, rings) {
        return true;
    }
    let r2 = radius * radius;
    for ring in rings {
        if ring.len() < 2 {
            continue;
        }
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            if point_segment_distance_squared(point, a, b) <= r2 {
                return true;
            }
        }
    }
    false
}

#[inline]
fn rings_aabb_f64(rings: &Rings) -> [f64; 4] {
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

struct HardEdgeIndices {
    water: SpatialAabbGrid<16>,
    buildings: SpatialAabbGrid<16>,
    road_segs: Vec<([f32; 2], [f32; 2], f32)>,
    roads: SpatialAabbGrid<16>,
    wc_segs: Vec<([f32; 2], [f32; 2], f32)>,
    watercourses: SpatialAabbGrid<16>,
}

impl HardEdgeIndices {
    fn new(pack: &FeaturePack) -> Self {
        let water_bounds: Vec<[f64; 4]> = pack
            .water
            .iter()
            .map(|w| rings_aabb_f64(&w.rings))
            .collect();
        let building_bounds: Vec<[f64; 4]> = pack
            .buildings
            .iter()
            .map(|b| rings_aabb_f64(&b.rings))
            .collect();

        let mut road_segs = Vec::new();
        let mut road_bounds = Vec::new();
        for r in &pack.roads {
            if r.pts.len() < 2 {
                continue;
            }
            let half_w = r.width_m() * 0.5;
            let hw = f64::from(half_w);
            for seg in r.pts.windows(2) {
                let a = seg[0];
                let b = seg[1];
                road_segs.push((a, b, half_w));
                road_bounds.push([
                    f64::from(a[0].min(b[0])) - hw,
                    f64::from(a[1].min(b[1])) - hw,
                    f64::from(a[0].max(b[0])) + hw,
                    f64::from(a[1].max(b[1])) + hw,
                ]);
            }
        }

        let mut wc_segs = Vec::new();
        let mut wc_bounds = Vec::new();
        for wc in &pack.watercourses {
            let half_w = wc.width_m * 0.5;
            let hw = f64::from(half_w);
            for path in &wc.paths {
                if path.len() < 2 {
                    continue;
                }
                for seg in path.windows(2) {
                    let a = seg[0];
                    let b = seg[1];
                    wc_segs.push((a, b, half_w));
                    wc_bounds.push([
                        f64::from(a[0].min(b[0])) - hw,
                        f64::from(a[1].min(b[1])) - hw,
                        f64::from(a[0].max(b[0])) + hw,
                        f64::from(a[1].max(b[1])) + hw,
                    ]);
                }
            }
        }

        Self {
            water: SpatialAabbGrid::new(water_bounds),
            buildings: SpatialAabbGrid::new(building_bounds),
            road_segs,
            roads: SpatialAabbGrid::new(road_bounds),
            wc_segs,
            watercourses: SpatialAabbGrid::new(wc_bounds),
        }
    }
}

/// One immutable query index serves every terrain corner in the source pack.
/// Layer and feature ordering remain in `source_surface_with`. A bounds index
/// rejects unrelated polygons before their unchanged horizontal-ray tests.
pub(crate) struct SourceSurfaceQuery<'a> {
    pack: &'a FeaturePack,
    layers: [Vec<PolygonQuery<'a>>; 4],
    bounds: [PolygonBoundsIndex; 4],
    hard_edges: OnceCell<HardEdgeIndices>,
}

impl<'a> SourceSurfaceQuery<'a> {
    pub(crate) fn new(pack: &'a FeaturePack) -> Self {
        let layers: [Vec<PolygonQuery<'a>>; 4] = [
            pack.regional_landcover
                .iter()
                .map(|region| PolygonQuery::new(&region.rings))
                .collect(),
            pack.forest.iter().map(PolygonQuery::new).collect(),
            pack.ground
                .iter()
                .map(|(_, rings)| PolygonQuery::new(rings))
                .collect(),
            pack.flora
                .iter()
                .map(|region| PolygonQuery::new(&region.rings))
                .collect(),
        ];
        let bounds = std::array::from_fn(|layer| PolygonBoundsIndex::new(&layers[layer]));
        Self {
            pack,
            layers,
            bounds,
            hard_edges: OnceCell::new(),
        }
    }

    pub(crate) fn pack(&self) -> &'a FeaturePack {
        self.pack
    }

    pub(crate) fn at(&self, point: [f32; 2]) -> (Option<GroundKind>, bool) {
        let candidates = point.into_iter().all(f32::is_finite).then(|| {
            std::array::from_fn(|layer| self.bounds[layer].candidates(point, &self.layers[layer]))
        });
        source_surface_with(self.pack, candidates.as_ref(), |layer, index, _| {
            let layer = match layer {
                SurfaceLayer::Regional => 0,
                SurfaceLayer::Forest => 1,
                SurfaceLayer::Ground => 2,
                SurfaceLayer::Flora => 3,
            };
            self.layers[layer][index].contains(point)
        })
    }

    /// Independent mapped forest evidence survives broad developed-land fills.
    /// The boolean returned by `at` is cultivation, not forest coverage.
    pub(crate) fn contains_forest(&self, point: [f32; 2]) -> bool {
        point.into_iter().all(f32::is_finite)
            && self.bounds[1]
                .candidates(point, &self.layers[1])
                .into_iter()
                .any(|index| self.layers[1][index].contains(point))
    }

    /// Evaluates organic biome ecotone signed distances (warped in pure ECEF
    /// with 54 m + 19 m octaves) while enforcing exact hard edges within 3.0 m
    /// of Paved, Farmland, Farmyard, Railway, Airport, Runway, Water, Building,
    /// and Road boundaries.
    pub(crate) fn ecotone_at(
        &self,
        point: [f32; 2],
        ecef_pos: DVec3,
        spacing_m: f32,
    ) -> EcotoneSample {
        if !point.into_iter().all(f32::is_finite) {
            return EcotoneSample::default();
        }
        let max_r = ECOTONE_MAX_RADIUS_M;
        let lock_r = HARD_EDGE_LOCK_M;

        // 1. Check hard-edge cultural & water lock within 3.0 m.
        let mut hard_edge_locked =
            self.bounds[3].any_within(point, lock_r, &self.layers[3], |id| {
                self.layers[3][id]
                    .signed_distance_bounded(point, lock_r)
                    .is_some_and(|s| s >= -lock_r)
            });
        if !hard_edge_locked {
            hard_edge_locked = self.bounds[0].any_within(point, lock_r, &self.layers[0], |id| {
                self.pack.regional_landcover[id].kind == LandcoverKind::Farmland
                    && self.layers[0][id]
                        .signed_distance_bounded(point, lock_r)
                        .is_some_and(|s| s >= -lock_r)
            });
        }
        if !hard_edge_locked {
            hard_edge_locked = self.bounds[2].any_within(point, lock_r, &self.layers[2], |id| {
                matches!(
                    self.pack.ground[id].0,
                    GroundKind::Paved
                        | GroundKind::Farmyard
                        | GroundKind::RailwayArea
                        | GroundKind::AirportArea
                        | GroundKind::RunwayArea
                ) && self.layers[2][id]
                    .signed_distance_bounded(point, lock_r)
                    .is_some_and(|s| s >= -lock_r)
            });
        }
        if !hard_edge_locked {
            let idx = self
                .hard_edges
                .get_or_init(|| HardEdgeIndices::new(self.pack));
            let px = f64::from(point[0]);
            let py = f64::from(point[1]);
            let lock_r64 = f64::from(lock_r);
            hard_edge_locked = idx.water.any_within(px, py, lock_r64, |id| {
                rings_within_radius(point, &self.pack.water[id].rings, lock_r)
            }) || idx.buildings.any_within(px, py, lock_r64, |id| {
                rings_within_radius(point, &self.pack.buildings[id].rings, lock_r)
            }) || idx.roads.any_within(px, py, lock_r64, |seg_id| {
                let (a, b, half_w) = idx.road_segs[seg_id];
                let r = half_w + lock_r;
                point_segment_distance_squared(point, a, b) <= r * r
            }) || idx.watercourses.any_within(px, py, lock_r64, |seg_id| {
                let (a, b, half_w) = idx.wc_segs[seg_id];
                let r = half_w + lock_r;
                point_segment_distance_squared(point, a, b) <= r * r
            });
        }

        // 2. Gather bounded signed distances for organic cover classes.
        let mut s_forest = -max_r;
        let mut s_scrub = -max_r;
        let mut s_sand = -max_r;
        let mut s_urban = -max_r;

        self.bounds[1].for_each_within(point, max_r, &self.layers[1], |id| {
            if let Some(sd) = self.layers[1][id].signed_distance_bounded(point, max_r) {
                s_forest = s_forest.max(sd);
            }
        });
        self.bounds[2].for_each_within(point, max_r, &self.layers[2], |id| {
            match self.pack.ground[id].0 {
                GroundKind::Forest => {
                    if let Some(sd) = self.layers[2][id].signed_distance_bounded(point, max_r) {
                        s_forest = s_forest.max(sd);
                    }
                }
                GroundKind::Scrub => {
                    if let Some(sd) = self.layers[2][id].signed_distance_bounded(point, max_r) {
                        s_scrub = s_scrub.max(sd);
                    }
                }
                GroundKind::Sand => {
                    if let Some(sd) = self.layers[2][id].signed_distance_bounded(point, max_r) {
                        s_sand = s_sand.max(sd);
                    }
                }
                GroundKind::Urban => {
                    if let Some(sd) = self.layers[2][id].signed_distance_bounded(point, max_r) {
                        s_urban = s_urban.max(sd);
                    }
                }
                _ => {}
            }
        });
        if self.pack.regional_landcover_mode
            == super::RegionalLandcoverMode::SelectiveRegionalTerrain
        {
            self.bounds[0].for_each_within(point, max_r, &self.layers[0], |id| {
                match self.pack.regional_landcover[id].kind {
                    LandcoverKind::Forest => {
                        if let Some(sd) = self.layers[0][id].signed_distance_bounded(point, max_r) {
                            s_forest = s_forest.max(sd);
                        }
                    }
                    LandcoverKind::Scrub => {
                        if let Some(sd) = self.layers[0][id].signed_distance_bounded(point, max_r) {
                            s_scrub = s_scrub.max(sd);
                        }
                    }
                    LandcoverKind::UrbanArea => {
                        if let Some(sd) = self.layers[0][id].signed_distance_bounded(point, max_r) {
                            s_urban = s_urban.max(sd);
                        }
                    }
                    _ => {}
                }
            });
        }

        if hard_edge_locked {
            return EcotoneSample {
                s_forest,
                s_scrub,
                s_sand,
                s_urban,
                hard_edge_locked: true,
            };
        }

        // Pure-ECEF 2-octave domain warp (54 m + 19 m) breaks straight vector
        // polygon seams into natural meandering organic ecotones.
        let lod_t = ((spacing_m - 14.0) / (42.0 - 14.0)).clamp(0.0, 1.0);
        let warp_lod = 1.0 - lod_t * lod_t * (3.0 - 2.0 * lod_t);
        let warp_m = (ecotone_noise_ecef(ecef_pos, 54.0, 0xec01_0001) * 7.5
            + ecotone_noise_ecef(ecef_pos, 19.0, 0xec01_0002) * 3.0)
            * warp_lod;
        let apply_warp = |s: f32, scale: f32| -> f32 {
            if s <= -max_r + 1e-3 || s >= max_r - 1e-3 {
                s
            } else {
                let edge_fade = (1.0 - (s.abs() / max_r)).clamp(0.0, 1.0);
                let fade = edge_fade * edge_fade * (3.0 - 2.0 * edge_fade);
                (s + warp_m * scale * fade).clamp(-max_r, max_r)
            }
        };

        EcotoneSample {
            s_forest: apply_warp(s_forest, 1.0),
            s_scrub: apply_warp(s_scrub, 1.0),
            s_sand: apply_warp(s_sand, 0.45),
            s_urban: apply_warp(s_urban, 0.75),
            hard_edge_locked: false,
        }
    }
}

struct PolygonBoundsNode {
    bounds: [f32; 4],
    range: std::ops::Range<usize>,
    children: Option<[usize; 2]>,
}

/// Storage grows linearly with source polygons, including very broad regions.
/// Polygons whose existing ray query cannot reject by finite bounds bypass it.
struct PolygonBoundsIndex {
    nodes: Vec<PolygonBoundsNode>,
    indices: Vec<usize>,
    fallback: Vec<usize>,
}

fn bounds_contain(bounds: [f32; 4], point: [f32; 2]) -> bool {
    point[0] >= bounds[0] && point[1] >= bounds[1] && point[0] <= bounds[2] && point[1] <= bounds[3]
}

fn bounds_within(bounds: [f32; 4], point: [f32; 2], radius: f32) -> bool {
    point[0] >= bounds[0] - radius
        && point[1] >= bounds[1] - radius
        && point[0] <= bounds[2] + radius
        && point[1] <= bounds[3] + radius
}

impl PolygonBoundsIndex {
    fn new(polygons: &[PolygonQuery<'_>]) -> Self {
        let mut index = Self {
            nodes: Vec::new(),
            indices: Vec::new(),
            fallback: Vec::new(),
        };
        for (id, polygon) in polygons.iter().enumerate() {
            if !polygon.buckets.is_empty() && polygon.bounds.into_iter().all(f32::is_finite) {
                index.indices.push(id);
            } else {
                index.fallback.push(id);
            }
        }
        if !index.indices.is_empty() {
            Self::build(polygons, &mut index.indices, 0, &mut index.nodes);
        }
        index
    }

    fn build(
        polygons: &[PolygonQuery<'_>],
        indices: &mut [usize],
        first: usize,
        nodes: &mut Vec<PolygonBoundsNode>,
    ) -> usize {
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for &id in indices.iter() {
            let other = polygons[id].bounds;
            bounds[0] = bounds[0].min(other[0]);
            bounds[1] = bounds[1].min(other[1]);
            bounds[2] = bounds[2].max(other[2]);
            bounds[3] = bounds[3].max(other[3]);
        }
        let node = nodes.len();
        nodes.push(PolygonBoundsNode {
            bounds,
            range: first..first + indices.len(),
            children: None,
        });
        if indices.len() > 8 {
            let axis = usize::from(
                f64::from(bounds[3]) - f64::from(bounds[1])
                    > f64::from(bounds[2]) - f64::from(bounds[0]),
            );
            let middle = indices.len() / 2;
            let center = |id: usize| {
                let b = polygons[id].bounds;
                f64::from(b[axis]) + f64::from(b[axis + 2])
            };
            indices.select_nth_unstable_by(middle, |&a, &b| {
                center(a).total_cmp(&center(b)).then(a.cmp(&b))
            });
            let (left, right) = indices.split_at_mut(middle);
            let children = [
                Self::build(polygons, left, first, nodes),
                Self::build(polygons, right, first + middle, nodes),
            ];
            nodes[node].children = Some(children);
        }
        node
    }

    fn candidates(&self, point: [f32; 2], polygons: &[PolygonQuery<'_>]) -> Vec<usize> {
        let mut candidates = self.fallback.clone();
        if !self.nodes.is_empty() {
            self.visit(0, point, polygons, &mut candidates);
        }
        // Traversal order is spatial; source ordinals alone control precedence.
        candidates.sort_unstable();
        candidates
    }

    fn any_within(
        &self,
        point: [f32; 2],
        radius: f32,
        polygons: &[PolygonQuery<'_>],
        mut pred: impl FnMut(usize) -> bool,
    ) -> bool {
        if self.fallback.iter().any(|&id| pred(id)) {
            return true;
        }
        !self.nodes.is_empty() && self.visit_any_within(0, point, radius, polygons, &mut pred)
    }

    fn visit_any_within(
        &self,
        node: usize,
        point: [f32; 2],
        radius: f32,
        polygons: &[PolygonQuery<'_>],
        pred: &mut impl FnMut(usize) -> bool,
    ) -> bool {
        let node = &self.nodes[node];
        if !bounds_within(node.bounds, point, radius) {
            return false;
        }
        if let Some(children) = node.children {
            for child in children {
                if self.visit_any_within(child, point, radius, polygons, pred) {
                    return true;
                }
            }
            false
        } else {
            self.indices[node.range.clone()]
                .iter()
                .copied()
                .any(|id| bounds_within(polygons[id].bounds, point, radius) && pred(id))
        }
    }

    fn for_each_within(
        &self,
        point: [f32; 2],
        radius: f32,
        polygons: &[PolygonQuery<'_>],
        mut visit: impl FnMut(usize),
    ) {
        for &id in &self.fallback {
            visit(id);
        }
        if !self.nodes.is_empty() {
            self.visit_for_each_within(0, point, radius, polygons, &mut visit);
        }
    }

    fn visit_for_each_within(
        &self,
        node: usize,
        point: [f32; 2],
        radius: f32,
        polygons: &[PolygonQuery<'_>],
        visit: &mut impl FnMut(usize),
    ) {
        let node = &self.nodes[node];
        if !bounds_within(node.bounds, point, radius) {
            return;
        }
        if let Some(children) = node.children {
            for child in children {
                self.visit_for_each_within(child, point, radius, polygons, visit);
            }
        } else {
            for &id in &self.indices[node.range.clone()] {
                if bounds_within(polygons[id].bounds, point, radius) {
                    visit(id);
                }
            }
        }
    }

    fn visit(
        &self,
        node: usize,
        point: [f32; 2],
        polygons: &[PolygonQuery<'_>],
        candidates: &mut Vec<usize>,
    ) {
        let node = &self.nodes[node];
        if !bounds_contain(node.bounds, point) {
            return;
        }
        if let Some(children) = node.children {
            for child in children {
                self.visit(child, point, polygons, candidates);
            }
        } else {
            candidates.extend(
                self.indices[node.range.clone()]
                    .iter()
                    .copied()
                    .filter(|&id| bounds_contain(polygons[id].bounds, point)),
            );
        }
    }
}

struct PolygonQuery<'a> {
    rings: &'a Rings,
    bounds: [f32; 4],
    edges: Vec<[[f32; 2]; 2]>,
    buckets: Vec<Vec<usize>>,
}

impl<'a> PolygonQuery<'a> {
    fn new(rings: &'a Rings) -> Self {
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut edges = Vec::new();
        let mut finite = true;
        for ring in rings {
            for index in 0..ring.len() {
                let a = ring[index];
                let b = ring[(index + 1) % ring.len()];
                finite &= a.into_iter().all(f32::is_finite);
                bounds[0] = bounds[0].min(a[0]);
                bounds[1] = bounds[1].min(a[1]);
                bounds[2] = bounds[2].max(a[0]);
                bounds[3] = bounds[3].max(a[1]);
                if a[1] != b[1] {
                    // The ray test interpolates in f32. Its rounded endpoint
                    // can extend beyond b.x after cancellation, so bound that
                    // arithmetic too rather than only the source vertices.
                    let end_x = a[0] + (b[0] - a[0]);
                    bounds[0] = bounds[0].min(end_x);
                    bounds[2] = bounds[2].max(end_x);
                    edges.push([a, b]);
                }
            }
        }
        let mut query = Self {
            rings,
            bounds,
            edges,
            buckets: Vec::new(),
        };
        let extent = f64::from(bounds[3]) - f64::from(bounds[1]);
        if finite && extent.is_finite() && extent > 0.0 {
            query.buckets = vec![Vec::new(); (query.edges.len() / 8).clamp(1, 32)];
            for (index, [a, b]) in query.edges.iter().enumerate() {
                // Include a bucket on either side of each endpoint. Boundary
                // rounding can add candidates, never remove a crossing edge.
                let first = query.bucket(a[1].min(b[1])).saturating_sub(1);
                let last = (query.bucket(a[1].max(b[1])) + 1).min(query.buckets.len() - 1);
                for bucket in &mut query.buckets[first..=last] {
                    bucket.push(index);
                }
            }
        }
        query
    }

    fn bucket(&self, y: f32) -> usize {
        let relative = (f64::from(y) - f64::from(self.bounds[1]))
            / (f64::from(self.bounds[3]) - f64::from(self.bounds[1]));
        ((relative * self.buckets.len() as f64) as usize).min(self.buckets.len() - 1)
    }

    fn contains(&self, point: [f32; 2]) -> bool {
        if self.buckets.is_empty() || !point.into_iter().all(f32::is_finite) {
            return point_in_rings(point, self.rings);
        }
        if point[0] < self.bounds[0]
            || point[1] < self.bounds[1]
            || point[0] > self.bounds[2]
            || point[1] > self.bounds[3]
        {
            return false;
        }
        let mut inside = false;
        for &index in &self.buckets[self.bucket(point[1])] {
            let [a, b] = self.edges[index];
            if (a[1] > point[1]) != (b[1] > point[1]) {
                let t = (point[1] - a[1]) / (b[1] - a[1]);
                if point[0] < a[0] + t * (b[0] - a[0]) {
                    inside = !inside;
                }
            }
        }
        inside
    }

    /// Bounded signed distance to this polygon (`+d` inside, `-d` outside),
    /// returning `None` when strictly farther than `max_r` outside.
    fn signed_distance_bounded(&self, point: [f32; 2], max_r: f32) -> Option<f32> {
        if !point.into_iter().all(f32::is_finite) {
            return None;
        }
        if !self.buckets.is_empty()
            && self.bounds.into_iter().all(f32::is_finite)
            && !bounds_within(self.bounds, point, max_r)
        {
            return None;
        }
        let max_r2 = max_r * max_r;
        let mut min_d2 = f32::INFINITY;
        for ring in self.rings {
            if ring.len() < 2 {
                continue;
            }
            for i in 0..ring.len() {
                let a = ring[i];
                let b = ring[(i + 1) % ring.len()];
                if !(a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite()) {
                    continue;
                }
                let d2 = point_segment_distance_squared(point, a, b);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
        let inside = self.contains(point);
        if min_d2 > max_r2 {
            return inside.then_some(max_r);
        }
        let dist = min_d2.sqrt();
        Some(if inside { dist } else { -dist })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{RegionalLandcoverMode, tree_source_surface};
    use super::*;
    use vearth_data::{
        protomaps_semantics::LandcoverKind,
        vectors::{FloraRegion, FloraRegionKind, RegionalLandcoverRegion},
    };

    fn square(x: f32, y: f32, size: f32) -> Rings {
        vec![vec![
            [x, y],
            [x + size, y],
            [x + size, y + size],
            [x, y + size],
        ]]
    }

    #[test]
    fn indexed_crossings_preserve_holes_boundaries_and_float_arithmetic() {
        let mut rings = vec![
            (0..113)
                .map(|index| {
                    let angle = index as f32 * std::f32::consts::TAU / 113.0;
                    let radius = if index % 3 == 0 { 15.0 } else { 40.0 };
                    [radius * angle.cos() + 1234.0, radius * angle.sin() - 18.0]
                })
                .collect(),
        ];
        rings.extend(square(1225.0, -24.0, 9.0));
        for rings in [
            rings,
            vec![vec![[1.0e20, -1.0], [-100.0, 1.0], [-200.0, -1.0]]],
            vec![vec![[f32::MAX, -2.0], [-f32::MAX, 2.0], [0.0, 4.0]]],
            vec![vec![[f32::NAN, 0.0], [5.0, 10.0], [-5.0, 10.0]]],
            vec![vec![], vec![[0.0, 0.0]]],
        ] {
            let query = PolygonQuery::new(&rings);
            let mut points = vec![
                [f32::NAN, 0.0],
                [f32::INFINITY, 0.0],
                [0.0, f32::NEG_INFINITY],
            ];
            for ring in &rings {
                for index in 0..ring.len() {
                    let a = ring[index];
                    let b = ring[(index + 1) % ring.len()];
                    for t in [0.0, 0.125, 0.5, 0.875, 1.0] {
                        let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                        points.extend([
                            p,
                            [p[0].next_up(), p[1]],
                            [p[0].next_down(), p[1]],
                            [p[0], p[1].next_up()],
                            [p[0], p[1].next_down()],
                        ]);
                    }
                }
            }
            for y in -200..200 {
                for x in -150..150 {
                    points.push([1234.0 + x as f32 * 0.375, -18.0 + y as f32 * 0.25]);
                }
            }
            for point in points {
                assert_eq!(
                    query.contains(point),
                    point_in_rings(point, &rings),
                    "{point:?}"
                );
            }
        }
    }

    fn layered_pack() -> FeaturePack {
        let mut pack = FeaturePack::empty();
        for index in 0..32 {
            let x = (index % 8) as f32 * 18.0;
            let y = (index / 8) as f32 * 18.0;
            pack.regional_landcover.push(RegionalLandcoverRegion {
                location_rad: None,
                rings: square(x - 10.0, y - 10.0, 42.0),
                kind: if index % 2 == 0 {
                    LandcoverKind::Farmland
                } else {
                    LandcoverKind::Forest
                },
                source_id: Some(index),
                stable_identity: index,
            });
            pack.forest.push(square(x, y, 12.0));
            for (offset, kind) in [
                GroundKind::NaturalGrass,
                GroundKind::Green,
                GroundKind::Paved,
            ]
            .into_iter()
            .enumerate()
            {
                pack.ground
                    .push((kind, square(x + offset as f32 * 3.0, y + 4.0, 8.0)));
            }
            pack.flora.push(FloraRegion {
                location_rad: None,
                rings: square(x + 5.0, y + 5.0, 14.0),
                kind: FloraRegionKind::Farmland,
                seed: index,
            });
        }
        pack
    }

    fn without_polygon_bounds(
        query: &SourceSurfaceQuery<'_>,
        point: [f32; 2],
    ) -> (Option<GroundKind>, bool) {
        source_surface_with(query.pack, None, |layer, index, _| {
            let layer = match layer {
                SurfaceLayer::Regional => 0,
                SurfaceLayer::Forest => 1,
                SurfaceLayer::Ground => 2,
                SurfaceLayer::Flora => 3,
            };
            query.layers[layer][index].contains(point)
        })
    }

    #[test]
    fn polygon_bounds_candidates_keep_numeric_fallbacks_and_source_order() {
        let mut rings: Vec<_> = (0..129)
            .map(|index| square(((index * 67) % 129) as f32 * 9.0 - 600.0, -30.0, 7.0))
            .collect();
        rings.push(vec![vec![[1.0e20, -1.0], [-100.0, 1.0], [-200.0, -1.0]]]);
        rings.push(vec![vec![[f32::MAX, -2.0], [-f32::MAX, 2.0], [0.0, 4.0]]]);
        rings.push(vec![vec![[f32::NAN, 0.0], [5.0, 10.0], [-5.0, 10.0]]]);
        rings.push(vec![vec![], vec![[0.0, 0.0]]]);
        let mut hole = square(-40.0, -40.0, 80.0);
        hole.extend(square(-10.0, -10.0, 20.0));
        rings.push(hole);
        let queries: Vec<_> = rings.iter().map(PolygonQuery::new).collect();
        let index = PolygonBoundsIndex::new(&queries);
        assert!(index.fallback.len() >= 3);
        assert!(index.nodes.len() < 2 * queries.len());
        assert_eq!(index.indices.len() + index.fallback.len(), queries.len());
        let mut points = vec![[0.0, 0.0], [-0.0, -0.0], [f32::MAX, 0.0], [-f32::MAX, 0.0]];
        for rings in &rings {
            for ring in rings {
                for &point in ring {
                    if point.into_iter().all(f32::is_finite) {
                        points.extend([
                            point,
                            [point[0].next_up(), point[1]],
                            [point[0].next_down(), point[1]],
                            [point[0], point[1].next_up()],
                            [point[0], point[1].next_down()],
                        ]);
                    }
                }
            }
        }
        for point in points
            .into_iter()
            .filter(|p| p.into_iter().all(|v| v.is_finite()))
        {
            let candidates = index.candidates(point, &queries);
            assert!(candidates.windows(2).all(|pair| pair[0] < pair[1]));
            for (id, query) in queries.iter().enumerate() {
                if query.contains(point) {
                    assert!(
                        candidates.binary_search(&id).is_ok(),
                        "omitted {id} at {point:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn polygon_candidate_queries_preserve_mixed_holes_and_layer_precedence() {
        let mut pack = layered_pack();
        for ring in &mut pack.forest {
            let origin = ring[0][0];
            ring.extend(square(origin[0] + 3.0, origin[1] + 3.0, 5.0));
        }
        pack.ground
            .push((GroundKind::Paved, square(-100.0, -100.0, 8.0)));
        pack.ground
            .push((GroundKind::Urban, square(-100.0, -100.0, 8.0)));
        pack.flora.push(FloraRegion {
            location_rad: None,
            rings: square(-100.0, -100.0, 8.0),
            kind: FloraRegionKind::Farmland,
            seed: 123,
        });
        pack.ground.push((
            GroundKind::Sand,
            vec![vec![[f32::NAN, 0.0], [5.0, 10.0], [-5.0, 10.0]]],
        ));
        for mode in [
            RegionalLandcoverMode::ExistingFarmlandOnly,
            RegionalLandcoverMode::SelectiveRegionalTerrain,
        ] {
            pack.regional_landcover_mode = mode;
            let query = SourceSurfaceQuery::new(&pack);
            assert_eq!(query.at([-96.0, -96.0]), (Some(GroundKind::Urban), false));
            let mut points = vec![
                [f32::NAN, 0.0],
                [f32::INFINITY, 0.0],
                [0.0, f32::NEG_INFINITY],
            ];
            for layer in &query.layers {
                for polygon in layer {
                    for ring in polygon.rings {
                        for &p in ring {
                            points.extend([p, [p[0].next_up(), p[1]], [p[0], p[1].next_down()]]);
                        }
                    }
                }
            }
            for point in points {
                assert_eq!(
                    query.at(point),
                    without_polygon_bounds(&query, point),
                    "{mode:?} {point:?}"
                );
                assert_eq!(
                    query.at(point),
                    tree_source_surface(&pack, point),
                    "raw {mode:?} {point:?}"
                );
            }
        }
    }

    fn scattered_pack() -> FeaturePack {
        let mut pack = FeaturePack::empty();
        for index in 0..4096 {
            let position = (index * 2081) % 4096;
            pack.ground.push((
                match index % 3 {
                    0 => GroundKind::NaturalGrass,
                    1 => GroundKind::Farmyard,
                    _ => GroundKind::Green,
                },
                square(
                    (position % 64) as f32 * 8.0,
                    (position / 64) as f32 * 8.0,
                    6.0,
                ),
            ));
        }
        pack
    }

    #[test]
    fn polygon_candidate_queries_avoid_scanning_unrelated_source_features() {
        let pack = scattered_pack();
        let query = SourceSurfaceQuery::new(&pack);
        let mut visited = 0;
        for index in 0..1024 {
            let position = (index * 41) % 4096;
            let point = [
                (position % 64) as f32 * 8.0 + 3.0,
                (position / 64) as f32 * 8.0 + 3.0,
            ];
            let candidates = query.bounds[2].candidates(point, &query.layers[2]);
            assert_eq!(candidates.len(), 1);
            visited += candidates.len();
            assert_eq!(query.at(point), without_polygon_bounds(&query, point));
        }
        assert_eq!(visited, 1024);
        assert_eq!(query.bounds[2].indices.len(), 4096);
        assert!(query.bounds[2].nodes.len() < 8192);
    }

    #[test]
    #[ignore = "bounded polygon-candidate lookup benchmark with previous indexed-ray oracle"]
    fn profile_polygon_candidate_queries() {
        let pack = scattered_pack();
        let points: Vec<_> = (0..4096)
            .map(|index| {
                let position = (index * 41) % 4096;
                [
                    (position % 64) as f32 * 8.0 + 3.0,
                    (position / 64) as f32 * 8.0 + 3.0,
                ]
            })
            .collect();
        let query = SourceSurfaceQuery::new(&pack);
        let start = vearth_platform::time::Instant::now();
        let expected: Vec<_> = points
            .iter()
            .map(|&p| without_polygon_bounds(&query, p))
            .collect();
        let reference = start.elapsed();
        let start = vearth_platform::time::Instant::now();
        let query = SourceSurfaceQuery::new(&pack);
        let actual: Vec<_> = points.iter().map(|&p| query.at(p)).collect();
        let candidate = start.elapsed();
        assert_eq!(actual, expected);
        eprintln!(
            "polygon candidate lookup: {reference:?} previous indexed-ray query, {candidate:?} including new index construction; {} source polygons and {} points",
            pack.ground.len(),
            points.len()
        );
    }

    #[test]
    fn prepared_source_queries_preserve_layer_precedence_and_cultivation() {
        let mut pack = layered_pack();
        for mode in [
            RegionalLandcoverMode::ExistingFarmlandOnly,
            RegionalLandcoverMode::SelectiveRegionalTerrain,
        ] {
            pack.regional_landcover_mode = mode;
            let query = SourceSurfaceQuery::new(&pack);
            for y in -20..190 {
                for x in -20..340 {
                    let point = [x as f32 * 0.5, y as f32 * 0.5];
                    assert_eq!(
                        query.at(point),
                        tree_source_surface(&pack, point),
                        "{mode:?} {point:?}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "bounded source-membership microbenchmark"]
    fn profile_prepared_source_queries() {
        let pack = layered_pack();
        let points: Vec<_> = (0..50_000)
            .map(|index| {
                [
                    ((index * 41) % 370) as f32 * 0.5 - 20.0,
                    ((index * 71) % 210) as f32 * 0.5 - 20.0,
                ]
            })
            .collect();
        let start = vearth_platform::time::Instant::now();
        let expected: Vec<_> = points
            .iter()
            .map(|&point| tree_source_surface(&pack, point))
            .collect();
        let reference = start.elapsed();
        let start = vearth_platform::time::Instant::now();
        let query = SourceSurfaceQuery::new(&pack);
        let actual: Vec<_> = points.iter().map(|&point| query.at(point)).collect();
        let prepared = start.elapsed();
        assert_eq!(actual, expected);
        eprintln!("source query: {reference:?} reference, {prepared:?} prepared (including index)");
    }

    #[test]
    fn signed_distance_bounded_and_ecotone_respect_hard_edges() {
        let poly = square(0.0, 0.0, 100.0);
        let q = PolygonQuery::new(&poly);
        assert_eq!(q.signed_distance_bounded([50.0, 50.0], 36.0), Some(36.0));
        assert!((q.signed_distance_bounded([10.0, 50.0], 36.0).unwrap() - 10.0).abs() < 1e-4);
        assert!((q.signed_distance_bounded([0.0, 50.0], 36.0).unwrap()).abs() < 1e-4);
        assert!((q.signed_distance_bounded([-8.0, 50.0], 36.0).unwrap() - (-8.0)).abs() < 1e-4);
        assert_eq!(q.signed_distance_bounded([-40.0, 50.0], 36.0), None);

        let mut pack = FeaturePack::empty();
        pack.forest.push(square(0.0, 0.0, 120.0));
        pack.ground
            .push((GroundKind::Paved, square(-30.0, 0.0, 30.0)));
        let query = SourceSurfaceQuery::new(&pack);
        let ecef = DVec3::new(4_100_000.0, 1_200_000.0, 4_700_000.0);

        // Near Paved boundary (within 3 m on either side): hard-edge lock disables warp.
        let locked = query.ecotone_at([1.5, 15.0], ecef, 4.0);
        assert!(locked.hard_edge_locked);
        assert!((locked.s_forest - 1.5).abs() < 1e-4);
        let locked_inside = query.ecotone_at([-1.5, 15.0], ecef, 4.0);
        assert!(locked_inside.hard_edge_locked);
        assert!((locked_inside.s_forest - (-1.5)).abs() < 1e-4);

        // Open natural forest edge (east side, far from Paved): unlocked and smoothly warped.
        let mut warped_vals = Vec::new();
        for step in 0..16 {
            let y = 20.0 + step as f32 * 5.0;
            let p_ecef = ecef + DVec3::new(0.0, step as f64 * 12.0, step as f64 * 7.0);
            let s = query.ecotone_at([120.0, y], p_ecef, 4.0);
            assert!(!s.hard_edge_locked);
            warped_vals.push(s.s_forest);
        }
        let min_w = warped_vals.iter().copied().fold(f32::INFINITY, f32::min);
        let max_w = warped_vals
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_w - min_w > 1.5,
            "natural forest edge must organically meander: {min_w}..{max_w}"
        );
    }
}

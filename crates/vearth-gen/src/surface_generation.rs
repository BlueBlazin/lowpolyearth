//! Source samples and feature geometry produce the world surfaces directly.
use super::*;
use crate::collision::{SurfaceCollision, triangles_from_mesh};
use vearth_core::mesh::MeshBuffers;

struct CoastSegment {
    a: [f32; 2],
    b: [f32; 2],
    /// Unit normal pointing from ocean into dry land.
    inland_normal: [f32; 2],
}

/// Seam-free geometric index over the ocean coastline segments intersecting a
/// cell's expanded neighbourhood, with internal MVT tile-clip edges stripped.
struct OceanCoastIndex<'a> {
    lat0: f64,
    lon0: f64,
    cos_lat0: f64,
    ocean_polys: Vec<(&'a vearth_data::vectors::Rings, [f32; 4])>,
    segments: Vec<CoastSegment>,
    seg_grid: built_surface::SpatialAabbGrid<8>,
}

#[inline]
fn en_point_seg_closest(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> (f32, [f32; 2]) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-12 {
        let d2 = (p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2);
        return (d2, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let q = [a[0] + t * dx, a[1] + t * dy];
    let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
    (d2, q)
}

#[inline]
fn en_rings_bbox(rings: &vearth_data::vectors::Rings) -> [f32; 4] {
    let mut b = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for ring in rings {
        for &p in ring {
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[1]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[1]);
        }
    }
    b
}

#[inline]
fn en_point_in_rings(p: [f32; 2], rings: &vearth_data::vectors::Rings) -> bool {
    let mut inside = false;
    for ring in rings {
        if ring.len() < 3 {
            continue;
        }
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            if (a[1] > p[1]) != (b[1] > p[1]) {
                let t = (p[1] - a[1]) / (b[1] - a[1]);
                if p[0] < a[0] + t * (b[0] - a[0]) {
                    inside = !inside;
                }
            }
        }
    }
    inside
}

#[inline]
fn en_point_rings_dist(
    p: [f32; 2],
    rings: &vearth_data::vectors::Rings,
    bbox: [f32; 4],
    max_d: f32,
) -> Option<f32> {
    if p[0] < bbox[0] - max_d
        || p[0] > bbox[2] + max_d
        || p[1] < bbox[1] - max_d
        || p[1] > bbox[3] + max_d
    {
        return None;
    }
    if en_point_in_rings(p, rings) {
        return Some(0.0);
    }
    let mut min_d2 = max_d * max_d;
    let mut found = false;
    for ring in rings {
        if ring.len() < 2 {
            continue;
        }
        for i in 0..ring.len() {
            let (d2, _) = en_point_seg_closest(p, ring[i], ring[(i + 1) % ring.len()]);
            if d2 <= min_d2 {
                min_d2 = d2;
                found = true;
            }
        }
    }
    found.then(|| min_d2.sqrt())
}

#[inline]
fn clip_segment_to_box(a: [f32; 2], b: [f32; 2], bb: [f32; 4]) -> Option<([f32; 2], [f32; 2])> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for (p, q) in [
        (-dx, a[0] - bb[0]),
        (dx, bb[2] - a[0]),
        (-dy, a[1] - bb[1]),
        (dy, bb[3] - a[1]),
    ] {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return None;
                }
                t1 = t1.min(r);
            }
        }
    }
    (t0 <= t1).then_some((
        [a[0] + t0 * dx, a[1] + t0 * dy],
        [a[0] + t1 * dx, a[1] + t1 * dy],
    ))
}

impl<'a> OceanCoastIndex<'a> {
    fn build(
        frame: &ChunkFrame,
        pack: &'a vearth_data::vectors::FeaturePack,
        elevation: &dyn ElevationSource,
        margin: usize,
        search_r: f32,
    ) -> Option<Self> {
        let mut ocean_polys = Vec::new();
        for water in &pack.water {
            if water.is_ocean() && !water.rings.is_empty() {
                let bb = en_rings_bbox(&water.rings);
                if bb[0].is_finite() && bb[0] <= bb[2] && bb[1] <= bb[3] {
                    ocean_polys.push((&water.rings, bb));
                }
            }
        }
        if ocean_polys.is_empty() {
            return None;
        }
        let (lat0, lon0) = frame.column_latlon(0.5, 0.5);
        let cos_lat0 = lat0.cos().max(1e-6);
        let en_of = |lat: f64, lon: f64| -> [f32; 2] {
            let dlon = (lon - lon0 + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            [
                (dlon * cos_lat0 * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
                ((lat - lat0) * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
            ]
        };
        let m_frac = margin as f64 / N as f64;
        let mut cell_bb = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for (fx, fz) in [
            (-m_frac, -m_frac),
            (1.0 + m_frac, -m_frac),
            (1.0 + m_frac, 1.0 + m_frac),
            (-m_frac, 1.0 + m_frac),
        ] {
            let (lat, lon) = frame.column_latlon(fx, fz);
            let p = en_of(lat, lon);
            cell_bb[0] = cell_bb[0].min(p[0]);
            cell_bb[1] = cell_bb[1].min(p[1]);
            cell_bb[2] = cell_bb[2].max(p[0]);
            cell_bb[3] = cell_bb[3].max(p[1]);
        }
        let query_bb = [
            cell_bb[0] - search_r,
            cell_bb[1] - search_r,
            cell_bb[2] + search_r,
            cell_bb[3] + search_r,
        ];
        let touches_query = ocean_polys.iter().any(|(_, bb)| {
            bb[2] >= query_bb[0]
                && bb[0] <= query_bb[2]
                && bb[3] >= query_bb[1]
                && bb[1] <= query_bb[3]
        });
        if !touches_query {
            return None;
        }
        let ocean_contains = |pt: [f32; 2]| -> bool {
            ocean_polys.iter().any(|(rings, bb)| {
                pt[0] >= bb[0]
                    && pt[0] <= bb[2]
                    && pt[1] >= bb[1]
                    && pt[1] <= bb[3]
                    && en_point_in_rings(pt, rings)
            })
        };

        let latlon_of = |en: [f32; 2]| -> (f64, f64) {
            let lat = (lat0 + f64::from(en[1]) / vearth_core::ellipsoid::MEAN_RADIUS)
                .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
            let lon = (lon0
                + f64::from(en[0]) / (vearth_core::ellipsoid::MEAN_RADIUS * cos_lat0)
                + std::f64::consts::PI)
                .rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            (lat, lon)
        };
        let is_mvt_tile_closure = |a: [f32; 2], b: [f32; 2]| -> bool {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            if len < 10.0 {
                return false;
            }
            const MERCATOR_RADIUS: f64 = 6_378_137.0;
            let to_merc = |en: [f32; 2]| -> [f64; 2] {
                let (lat, lon) = latlon_of(en);
                [
                    lon * MERCATOR_RADIUS,
                    (std::f64::consts::FRAC_PI_4 + lat * 0.5).tan().ln() * MERCATOR_RADIUS,
                ]
            };
            let ma = to_merc(a);
            let mb = to_merc(b);
            let world = std::f64::consts::TAU * MERCATOR_RADIUS;
            for axis in 0..2 {
                if (ma[axis] - mb[axis]).abs() > 0.5 {
                    continue;
                }
                for zoom in 7..=15 {
                    let tile = world / f64::from(1_u32 << zoom);
                    let offset = ((ma[axis] + world * 0.5) / tile).rem_euclid(1.0);
                    for buffer in [0.0, 8.0, 16.0, 64.0, 80.0, 128.0] {
                        let fraction = buffer / 4096.0;
                        if (offset - fraction)
                            .abs()
                            .min((offset - (1.0 - fraction)).abs())
                            * tile
                            < 0.8
                        {
                            return true;
                        }
                    }
                }
            }
            false
        };

        let mut segments = Vec::new();
        let mut seg_bounds = Vec::new();
        for &(rings, bb) in &ocean_polys {
            if bb[2] < query_bb[0]
                || bb[0] > query_bb[2]
                || bb[3] < query_bb[1]
                || bb[1] > query_bb[3]
            {
                continue;
            }
            for ring in rings {
                if ring.len() < 2 {
                    continue;
                }
                for i in 0..ring.len() {
                    let a = ring[i];
                    let b = ring[(i + 1) % ring.len()];
                    if a[0].max(b[0]) < query_bb[0]
                        || a[0].min(b[0]) > query_bb[2]
                        || a[1].max(b[1]) < query_bb[1]
                        || a[1].min(b[1]) > query_bb[3]
                    {
                        continue;
                    }
                    // Strip straight MVT source-tile clip edges in open sea:
                    // only discard a tile-aligned segment if its outer side is
                    // actually open sea in the DEM (`<= -0.35 m`), so real
                    // straight shorelines / seawalls bordering land are never
                    // dropped.
                    let tile_aligned = is_mvt_tile_closure(a, b);
                    let Some((ca, cb)) = clip_segment_to_box(a, b, query_bb) else {
                        continue;
                    };
                    let dx = cb[0] - ca[0];
                    let dy = cb[1] - ca[1];
                    let len = dx.hypot(dy);
                    if len < 1e-3 {
                        continue;
                    }
                    let perp = [-dy / len, dx / len];
                    // Subdivide long clipped segments so MVT tile-boundary edges
                    // inside the ocean union are cleanly stripped even if a tile
                    // edge crosses from open sea onto land.
                    let steps = (len / 16.0).ceil().clamp(1.0, 64.0) as usize;
                    for s in 0..steps {
                        let t0 = s as f32 / steps as f32;
                        let t1 = (s + 1) as f32 / steps as f32;
                        let sa = [ca[0] + dx * t0, ca[1] + dy * t0];
                        let sb = [ca[0] + dx * t1, ca[1] + dy * t1];
                        let mid = [0.5 * (sa[0] + sb[0]), 0.5 * (sa[1] + sb[1])];
                        let left_ocean =
                            ocean_contains([mid[0] + perp[0] * 0.4, mid[1] + perp[1] * 0.4])
                                || ocean_contains([mid[0] + perp[0] * 2.2, mid[1] + perp[1] * 2.2]);
                        let right_ocean =
                            ocean_contains([mid[0] - perp[0] * 0.4, mid[1] - perp[1] * 0.4])
                                || ocean_contains([mid[0] - perp[0] * 2.2, mid[1] - perp[1] * 2.2]);
                        if left_ocean == right_ocean {
                            continue;
                        }
                        let inland_normal = if left_ocean {
                            [-perp[0], -perp[1]]
                        } else {
                            perp
                        };
                        if tile_aligned {
                            let (olat, olon) = latlon_of([
                                mid[0] + inland_normal[0] * 8.0,
                                mid[1] + inland_normal[1] * 8.0,
                            ]);
                            if elevation.elevation_m(olat, olon, 30.0) <= -0.35 {
                                continue;
                            }
                        }
                        seg_bounds.push([
                            f64::from(sa[0].min(sb[0])),
                            f64::from(sa[1].min(sb[1])),
                            f64::from(sa[0].max(sb[0])),
                            f64::from(sa[1].max(sb[1])),
                        ]);
                        segments.push(CoastSegment {
                            a: sa,
                            b: sb,
                            inland_normal,
                        });
                    }
                }
            }
        }
        let seg_grid = built_surface::SpatialAabbGrid::new(seg_bounds);
        Some(Self {
            lat0,
            lon0,
            cos_lat0,
            ocean_polys,
            segments,
            seg_grid,
        })
    }

    #[inline]
    fn en_of(&self, lat: f64, lon: f64) -> [f32; 2] {
        let dlon = (lon - self.lon0 + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        [
            (dlon * self.cos_lat0 * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
            ((lat - self.lat0) * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
        ]
    }

    #[inline]
    fn latlon_of(&self, en: [f32; 2]) -> (f64, f64) {
        let lat = (self.lat0 + f64::from(en[1]) / vearth_core::ellipsoid::MEAN_RADIUS)
            .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
        let lon = (self.lon0
            + f64::from(en[0]) / (vearth_core::ellipsoid::MEAN_RADIUS * self.cos_lat0)
            + std::f64::consts::PI)
            .rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        (lat, lon)
    }

    #[inline]
    fn is_ocean(&self, pt: [f32; 2]) -> bool {
        self.ocean_polys.iter().any(|(rings, bb)| {
            pt[0] >= bb[0]
                && pt[0] <= bb[2]
                && pt[1] >= bb[1]
                && pt[1] <= bb[3]
                && en_point_in_rings(pt, rings)
        })
    }

    /// Returns `(is_ocean, Some((unsigned_dist_m, closest_pt, inland_dir)))`
    /// when a true coastline segment lies within `max_r` metres.
    fn signed_coast_dist(
        &self,
        pt: [f32; 2],
        max_r: f32,
    ) -> (bool, Option<(f32, [f32; 2], [f32; 2])>) {
        let is_ocean = self.is_ocean(pt);
        if self.segments.is_empty() {
            return (is_ocean, None);
        }
        let mut best_d2 = max_r * max_r;
        let mut best: Option<([f32; 2], [f32; 2])> = None;
        self.seg_grid
            .for_each_within(f64::from(pt[0]), f64::from(pt[1]), f64::from(max_r), |si| {
                let seg = &self.segments[si];
                let (d2, q) = en_point_seg_closest(pt, seg.a, seg.b);
                if d2 <= best_d2 {
                    best_d2 = d2;
                    best = Some((q, seg.inland_normal));
                }
                true
            });
        let nearest = best.map(|(q, seg_normal)| {
            let d = best_d2.sqrt();
            let inland_dir = if d > 0.05 {
                let v = if is_ocean {
                    [q[0] - pt[0], q[1] - pt[1]]
                } else {
                    [pt[0] - q[0], pt[1] - q[1]]
                };
                [v[0] / d, v[1] / d]
            } else {
                seg_normal
            };
            (d, q, inland_dir)
        });
        (is_ocean, nearest)
    }

    /// Exact distance in metres from an ocean point to the nearest coastline,
    /// capped at `max_r` in open sea.
    fn ocean_shore_dist_m(&self, lat: f64, lon: f64, max_r: f32) -> f32 {
        let pt = self.en_of(lat, lon);
        if self.segments.is_empty() {
            return max_r;
        }
        let mut best_d2 = max_r * max_r;
        self.seg_grid
            .for_each_within(f64::from(pt[0]), f64::from(pt[1]), f64::from(max_r), |si| {
                let seg = &self.segments[si];
                let (d2, _) = en_point_seg_closest(pt, seg.a, seg.b);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
                true
            });
        best_d2.sqrt()
    }

    /// Distance in metres from a land point to the nearest ocean shoreline,
    /// returning `Some(0.0)` inside ocean and `None` beyond `max_r`.
    fn dist_to_ocean_m(&self, lat: f64, lon: f64, max_r: f32) -> Option<f32> {
        let pt = self.en_of(lat, lon);
        if self.is_ocean(pt) {
            return Some(0.0);
        }
        if self.segments.is_empty() {
            return None;
        }
        let mut best_d2 = max_r * max_r;
        let mut found = false;
        self.seg_grid
            .for_each_within(f64::from(pt[0]), f64::from(pt[1]), f64::from(max_r), |si| {
                let seg = &self.segments[si];
                let (d2, _) = en_point_seg_closest(pt, seg.a, seg.b);
                if d2 <= best_d2 {
                    best_d2 = d2;
                    found = true;
                }
                true
            });
        found.then(|| best_d2.sqrt())
    }
}

/// Seam-free shared-corner coastal elevation conditioning.
///
/// Grades gentle sandy/lowland beaches smoothly through `0.0 m` at the ocean
/// shoreline and synthesizes continuous sloping nearshore seabeds, while
/// keeping genuine steep sea cliffs steep and engineered harbors/quays crisp.
fn condition_coastal_elevation(
    frame: &ChunkFrame,
    pack: &vearth_data::vectors::FeaturePack,
    coast: &OceanCoastIndex<'_>,
    elevation: &dyn ElevationSource,
    margin: usize,
    corner_h: &mut [f32],
) {
    use vearth_data::vectors::{GroundKind, RoadClass, WaterRegionKind};

    if coast.segments.is_empty() {
        return;
    }

    let mut sand_polys: Vec<(&vearth_data::vectors::Rings, [f32; 4])> = Vec::new();
    let mut harbor_ground_polys: Vec<(&vearth_data::vectors::Rings, [f32; 4])> = Vec::new();
    for (kind, rings) in &pack.ground {
        if rings.is_empty() {
            continue;
        }
        let bb = en_rings_bbox(rings);
        if !bb[0].is_finite() || bb[0] > bb[2] || bb[1] > bb[3] {
            continue;
        }
        if *kind == GroundKind::Sand {
            sand_polys.push((rings, bb));
        } else if matches!(
            kind,
            GroundKind::Paved
                | GroundKind::Urban
                | GroundKind::RailwayArea
                | GroundKind::AirportArea
                | GroundKind::RunwayArea
        ) {
            harbor_ground_polys.push((rings, bb));
        }
    }
    let dock_polys: Vec<(&vearth_data::vectors::Rings, [f32; 4])> = pack
        .water
        .iter()
        .filter(|w| w.kind == WaterRegionKind::Dock && !w.rings.is_empty())
        .map(|w| (&w.rings, en_rings_bbox(&w.rings)))
        .filter(|(_, bb)| bb[0].is_finite() && bb[0] <= bb[2])
        .collect();
    let pier_polys: Vec<(&vearth_data::vectors::Rings, [f32; 4])> = pack
        .piers
        .iter()
        .filter(|rings| !rings.is_empty())
        .map(|rings| (rings, en_rings_bbox(rings)))
        .filter(|(_, bb)| bb[0].is_finite() && bb[0] <= bb[2])
        .collect();
    let cliff_lines: Vec<(&[[f32; 2]], [f32; 4])> = pack
        .cliffs
        .iter()
        .filter(|c| c.pts.len() >= 2)
        .map(|c| {
            let mut bb = [
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ];
            for &p in &c.pts {
                bb[0] = bb[0].min(p[0]);
                bb[1] = bb[1].min(p[1]);
                bb[2] = bb[2].max(p[0]);
                bb[3] = bb[3].max(p[1]);
            }
            (c.pts.as_slice(), bb)
        })
        .collect();

    let road_bounds: Vec<[f64; 4]> = pack
        .roads
        .iter()
        .map(|r| {
            if r.class == RoadClass::Path || r.pts.len() < 2 {
                return [1.0, 1.0, 0.0, 0.0];
            }
            let hw = f64::from(r.width_m() * 0.5);
            let mut bb = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            for &p in &r.pts {
                bb[0] = bb[0].min(f64::from(p[0]) - hw);
                bb[1] = bb[1].min(f64::from(p[1]) - hw);
                bb[2] = bb[2].max(f64::from(p[0]) + hw);
                bb[3] = bb[3].max(f64::from(p[1]) + hw);
            }
            bb
        })
        .collect();
    let road_grid = built_surface::SpatialAabbGrid::<8>::new(road_bounds);

    let bldg_bboxes: Vec<[f32; 4]> = pack
        .buildings
        .iter()
        .map(|b| en_rings_bbox(&b.rings))
        .collect();
    let bldg_grid = built_surface::SpatialAabbGrid::<8>::new(
        bldg_bboxes
            .iter()
            .map(|b| {
                [
                    f64::from(b[0]),
                    f64::from(b[1]),
                    f64::from(b[2]),
                    f64::from(b[3]),
                ]
            })
            .collect(),
    );

    let min_poly_dist =
        |pt: [f32; 2], polys: &[(&vearth_data::vectors::Rings, [f32; 4])], max_d: f32| -> f32 {
            let mut best = max_d + 1.0;
            for &(rings, bb) in polys {
                if let Some(d) = en_point_rings_dist(pt, rings, bb, best.min(max_d)) {
                    best = best.min(d);
                    if best <= 0.0 {
                        return 0.0;
                    }
                }
            }
            best
        };

    let min_cliff_dist = |pt: [f32; 2], max_d: f32| -> f32 {
        let mut best_d2 = (max_d + 1.0) * (max_d + 1.0);
        for &(pts, bb) in &cliff_lines {
            if pt[0] < bb[0] - max_d
                || pt[0] > bb[2] + max_d
                || pt[1] < bb[1] - max_d
                || pt[1] > bb[3] + max_d
            {
                continue;
            }
            for seg in pts.windows(2) {
                let (d2, _) = en_point_seg_closest(pt, seg[0], seg[1]);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        best_d2.sqrt()
    };

    let m = margin as i64;
    let nc = N + 2 * margin + 1;
    const SEA_SEARCH_R: f32 = 68.0;
    const LAND_MAX_W: f32 = 42.0;

    for gz in 0..nc {
        for gx in 0..nc {
            let idx = gz * nc + gx;
            let raw_h = corner_h[idx];
            if !raw_h.is_finite() {
                continue;
            }
            let (fx, fz) = (
                (gx as i64 - m) as f64 / N as f64,
                (gz as i64 - m) as f64 / N as f64,
            );
            let (lat, lon) = frame.column_latlon(fx, fz);
            let pt = coast.en_of(lat, lon);
            let (is_ocean, nearest) = coast.signed_coast_dist(pt, SEA_SEARCH_R);
            let Some((dist_m, shore_pt, inland_dir)) = nearest else {
                continue;
            };
            if !is_ocean && dist_m >= LAND_MAX_W {
                continue;
            }

            // Classify coastal archetype at the shared shoreline point so
            // adjacent cells compute identical weights at shared corners.
            // Check within 24 m of `shore_pt` because OSM `natural=beach`
            // polygons often terminate 5–20 m inland of the ocean coastline.
            let is_mapped_sand = min_poly_dist(shore_pt, &sand_polys, 28.0) <= 24.0
                || min_poly_dist(pt, &sand_polys, 8.0) <= 6.0;

            // 1. Engineered harbor / quay / dock weight.
            let d_dock = min_poly_dist(shore_pt, &dock_polys, 15.0);
            let dock_w = 1.0 - smoothstep01((d_dock - 6.0) / 8.0);
            let harbor_w = if is_mapped_sand {
                // Keep mapped sandy beaches (e.g. Santa Monica Pier, Bondi)
                // smoothly sloped even alongside promenades or timber piers;
                // only an explicit harbor Dock basin enforces a quay wall.
                dock_w
            } else {
                let d_pier = min_poly_dist(shore_pt, &pier_polys, 15.0);
                let pier_w = 1.0 - smoothstep01((d_pier - 6.0) / 8.0);
                let d_urban = min_poly_dist(shore_pt, &harbor_ground_polys, 15.0);
                let urban_w = 1.0 - smoothstep01((d_urban - 5.0) / 9.0);

                let mut d_bldg = 16.0f32;
                bldg_grid.for_each_within(
                    f64::from(shore_pt[0]),
                    f64::from(shore_pt[1]),
                    15.0,
                    |bi| {
                        if let Some(d) = en_point_rings_dist(
                            shore_pt,
                            &pack.buildings[bi].rings,
                            bldg_bboxes[bi],
                            d_bldg.min(15.0),
                        ) {
                            d_bldg = d_bldg.min(d);
                        }
                        d_bldg > 0.0
                    },
                );
                let bldg_w = 1.0 - smoothstep01((d_bldg - 6.0) / 8.0);

                let mut d_road = 16.0f32;
                road_grid.for_each_within(
                    f64::from(shore_pt[0]),
                    f64::from(shore_pt[1]),
                    14.0,
                    |ri| {
                        let road = &pack.roads[ri];
                        let hw = road.width_m() * 0.5;
                        for seg in road.pts.windows(2) {
                            let (d2, _) = en_point_seg_closest(shore_pt, seg[0], seg[1]);
                            let edge_d = (d2.sqrt() - hw).max(0.0);
                            if edge_d < d_road {
                                d_road = edge_d;
                            }
                        }
                        d_road > 0.0
                    },
                );
                let road_w = 1.0 - smoothstep01((d_road - 5.0) / 7.0);
                dock_w.max(pier_w).max(urban_w).max(bldg_w).max(road_w)
            };

            // 2. Genuine sea cliff / steep headland weight from mapped cliffs
            //    and land-only inland DEM slope/height (never `-30 m` sea pixels).
            let d_cliff = min_cliff_dist(shore_pt, 25.0).min(min_cliff_dist(pt, 25.0));
            let cliff_mapped_w = 1.0 - smoothstep01((d_cliff - 10.0) / 14.0);

            let sample_land_h = |inland_m: f32| -> f32 {
                let sample_en = [
                    shore_pt[0] + inland_dir[0] * inland_m,
                    shore_pt[1] + inland_dir[1] * inland_m,
                ];
                let (slat, slon) = coast.latlon_of(sample_en);
                elevation.elevation_m(slat, slon, 20.0).max(0.0)
            };
            let h_in10 = sample_land_h(10.0);
            let h_in30 = sample_land_h(30.0);
            let h_in55 = sample_land_h(55.0);
            let inland_slope =
                ((h_in30 - h_in10).max(0.0) / 20.0).max((h_in55 - h_in10).max(0.0) / 45.0);
            let slope_cliff = smoothstep01((inland_slope - 0.24) / 0.18);
            let height_cliff =
                smoothstep01((h_in30 - 9.0) / 7.0).max(smoothstep01((h_in10 - 8.0) / 6.0));
            let dem_cliff = slope_cliff.max(height_cliff);
            let cliff_w = if is_mapped_sand {
                // Explicit OSM sandy beaches (e.g. Reynisfjara beneath Reynisfjall
                // mountain, or Rainbow Beach beneath colored cliffs) always meet
                // the sea as a sloped beach rather than a vertical cliff wall.
                if h_in10 > 18.0 {
                    (dem_cliff * 0.15).clamp(0.0, 0.25)
                } else {
                    0.0
                }
            } else {
                cliff_mapped_w.max(dem_cliff).clamp(0.0, 1.0)
            };
            let beach_w = ((1.0 - harbor_w) * (1.0 - cliff_w)).clamp(0.0, 1.0);

            let abs_lat_deg = lat.to_degrees().abs() as f32;
            let tropical_w = 1.0 - smoothstep01((abs_lat_deg - 20.0) / 9.0);
            let gentle_factor = tropical_w
                .max(if is_mapped_sand { 0.65 } else { 0.0 })
                .clamp(0.0, 1.0);

            if is_ocean {
                let d = dist_m;
                let bed_gentle = -(0.032 * d + 0.0018 * d * d);
                let bed_moderate = -(0.055 * d + 0.0024 * d * d);
                let bed_steep = -(0.22 * d + 0.008 * d * d);
                let bed_beach = bed_moderate + (bed_gentle - bed_moderate) * gentle_factor;
                let mut bed_target = (bed_steep + (bed_beach - bed_steep) * beach_w).max(-28.0);
                if harbor_w > 0.0 {
                    bed_target = bed_target.min(-1.2 * harbor_w - 0.15 * d * harbor_w);
                }
                let offshore_fade = smoothstep01((d - 38.0) / 30.0);
                let offshore_h = raw_h.min(bed_target);
                corner_h[idx] = bed_target + (offshore_h - bed_target) * offshore_fade;
            } else if beach_w > 1e-4 {
                let h_ref = h_in10.max(raw_h.max(0.0)).min(14.0);
                let w_land = (h_ref * 5.5).clamp(18.0, LAND_MAX_W);
                if dist_m < w_land {
                    let m_shore = 0.055 + (0.032 - 0.055) * gentle_factor;
                    let land_target = if raw_h < 0.0 && raw_h > -2.5 {
                        // Gentle dry lift for coastal DEM edge noise while
                        // preserving genuine below-sea-level polders.
                        let lift_w = 1.0 - smoothstep01((-raw_h - 0.8) / 1.7);
                        raw_h + ((m_shore * dist_m).min(0.6) - raw_h) * lift_w
                    } else {
                        raw_h
                    };
                    let t = smoothstep01(dist_m / w_land);
                    let graded_h = if land_target >= 0.0 {
                        let foreshore = (m_shore * dist_m).min(land_target);
                        foreshore + (land_target - foreshore) * t
                    } else {
                        land_target * t
                    };
                    corner_h[idx] = raw_h + (graded_h - raw_h) * beach_w;
                }
            }
        }
    }
}

fn append_distant_forest_stands(
    cell: CellId,
    frame: &ChunkFrame,
    ov: &tier0::CellOverlay,
    pack: Option<&vearth_data::vectors::FeaturePack>,
    cols: &[[Col; N]; N],
    terrain: &TerrainSurfaceData,
    lm_hits: &[Vec<&'static landmarks::Landmark>],
    out: &mut Vec<tier0::TreeInstance>,
) {
    use crate::tier0::GroundKind;
    use crate::vegetation::{
        TreeEnvironment, coastal_fringe_density, forest_cover, forest_ecotone_ramp,
        inferred_hillside_forest_cover, inferred_shrub_chaparral_cover, select_profile,
        select_shrub_profile, select_wetland_profile, shrub_height_m,
    };
    use vearth_data::settlement::{SettlementAtlas, SettlementClass};

    const MAX_DISTANT_TREES_UNMAPPED: usize = 340;
    const MAX_DISTANT_TREES_MAPPED: usize = 380;
    let surfaces = pack.map(tier0::SourceSurfaceQuery::new);
    let (lat0, lon0) = frame.column_latlon(0.5, 0.5);
    let spacing_m = frame.grid_scale.x.max(frame.grid_scale.z) as f32;

    let column_excluded = |xc: usize, zc: usize| -> bool {
        let ov_col = &ov.cols[zc][xc];
        let col = &cols[zc][xc];
        ov_col.water
            || ov_col.ocean
            || col.sea > f32::NEG_INFINITY
            || ov_col.building.is_some()
            || ov_col.road.is_some()
            || ov_col.flora.is_some()
            || (!lm_hits.is_empty() && !lm_hits[zc * N + xc].is_empty())
            || matches!(
                ov_col.ground,
                Some(
                    GroundKind::Urban
                        | GroundKind::RegionalUrban
                        | GroundKind::Paved
                        | GroundKind::Farmyard
                        | GroundKind::Green
                        | GroundKind::Sand
                        | GroundKind::BareRock
                        | GroundKind::RegionalBarren
                        | GroundKind::Glacier
                        | GroundKind::RegionalGlacier
                        | GroundKind::RailwayArea
                        | GroundKind::AirportArea
                        | GroundKind::RunwayArea
                )
            )
    };

    let splitmix = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let hash01 = |seed: u64| -> f32 { ((splitmix(seed) >> 40) as f32) / 16_777_216.0 };

    let bilinear_elev = |cx: f32, cz: f32| -> f32 {
        let fx = cx.clamp(0.0, N as f32 - 1e-4);
        let fz = cz.clamp(0.0, N as f32 - 1e-4);
        let x0 = (fx.floor() as usize).min(N - 1);
        let z0 = (fz.floor() as usize).min(N - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let h00 = terrain.heights_m[z0 * (N + 1) + x0];
        let h10 = terrain.heights_m[z0 * (N + 1) + x0 + 1];
        let h01 = terrain.heights_m[(z0 + 1) * (N + 1) + x0];
        let h11 = terrain.heights_m[(z0 + 1) * (N + 1) + x0 + 1];
        if !(h00.is_finite() && h10.is_finite() && h01.is_finite() && h11.is_finite()) {
            return h00;
        }
        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * tz
    };

    let settlement_atlas = SettlementAtlas::bundled();
    // Stand-gated 16x16 candidate lattice at L15/L16 (`step = 2`). Contiguous
    // mapped OSM forests (`Forest | RegionalForest`) and strong climate-inferred
    // humid mountain forests add a secondary staggered sub-slot up to `360`
    // trees/cell so distant mountain ranges read as sweeping interlocking canopy
    // while flatter unmapped wild land stays capped at `260`.
    let step = 2usize;
    let mut emitted = 0usize;
    for gz in (0..N).step_by(step) {
        for gx in (0..N).step_by(step) {
            if emitted >= MAX_DISTANT_TREES_MAPPED {
                return;
            }
            let base_seed = splitmix(
                ((cell.face.0 as u64) << 58)
                    ^ ((cell.level as u64) << 52)
                    ^ ((cell.i as u64) << 26)
                    ^ (cell.j as u64)
                    ^ ((gz as u64) << 8)
                    ^ (gx as u64)
                    ^ 0x494d_504f_5354_4f52,
            );
            for sub in 0..2usize {
                if emitted >= MAX_DISTANT_TREES_MAPPED {
                    return;
                }
                let seed = if sub == 0 {
                    base_seed
                } else {
                    splitmix(base_seed ^ 0x5355_425f_464f_5245)
                };
                let (jx, jz) = if sub == 0 {
                    (hash01(seed ^ 1), hash01(seed ^ 2))
                } else {
                    (
                        (hash01(base_seed ^ 1) + 0.5).fract(),
                        (hash01(base_seed ^ 2) + 0.5).fract(),
                    )
                };
                let mut cx = (gx as f32 + jx * step as f32).clamp(0.1, N as f32 - 0.1);
                let mut cz = (gz as f32 + jz * step as f32).clamp(0.1, N as f32 - 0.1);
                let xc = (cx.floor() as usize).min(N - 1);
                let zc = (cz.floor() as usize).min(N - 1);
                let ov_col = &ov.cols[zc][xc];
                let col = &cols[zc][xc];
                let slope_tan = col.slope.clamp(0.0, 1.50).tan();

                let is_explicit_forest = ov_col.ground == Some(GroundKind::Forest);
                let is_mapped_forest = matches!(
                    ov_col.ground,
                    Some(GroundKind::Forest | GroundKind::RegionalForest)
                );
                let is_mapped_grass = matches!(
                    ov_col.ground,
                    Some(GroundKind::NaturalGrass | GroundKind::RegionalGrassland)
                );
                let is_mapped_scrub = matches!(
                    ov_col.ground,
                    Some(GroundKind::Scrub | GroundKind::RegionalScrub)
                );
                let is_mapped_wetland = ov_col.ground == Some(GroundKind::Wetland);
                let is_open_natural_hill =
                    ov_col.ground.is_none() || is_mapped_grass || is_mapped_scrub;
                // Early skip secondary sub-slot when neither mapped forest nor
                // an open natural sloped hillside/chaparral candidate can populate it.
                if sub == 1
                    && !is_mapped_forest
                    && (!is_open_natural_hill || !(0.06..=0.85).contains(&slope_tan))
                {
                    continue;
                }

                if column_excluded(xc, zc) {
                    continue;
                }
                // Exclude columns immediately adjacent to buildings or roads so
                // distant forest canopies never encroach onto towns or highways.
                let mut near_built = false;
                for nz in zc.saturating_sub(1)..=(zc + 1).min(N - 1) {
                    for nx in xc.saturating_sub(1)..=(xc + 1).min(N - 1) {
                        let nb = &ov.cols[nz][nx];
                        if nb.building.is_some() || nb.road.is_some() {
                            near_built = true;
                            break;
                        }
                    }
                    if near_built {
                        break;
                    }
                }
                if near_built {
                    continue;
                }
                // Never place inferred wild trees (or coarse regional fallback) on or
                // within a 5x5 column buffer of farmland/tea estates so tea slopes
                // like Nuwara Eliya stay 100% open.
                if !is_explicit_forest {
                    let mut near_farmland = false;
                    'farm_scan: for nz in zc.saturating_sub(2)..=(zc + 2).min(N - 1) {
                        for nx in xc.saturating_sub(2)..=(xc + 2).min(N - 1) {
                            let nb = &ov.cols[nz][nx];
                            if nb.flora.is_some() || nb.ground == Some(GroundKind::Farmyard) {
                                near_farmland = true;
                                break 'farm_scan;
                            }
                        }
                    }
                    if near_farmland {
                        continue;
                    }
                }

                let elev = bilinear_elev(cx, cz);
                let min_elev = if is_mapped_wetland { 0.25 } else { 0.35 };
                if !elev.is_finite() || elev <= min_elev {
                    continue;
                }
                let (lat, lon) =
                    frame.column_latlon(f64::from(cx) / N as f64, f64::from(cz) / N as f64);
                let lat_deg_early = lat.to_degrees() as f32;
                let low_tropical_shore = elev <= 2.0 && lat_deg_early.abs() < 29.0;
                if elev <= 2.0 && !is_mapped_wetland && !low_tropical_shore {
                    continue;
                }
                let in_urban_settlement = matches!(
                    settlement_atlas.class_at(lat, lon),
                    SettlementClass::City | SettlementClass::Town
                );
                let min_hill_slope = if in_urban_settlement { 0.14 } else { 0.09 };
                // Coarse SettlementAtlas blocks flat/non-hillside unmapped wild
                // trees & shrubs inside towns/cities, while allowing explicit OSM
                // forests and steep mountain hillsides rising above urban valleys
                // (already strictly excluding urban, paved, road, building,
                // farmland, water, and hard-edge-locked columns).
                if !is_mapped_forest
                    && in_urban_settlement
                    && (!is_open_natural_hill || !(min_hill_slope..=0.85).contains(&slope_tan))
                {
                    continue;
                }
                let climate_lat = ((lat.to_degrees() * 4.0).round() / 4.0).to_radians();
                let climate_lon = ((lon.to_degrees() * 4.0).round() / 4.0).to_radians();
                let climate = crate::climate_at(climate_lat, climate_lon, elev);
                let lat_deg = lat.to_degrees() as f32;
                let lon_deg = lon.to_degrees() as f32;

                // Evaluate organic forest-edge & humid coastal beach fringe ecotones.
                let mut ecotone_stature = 1.0f32;
                let mut coastal_fringe = false;
                let mut ecotone_admit_boost = 0.0f32;
                let mut edge_density_scale = 1.0f32;
                let mut hard_edge_locked = false;
                if let Some(surfaces) = surfaces.as_ref() {
                    let dlon = (lon - lon0 + std::f64::consts::PI)
                        .rem_euclid(std::f64::consts::TAU)
                        - std::f64::consts::PI;
                    let pt = [
                        (dlon * lat0.cos() * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
                        ((lat - lat0) * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
                    ];
                    let ecef_pos =
                        vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, f64::from(elev));
                    let ec = surfaces.ecotone_at(pt, ecef_pos, spacing_m);
                    hard_edge_locked = ec.hard_edge_locked;
                    if !ec.hard_edge_locked {
                        let (e_dens, e_stat) = forest_ecotone_ramp(ec.s_forest);
                        if is_mapped_forest {
                            edge_density_scale = (e_dens / 0.95).clamp(0.24, 1.0);
                            ecotone_stature = e_stat;
                        } else if !in_urban_settlement && e_dens > 0.0 {
                            ecotone_admit_boost = ecotone_admit_boost.max(e_dens);
                            ecotone_stature = e_stat;
                        }
                        let coastal_arid = if climate.humidity >= 0.62 {
                            climate.arid.min(0.35)
                        } else {
                            climate.arid
                        };
                        let c_dens = coastal_fringe_density(ec.s_sand, coastal_arid, elev);
                        if !in_urban_settlement && c_dens > 0.0 {
                            ecotone_admit_boost = ecotone_admit_boost.max(c_dens);
                            coastal_fringe = true;
                        }
                    }
                }
                // Humid tropical/maritime ocean-shore fringe behind unmapped beaches
                // (e.g., Moorea, Bora Bora coastal palm belts — accounting for 1-deg
                // WorldClim ocean cells where humidity >= 0.62 despite zero land rain).
                let non_desert_coast = climate.arid < 0.65 || climate.humidity >= 0.62;
                let mut near_any_water = is_mapped_wetland;
                if !in_urban_settlement && !coastal_fringe && non_desert_coast && elev <= 32.0 {
                    let mut near_ocean = false;
                    'ocean_scan: for nz in zc.saturating_sub(2)..=(zc + 2).min(N - 1) {
                        for nx in xc.saturating_sub(2)..=(xc + 2).min(N - 1) {
                            let nb = &ov.cols[nz][nx];
                            if nb.ocean {
                                near_ocean = true;
                                near_any_water = true;
                                break 'ocean_scan;
                            }
                            if nb.water {
                                near_any_water = true;
                            }
                        }
                    }
                    if near_ocean {
                        coastal_fringe = true;
                        ecotone_admit_boost = ecotone_admit_boost.max(0.55);
                    }
                }
                if elev <= 2.0 && !is_mapped_wetland && (!near_any_water || climate.temp_c <= 19.0)
                {
                    continue;
                }

                let ocean_precip_dropout =
                    climate.precipitation_mm_day < 0.35 && climate.humidity >= 0.62;
                let effective_arid = if ocean_precip_dropout {
                    climate.arid.min((1.0 - climate.humidity).clamp(0.0, 0.48))
                } else {
                    climate.arid
                };

                let inferred_hillside_candidate = is_open_natural_hill
                    && !hard_edge_locked
                    && (min_hill_slope..=0.78).contains(&slope_tan);
                let raw_hill_cover = if inferred_hillside_candidate {
                    inferred_hillside_forest_cover(
                        lat_deg,
                        lon_deg,
                        elev,
                        climate.temp_c,
                        climate.arid,
                        climate.precipitation_mm_day,
                        climate.humidity,
                        slope_tan,
                    )
                } else {
                    0.0
                };
                // Open mapped grassland hillsides (e.g. Big Sur / coastal bluffs /
                // Mediterranean slopes) host patchy ravine groves rather than solid
                // wall-to-wall tall forest, leaving room for 3D chaparral shrubs.
                let hill_cover = if is_mapped_grass {
                    (raw_hill_cover - 0.20).max(0.0) * 0.72
                } else {
                    raw_hill_cover
                };
                let shrub_cover = if !is_mapped_forest && is_open_natural_hill && !hard_edge_locked
                {
                    let min_shrub_slope = if in_urban_settlement { 0.16 } else { 0.06 };
                    if (min_shrub_slope..=0.85).contains(&slope_tan) {
                        inferred_shrub_chaparral_cover(
                            lat_deg,
                            lon_deg,
                            elev,
                            climate.temp_c,
                            climate.arid,
                            climate.precipitation_mm_day,
                            climate.humidity,
                            slope_tan,
                        )
                    } else if is_mapped_scrub && !in_urban_settlement && slope_tan < 0.06 {
                        inferred_shrub_chaparral_cover(
                            lat_deg,
                            lon_deg,
                            elev,
                            climate.temp_c,
                            climate.arid,
                            climate.precipitation_mm_day,
                            climate.humidity,
                            0.14,
                        ) * 0.72
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                if !is_mapped_forest
                    && in_urban_settlement
                    && hill_cover <= 0.0
                    && shrub_cover <= 0.0
                {
                    continue;
                }
                if sub == 1 && !is_mapped_forest && hill_cover < 0.42 && shrub_cover < 0.48 {
                    continue;
                }

                // Match `tier0::place_trees` (L17+): keep flat unmapped wild land
                // and flat mapped grassland (`slope_tan < 0.09`) free of spurious
                // distant-only forest canopies that would vanish on L16 -> L17
                // subdivision, while retaining mapped forests, coastal fringes,
                // ecotones, scrub, and sloped hillsides continuously.
                let allow_unmapped_base_cover = is_mapped_forest
                    || is_mapped_scrub
                    || coastal_fringe
                    || ecotone_admit_boost > 0.0
                    || (!is_mapped_grass && (0.09..=0.78).contains(&slope_tan));
                let base_cover =
                    if (!is_mapped_forest && in_urban_settlement) || !allow_unmapped_base_cover {
                        0.0
                    } else {
                        forest_cover(
                            lat_deg,
                            lon_deg,
                            elev,
                            climate.temp_c,
                            effective_arid,
                            slope_tan,
                            coastal_fringe,
                            is_mapped_forest || ecotone_admit_boost > 0.0,
                            is_mapped_scrub,
                        )
                    };
                let wetland_cover = if is_mapped_wetland
                    && !in_urban_settlement
                    && !hard_edge_locked
                    && climate.temp_c > 2.0
                    && effective_arid < 0.72
                    && slope_tan < 0.25
                {
                    if lat_deg.abs() < 29.0 && elev < 5.0 && climate.temp_c > 19.0 {
                        0.58
                    } else {
                        0.32
                    }
                } else {
                    0.0
                };
                let is_inferred_hillside = !is_mapped_forest && hill_cover > base_cover;
                let final_cover = base_cover.max(hill_cover).max(wetland_cover);
                let admit_prob = if is_mapped_forest {
                    if sub == 0 {
                        final_cover * 0.96 * edge_density_scale
                    } else {
                        final_cover * 0.42 * edge_density_scale
                    }
                } else if is_inferred_hillside {
                    if sub == 0 {
                        final_cover * 0.94
                    } else {
                        final_cover * 0.40
                    }
                } else if ecotone_admit_boost > 0.0 {
                    final_cover * ecotone_admit_boost
                } else {
                    final_cover
                };
                let min_cover =
                    if is_mapped_forest || is_inferred_hillside || ecotone_admit_boost > 0.0 {
                        0.16
                    } else {
                        0.26
                    };
                let tree_budget_ok = is_mapped_forest
                    || is_inferred_hillside
                    || emitted < MAX_DISTANT_TREES_UNMAPPED;
                let admit_tree = tree_budget_ok
                    && (sub == 0 || is_mapped_forest || hill_cover >= 0.42)
                    && final_cover >= min_cover
                    && hash01(seed) < admit_prob;

                let shrub_admit_prob = if sub == 0 {
                    shrub_cover * 0.90
                } else if shrub_cover >= 0.48 {
                    shrub_cover * 0.46
                } else {
                    0.0
                };
                let admit_shrub = !admit_tree
                    && !is_mapped_forest
                    && emitted < MAX_DISTANT_TREES_UNMAPPED
                    && shrub_cover >= 0.16
                    && hash01(seed ^ 0x5348_5255_4241_444d) < shrub_admit_prob;

                if !admit_tree && !admit_shrub {
                    continue;
                }

                // Inside dense forest stands or chaparral mats, tighten jitter so
                // neighboring crowns interlock into organic blankets rather than
                // uniform sparse dots.
                let cluster_cover = if admit_tree { final_cover } else { shrub_cover };
                let (lat, lon, elev) = if sub == 0 && cluster_cover > 0.50 {
                    let tight_x = 0.22 + 0.56 * jx;
                    let tight_z = 0.22 + 0.56 * jz;
                    let tcx = (gx as f32 + tight_x * step as f32).clamp(0.1, N as f32 - 0.1);
                    let tcz = (gz as f32 + tight_z * step as f32).clamp(0.1, N as f32 - 0.1);
                    let txc = (tcx.floor() as usize).min(N - 1);
                    let tzc = (tcz.floor() as usize).min(N - 1);
                    let t_elev = bilinear_elev(tcx, tcz);
                    if !column_excluded(txc, tzc) && t_elev.is_finite() && t_elev > 2.0 {
                        cx = tcx;
                        cz = tcz;
                        let (t_lat, t_lon) =
                            frame.column_latlon(f64::from(cx) / N as f64, f64::from(cz) / N as f64);
                        (t_lat, t_lon, t_elev)
                    } else {
                        (lat, lon, elev)
                    }
                } else {
                    (lat, lon, elev)
                };

                let ecotone_dither = if elev > 120.0 {
                    (hash01(seed ^ 0x4543_4f54_4f4e_455f) - 0.5) * 140.0
                } else {
                    0.0
                };
                let env = TreeEnvironment {
                    lat_deg: lat.to_degrees() as f32,
                    lon_deg: lon.to_degrees() as f32,
                    temp_c: climate.temp_c,
                    arid: effective_arid,
                    elevation_m: (elev + ecotone_dither).max(0.0),
                    near_water: coastal_fringe || near_any_water,
                };
                let stand_seed = splitmix(seed ^ 0x5354_414e_4453_4545);
                let (profile, height_m) = if admit_shrub {
                    let profile = select_shrub_profile(env, seed, stand_seed);
                    let height_m = shrub_height_m(profile, env, slope_tan, seed);
                    (profile, height_m)
                } else if is_mapped_wetland {
                    let profile = select_wetland_profile(env, seed, stand_seed);
                    let height_m =
                        tier0::tree_height(profile, env, slope_tan, false, seed) * ecotone_stature;
                    (profile, height_m)
                } else {
                    let profile = select_profile(env, false, seed, stand_seed);
                    // 1.0 physical scale: use the exact same stature model as `tier0.rs`.
                    let mut height_m =
                        tier0::tree_height(profile, env, slope_tan, false, seed) * ecotone_stature;
                    if is_mapped_scrub {
                        height_m *= 0.52 + 0.28 * hash01(seed ^ 0x5343_5255_425f_4854);
                    }
                    (profile, height_m)
                };
                out.push(tier0::TreeInstance {
                    profile,
                    seed,
                    lat_rad: lat,
                    lon_rad: lon,
                    elevation_m: elev,
                    height_m,
                    yaw_rad: hash01(seed ^ 0x5941_575f_5452_4545) * std::f32::consts::TAU,
                    cell_x: cx,
                    cell_z: cz,
                });
                emitted += 1;
            }
        }
    }
}

/// Populates compact 3D low-stature shrubs, coastal chaparral, heath bushes,
/// and subalpine krummholz cushions on open hillsides at close-range L17..=L19
/// cells so bushes persist seamlessly when flying in from L15/L16.
#[allow(clippy::too_many_arguments)]
fn append_near_shrub_stands(
    cell: CellId,
    frame: &ChunkFrame,
    ov: &tier0::CellOverlay,
    pack: Option<&vearth_data::vectors::FeaturePack>,
    coast_index: Option<&OceanCoastIndex<'_>>,
    cols: &[[Col; N]; N],
    terrain: &TerrainSurfaceData,
    lm_hits: &[Vec<&'static landmarks::Landmark>],
    out: &mut Vec<tier0::TreeInstance>,
) {
    use crate::tier0::GroundKind;
    use crate::vegetation::{
        TreeEnvironment, inferred_shrub_chaparral_cover, select_shrub_profile,
        select_wetland_profile, shrub_height_m,
    };
    use vearth_data::settlement::{SettlementAtlas, SettlementClass};

    let (step, max_shrubs) = match cell.level {
        17 => (4usize, 44usize),
        18 => (6usize, 18usize),
        19 => (10usize, 8usize),
        _ => return,
    };
    let spacing_m = frame.grid_scale.x.max(frame.grid_scale.z) as f32;
    let min_clear_cols2 = (4.5 / spacing_m.max(0.25)).powi(2);
    let surfaces = pack.map(tier0::SourceSurfaceQuery::new);
    let (lat0, lon0) = frame.column_latlon(0.5, 0.5);
    let settlement_atlas = SettlementAtlas::bundled();

    let splitmix = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let hash01 = |seed: u64| -> f32 { ((splitmix(seed) >> 40) as f32) / 16_777_216.0 };
    let bilinear_elev = |cx: f32, cz: f32| -> f32 {
        let fx = cx.clamp(0.0, N as f32 - 1e-4);
        let fz = cz.clamp(0.0, N as f32 - 1e-4);
        let x0 = (fx.floor() as usize).min(N - 1);
        let z0 = (fz.floor() as usize).min(N - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let h00 = terrain.heights_m[z0 * (N + 1) + x0];
        let h10 = terrain.heights_m[z0 * (N + 1) + x0 + 1];
        let h01 = terrain.heights_m[(z0 + 1) * (N + 1) + x0];
        let h11 = terrain.heights_m[(z0 + 1) * (N + 1) + x0 + 1];
        if !(h00.is_finite() && h10.is_finite() && h01.is_finite() && h11.is_finite()) {
            return h00;
        }
        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * tz
    };

    let mut emitted = 0usize;
    for gz in (0..N).step_by(step) {
        for gx in (0..N).step_by(step) {
            if emitted >= max_shrubs {
                return;
            }
            let seed = splitmix(
                ((cell.face.0 as u64) << 58)
                    ^ ((cell.level as u64) << 52)
                    ^ ((cell.i as u64) << 26)
                    ^ (cell.j as u64)
                    ^ ((gz as u64) << 8)
                    ^ (gx as u64)
                    ^ 0x5348_5255_425f_4e45,
            );
            let cx = (gx as f32 + hash01(seed ^ 1) * step as f32).clamp(0.15, N as f32 - 0.15);
            let cz = (gz as f32 + hash01(seed ^ 2) * step as f32).clamp(0.15, N as f32 - 0.15);
            let xc = (cx.floor() as usize).min(N - 1);
            let zc = (cz.floor() as usize).min(N - 1);
            let ov_col = &ov.cols[zc][xc];
            let col = &cols[zc][xc];

            let is_mapped_scrub = matches!(
                ov_col.ground,
                Some(GroundKind::Scrub | GroundKind::RegionalScrub)
            );
            let is_mapped_sand = ov_col.ground == Some(GroundKind::Sand);
            let is_mapped_wetland = ov_col.ground == Some(GroundKind::Wetland);
            let is_open_natural_hill = matches!(
                ov_col.ground,
                None | Some(
                    GroundKind::NaturalGrass
                        | GroundKind::RegionalGrassland
                        | GroundKind::Scrub
                        | GroundKind::RegionalScrub
                        | GroundKind::Sand
                        | GroundKind::Wetland
                )
            );
            if !is_open_natural_hill
                || ov_col.water
                || ov_col.ocean
                || col.sea > f32::NEG_INFINITY
                || ov_col.building.is_some()
                || ov_col.road.is_some()
                || ov_col.flora.is_some()
                || (!lm_hits.is_empty() && !lm_hits[zc * N + xc].is_empty())
            {
                continue;
            }
            let slope_tan = col.slope.clamp(0.0, 1.50).tan();
            if slope_tan > 0.85 {
                continue;
            }

            let mut near_blocked = false;
            let mut near_inland_water = is_mapped_wetland;
            let mut near_ocean_col = false;
            let mut near_sand_col = is_mapped_sand;
            'block_scan: for nz in zc.saturating_sub(2)..=(zc + 2).min(N - 1) {
                for nx in xc.saturating_sub(2)..=(xc + 2).min(N - 1) {
                    let nb = &ov.cols[nz][nx];
                    let dist1 = nz.abs_diff(zc) <= 1 && nx.abs_diff(xc) <= 1;
                    if (dist1 && (nb.building.is_some() || nb.road.is_some()))
                        || nb.flora.is_some()
                        || nb.ground == Some(GroundKind::Farmyard)
                    {
                        near_blocked = true;
                        break 'block_scan;
                    }
                    if nb.water {
                        near_inland_water = true;
                    }
                    if nb.ocean {
                        near_ocean_col = true;
                    }
                    if nb.ground == Some(GroundKind::Sand) {
                        near_sand_col = true;
                    }
                }
            }
            if near_blocked {
                continue;
            }

            let elev = bilinear_elev(cx, cz);
            if !elev.is_finite() || elev <= 0.25 {
                continue;
            }
            let (lat, lon) =
                frame.column_latlon(f64::from(cx) / N as f64, f64::from(cz) / N as f64);
            let near_ocean_shore = coast_index
                .and_then(|coast| coast.dist_to_ocean_m(lat, lon, 25.0))
                .is_some()
                || near_ocean_col;
            // Keep active low-elevation sandy beaches (mapped sand < 4 m or
            // within 25 m of the ocean shoreline) completely free of stray
            // bushes and mangrove saplings.
            if (is_mapped_sand && (elev < 4.0 || near_ocean_shore))
                || (near_ocean_shore && !is_mapped_wetland && elev < 4.0 && slope_tan < 0.16)
            {
                continue;
            }
            let in_urban_settlement = matches!(
                settlement_atlas.class_at(lat, lon),
                SettlementClass::City | SettlementClass::Town
            );
            if in_urban_settlement && slope_tan < 0.18 {
                continue;
            }
            let mut s_sand = -36.0f32;
            if let Some(surfaces) = surfaces.as_ref() {
                let dlon = (lon - lon0 + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                let pt = [
                    (dlon * lat0.cos() * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
                    ((lat - lat0) * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
                ];
                let ecef_pos = vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, f64::from(elev));
                let ec = surfaces.ecotone_at(pt, ecef_pos, spacing_m);
                if ec.hard_edge_locked {
                    continue;
                }
                s_sand = ec.s_sand;
            }
            let near_mapped_sand = near_sand_col || s_sand > -12.0;

            let climate_lat = ((lat.to_degrees() * 4.0).round() / 4.0).to_radians();
            let climate_lon = ((lon.to_degrees() * 4.0).round() / 4.0).to_radians();
            let climate = crate::climate_at(climate_lat, climate_lon, elev);
            let lat_deg = lat.to_degrees() as f32;
            let lon_deg = lon.to_degrees() as f32;

            let ocean_precip_dropout =
                climate.precipitation_mm_day < 0.35 && climate.humidity >= 0.62;
            let effective_arid = if ocean_precip_dropout {
                climate.arid.min((1.0 - climate.humidity).clamp(0.0, 0.48))
            } else {
                climate.arid
            };

            let is_tropical_mangrove_margin = !in_urban_settlement
                && !near_mapped_sand
                && near_inland_water
                && lat_deg.abs() < 29.0
                && elev < 5.0
                && climate.temp_c > 19.0
                && effective_arid < 0.72
                && slope_tan < 0.22;
            let is_wetland_stand = (is_mapped_wetland
                && !in_urban_settlement
                && climate.temp_c > 2.0
                && effective_arid < 0.72
                && slope_tan < 0.25)
                || is_tropical_mangrove_margin;

            // Allow low coastal heath shrub stands on higher back-barrier dunes
            // (`elev >= 4.0 m` on sand, `>= 25 m` inland of the ocean waterline),
            // while keeping active beaches completely clear.
            let is_coastal_barrier_dune = !is_wetland_stand
                && !in_urban_settlement
                && !near_ocean_shore
                && (1.5..=55.0).contains(&elev)
                && climate.humidity >= 0.45
                && climate.arid < 0.85
                && (!is_mapped_sand || (elev >= 4.0 && slope_tan >= 0.025 && s_sand <= 4.0));

            if is_wetland_stand {
                let admit_prob = if is_tropical_mangrove_margin {
                    0.56
                } else {
                    0.28
                };
                if hash01(seed ^ 0x5745_544c_414e_4441) >= admit_prob {
                    continue;
                }
                if out.iter().any(|existing| {
                    let dx = existing.cell_x - cx;
                    let dz = existing.cell_z - cz;
                    dx * dx + dz * dz < min_clear_cols2
                }) {
                    continue;
                }
                let env = TreeEnvironment {
                    lat_deg,
                    lon_deg,
                    temp_c: climate.temp_c,
                    arid: effective_arid,
                    elevation_m: elev,
                    near_water: true,
                };
                let stand_seed = splitmix(seed ^ 0x5354_414e_4453_4545);
                let profile = select_wetland_profile(env, seed, stand_seed);
                let height_m = tier0::tree_height(profile, env, slope_tan, false, seed);
                out.push(tier0::TreeInstance {
                    profile,
                    seed,
                    lat_rad: lat,
                    lon_rad: lon,
                    elevation_m: elev,
                    height_m,
                    yaw_rad: hash01(seed ^ 0x5941_575f_5452_4545) * std::f32::consts::TAU,
                    cell_x: cx,
                    cell_z: cz,
                });
                emitted += 1;
                continue;
            }

            if is_mapped_sand && !is_coastal_barrier_dune {
                continue;
            }
            if !is_coastal_barrier_dune && (elev <= 2.0 || (slope_tan < 0.06 && !is_mapped_scrub)) {
                continue;
            }

            let effective_slope =
                if (is_mapped_scrub || is_coastal_barrier_dune) && slope_tan < 0.06 {
                    0.14
                } else {
                    slope_tan
                };
            let effective_elev = if is_coastal_barrier_dune {
                elev.max(2.5)
            } else {
                elev
            };
            let cover = inferred_shrub_chaparral_cover(
                lat_deg,
                lon_deg,
                effective_elev,
                climate.temp_c,
                climate.arid,
                climate.precipitation_mm_day,
                climate.humidity,
                effective_slope,
            );
            if cover < 0.18 || hash01(seed ^ 0x5348_5255_4241_444d) >= cover * 0.85 {
                continue;
            }
            if out.iter().any(|existing| {
                let dx = existing.cell_x - cx;
                let dz = existing.cell_z - cz;
                dx * dx + dz * dz < min_clear_cols2
            }) {
                continue;
            }

            let env = TreeEnvironment {
                lat_deg,
                lon_deg,
                temp_c: climate.temp_c,
                arid: effective_arid,
                elevation_m: elev,
                near_water: near_inland_water || near_ocean_shore,
            };
            let stand_seed = splitmix(seed ^ 0x5354_414e_4453_4545);
            let profile = select_shrub_profile(env, seed, stand_seed);
            let height_m = shrub_height_m(profile, env, slope_tan, seed);
            out.push(tier0::TreeInstance {
                profile,
                seed,
                lat_rad: lat,
                lon_rad: lon,
                elevation_m: elev,
                height_m,
                yaw_rad: hash01(seed ^ 0x5941_575f_5452_4545) * std::f32::consts::TAU,
                cell_x: cx,
                cell_z: cz,
            });
            emitted += 1;
        }
    }
}

fn track_sample<T>(
    sample: vearth_data::SourceSample<T>,
    complete: &std::sync::atomic::AtomicBool,
) -> Option<T> {
    if !sample.complete {
        complete.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    sample.value
}

const COARSE_HEIGHT_MEMO_LIMIT: usize = 8_192;

fn rounded_geometry_height(frame: &ChunkFrame, position: [f32; 3]) -> Option<(f32, f32)> {
    let p = DVec3::from_array(position.map(f64::from));
    let (_, _, h) = vearth_core::ellipsoid::ecef_to_geodetic(frame.local_to_ecef(p));
    if !h.is_finite() {
        return None;
    }
    let rounded = h as f32;
    let low = if f64::from(rounded) > h {
        rounded.next_down()
    } else {
        rounded
    };
    let high = if f64::from(rounded) < h {
        rounded.next_up()
    } else {
        rounded
    };
    Some((low, high))
}

fn include_coarse_geometry_height_range(
    mut range: (f32, f32),
    mesh: &MeshBuffers,
    mut height: impl FnMut([f32; 3]) -> Option<(f32, f32)>,
) -> (f32, f32) {
    // Flat-shaded triangles repeat positions with different appearance. The
    // inverse depends only on their exact stored bits and this batch's frame.
    // Keep every bounds fold in its original order, including signed zeros.
    let mut memo = rustc_hash::FxHashMap::with_capacity_and_hasher(
        mesh.vertices.len().min(N * N),
        Default::default(),
    );
    for vertex in &mesh.vertices {
        let key = vertex.pos.map(f32::to_bits);
        let bounds = if let Some(bounds) = memo.get(&key) {
            *bounds
        } else {
            let bounds = height(vertex.pos);
            if memo.len() < COARSE_HEIGHT_MEMO_LIMIT {
                memo.insert(key, bounds);
            }
            bounds
        };
        if let Some((low, high)) = bounds {
            range.0 = range.0.min(low);
            range.1 = range.1.max(high);
        }
    }
    range
}

fn include_geometry_height_range(
    mut range: (f32, f32),
    frame: &ChunkFrame,
    mesh: &MeshBuffers,
) -> (f32, f32) {
    if frame.addr.cell.level < tier0::BUILDINGS_MIN_LEVEL {
        // A curved globe mesh's local box combines unrelated extrema: its
        // corners can sit tens of kilometres above every actual vertex.
        // Physical LOD heights must not inherit those synthetic elevations.
        // Cache exact positions only within this batch; uncached positions
        // beyond the fixed entry budget still use the full inverse.
        return include_coarse_geometry_height_range(range, mesh, |position| {
            rounded_geometry_height(frame, position)
        });
    }
    let mut low = DVec3::splat(f64::INFINITY);
    let mut high = DVec3::splat(f64::NEG_INFINITY);
    for vertex in &mesh.vertices {
        let p = DVec3::from_array(vertex.pos.map(f64::from));
        low = low.min(p);
        high = high.max(p);
    }
    if !low.is_finite() {
        return range;
    }
    for i in 0..8 {
        let p = DVec3::new(
            if i & 1 == 0 { low.x } else { high.x },
            if i & 2 == 0 { low.y } else { high.y },
            if i & 4 == 0 { low.z } else { high.z },
        );
        let (_, _, h) = vearth_core::ellipsoid::ecef_to_geodetic(frame.local_to_ecef(p));
        range.0 = range.0.min(h as f32);
        range.1 = range.1.max(h as f32);
    }
    range
}

fn terrain_relief_m(source: &TerrainSurfaceData) -> f32 {
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    for z in 0..=N {
        for x in 0..=N {
            let incident = (z.saturating_sub(1)..=z.min(N - 1)).any(|cz| {
                (x.saturating_sub(1)..=x.min(N - 1))
                    .any(|cx| source.source_columns[cz] & (1 << cx) != 0)
            });
            let height = source.heights_m[z * (N + 1) + x];
            if incident && height.is_finite() {
                low = low.min(height);
                high = high.max(height);
            }
        }
    }
    if !low.is_finite() {
        return 0.0;
    }
    // Preserve finite metadata even for two finite source extrema whose
    // difference exceeds f32. Such relief already saturates LOD preference.
    (f64::from(high) - f64::from(low)).min(f64::from(f32::MAX)) as f32
}

struct SampledElevation<'a> {
    source: &'a dyn ElevationSource,
    complete: &'a std::sync::atomic::AtomicBool,
}

impl ElevationSource for SampledElevation<'_> {
    fn elevation_m(&self, lat: f64, lon: f64, pitch: f64) -> f32 {
        self.elevation_opt(lat, lon, pitch).unwrap_or(0.0)
    }

    fn elevation_opt(&self, lat: f64, lon: f64, pitch: f64) -> Option<f32> {
        track_sample(self.source.sample_elevation(lat, lon, pitch), self.complete)
    }
}

struct SampledColor<'a> {
    source: &'a dyn ColorSource,
    complete: &'a std::sync::atomic::AtomicBool,
}

impl ColorSource for SampledColor<'_> {
    fn month(&self) -> Option<u8> {
        self.source.month()
    }

    fn color(&self, lat: f64, lon: f64) -> Option<[u8; 3]> {
        track_sample(self.source.sample_color(lat, lon), self.complete)
    }

    fn color_detail(&self, lat: f64, lon: f64, pitch: f64) -> Option<[u8; 3]> {
        track_sample(
            self.source.sample_color_detail(lat, lon, pitch),
            self.complete,
        )
    }

    fn color_hr(&self, lat: f64, lon: f64, pitch: f64) -> Option<[u8; 3]> {
        track_sample(self.source.sample_color_hr(lat, lon, pitch), self.complete)
    }
}

pub fn generate_surface_cell(cell: CellId, sources: &Sources) -> SurfaceCell {
    generate(cell, sources, None)
}

/// Reuse the raw vector query acquired for this cell's source preparation.
/// `features` must cover `vector_query_bounds(cell)` with the same source
/// authority as `sources.vectors`; landmark ownership is still resolved here.
pub fn generate_surface_cell_with_features(
    cell: CellId,
    sources: &Sources,
    features: vearth_data::vectors::FeaturePack,
) -> SurfaceCell {
    generate(cell, sources, Some(features))
}

fn generate(
    cell: CellId,
    sources: &Sources,
    features: Option<vearth_data::vectors::FeaturePack>,
) -> SurfaceCell {
    let mut generation_profile = contracts::GenerationStageTimer::start();
    let frame0 = ChunkFrame::of(ChunkAddr { cell, k: 0 });
    let voxel = frame0.grid_scale;

    // Every sampled provider reports its own dependency status. A failure in
    // another cell must not poison this job, and an already tombstoned missing
    // dependency must not pass merely because its global counter is unchanged.
    let elevation_complete = std::sync::atomic::AtomicBool::new(true);
    let surface_complete = std::sync::atomic::AtomicBool::new(true);
    let imagery_complete = std::sync::atomic::AtomicBool::new(true);
    let elevation = SampledElevation {
        source: sources.elevation,
        complete: &elevation_complete,
    };
    let surface = sources.surface.map(|source| SampledElevation {
        source,
        complete: &surface_complete,
    });
    let imagery = sources.imagery.map(|source| SampledColor {
        source,
        complete: &imagery_complete,
    });
    let sources = &Sources {
        elevation: &elevation,
        surface: surface
            .as_ref()
            .map(|source| source as &dyn ElevationSource),
        imagery: imagery.as_ref().map(|source| source as &dyn ColorSource),
        vectors: sources.vectors,
    };

    // Resolve curated replacement footprints before loading vector geometry.
    // This lets the source pack discard ordinary landmark buildings once,
    // before any downstream extrusion, LiDAR massing, roofs, façades or night
    // lights can be derived from them.
    let lms_active = landmarks::active_for(cell, &frame0, &|lat, lon| {
        sources
            .elevation
            .elevation_m(lat, lon, voxel.y * SAMPLE_ZOOM_FACTOR)
    });

    let great_wall = crate::great_wall::Plan::for_frame(&frame0);

    // Vector features come first: the water mask decides whether terrain
    // sampling needs the margin ring for the flatten windows.
    let mut complete = true;
    let pack = match (sources.vectors, cell.level >= tier0::WATER_MIN_LEVEL) {
        (Some(vectors), true) => {
            let (lat0, lon0, half_e, half_n) = vector_query_bounds(cell);
            let mut pack = features.unwrap_or_else(|| vectors.features(lat0, lon0, half_e, half_n));
            complete = pack.complete;
            generation_profile.record_incomplete(0, cell.level, pack.complete);
            if lms_active.iter().any(|active| active.lm.suppress.buildings) {
                let parents = building_surface::composition_parents(&pack.buildings);
                let mut suppressed: Vec<bool> = pack
                    .buildings
                    .iter()
                    .map(|building| {
                        lms_active.iter().any(|active| {
                            active.replaces_source_building(building.seed, &building.rings)
                        })
                    })
                    .collect();
                // Keep suppression consistent between a parent building and its
                // contained parts so landmark footprints never erase a base
                // while leaving an inset upper part floating in mid-air.
                for (i, parent) in parents.into_iter().enumerate() {
                    if let Some(p) = parent
                        && suppressed[p]
                    {
                        suppressed[i] = true;
                    }
                }
                let mut idx = 0usize;
                pack.buildings.retain(|_| {
                    let keep = !suppressed[idx];
                    idx += 1;
                    keep
                });
            }
            if !great_wall.is_empty() {
                pack.buildings.retain(|building| {
                    !building
                        .location_rad
                        .is_some_and(|[lat, lon]| great_wall.replaces_building(lat, lon))
                });
            }
            if !pack.water.is_empty()
                && ((pack.bridge_authority && !pack.bridges.is_empty())
                    || pack.roads.iter().any(|r| r.is_bridge))
            {
                let mut kept = Vec::with_capacity(pack.buildings.len());
                for building in &pack.buildings {
                    if !tier0::is_over_water_bridge_structure(building, &pack) {
                        kept.push(true);
                    } else {
                        kept.push(false);
                    }
                }
                let mut keep_iter = kept.into_iter();
                pack.buildings.retain(|_| keep_iter.next().unwrap_or(true));
            }
            Some(pack)
        }
        _ => None,
    };
    // Night eligibility comes from the exact feature set that creates the
    // visible geometry. A separate zoom authority can disagree with it and is
    // therefore unsuitable for deciding whether a visible tower may light up.
    let night_eligible_ids: HashSet<u64> = pack
        .as_ref()
        .into_iter()
        .flat_map(|pack| &pack.buildings)
        .filter(|building| building.height_m - building.min_height_m >= NIGHT_LIGHT_MIN_HEIGHT_M)
        .map(|building| building.seed)
        .collect();
    // Water flattening, the cliff support stencil, geomorphology 5x5 halo,
    // and exact-tree roots may read outside the interior grid.
    let min_margin = if cell.level >= 13 { 2 } else { 1 };
    let margin = pack
        .as_ref()
        .map_or(min_margin, |pack| {
            elevation_margin_for_pack(pack, &frame0, cell.level)
        })
        .max(min_margin);

    generation_profile.checkpoint(0, cell.level);
    // Sample terrain heights on the (margin-expanded) column-corner grid of
    // the shared cell uv lattice. `uv_at` extrapolates the lattice exactly
    // (affine over dyadic bounds), so margin corners land on the identical
    // geographic points a neighboring cell samples for its own interior.
    let m = margin as i64;
    let nc = N + 2 * margin + 1; // corners per expanded edge
    let mut corner_h = vec![0f32; nc * nc];
    for gz in 0..nc {
        for gx in 0..nc {
            let (fx, fz) = (
                (gx as i64 - m) as f64 / N as f64,
                (gz as i64 - m) as f64 / N as f64,
            );
            let (lat, lon) = frame0.column_latlon(fx, fz);
            corner_h[gz * nc + gx] =
                sources
                    .elevation
                    .elevation_m(lat, lon, voxel.y * SAMPLE_ZOOM_FACTOR);
        }
    }
    let coast_index = pack
        .as_ref()
        .filter(|p| p.complete && cell.level >= tier0::WATER_MIN_LEVEL)
        .and_then(|p| OceanCoastIndex::build(&frame0, p, sources.elevation, margin, 160.0));
    if cell.level >= 13
        && let (Some(pack), Some(coast)) = (pack.as_ref(), coast_index.as_ref())
    {
        condition_coastal_elevation(
            &frame0,
            pack,
            coast,
            sources.elevation,
            margin,
            &mut corner_h,
        );
    }
    if !lms_active.is_empty() {
        for gz in 0..nc {
            for gx in 0..nc {
                let fx = (gx as i64 - m) as f64 / N as f64;
                let fz = (gz as i64 - m) as f64 / N as f64;
                let (lat, lon) = frame0.column_latlon(fx, fz);
                let point = vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, 0.0);
                for active in &lms_active {
                    if let Some((mx, _, mz)) = active.column_ecef(point, 0.0) {
                        if let Some((height, _)) =
                            active.flattened_terrain(mx, mz, corner_h[gz * nc + gx])
                        {
                            corner_h[gz * nc + gx] = height;
                        }
                    }
                }
            }
        }
    }
    // Local surface offset (curvature correction), interior corners only.
    let mut corner_off = [[0f32; N + 1]; N + 1];
    for gz in 0..=N {
        for gx in 0..=N {
            let (fx, fz) = (gx as f64 / N as f64, gz as f64 / N as f64);
            let (_, y_off) = frame0.column_surface(fx, fz);
            corner_off[gz][gx] = y_off as f32;
        }
    }
    // Geodetic per-column tops over the expanded grid (water flatten windows
    // read these; frame-independent, so levels match across cell borders).
    let nn = N + 2 * margin;
    let mut tops_geo = vec![0f32; nn * nn];
    for z in 0..nn {
        for x in 0..nn {
            tops_geo[z * nn + x] = 0.25
                * (corner_h[z * nc + x]
                    + corner_h[z * nc + x + 1]
                    + corner_h[(z + 1) * nc + x]
                    + corner_h[(z + 1) * nc + x + 1]);
        }
    }

    // Per-column terrain top, climate parameters, slope, and effective top.
    // Geodetic elevation stays invariant across LODs. Per-level vertical
    // exaggeration made adjacent cuts place the same mountain hundreds of
    // metres apart, exposing their otherwise-hidden cell-edge walls.
    // Tint jitter reads as speckle once voxels are ~kilometers; fade it.
    let jitter_scale = (100.0 / voxel.y).clamp(0.05, 1.0) as f32;
    let imagery_month = sources.imagery.and_then(|source| source.month());
    let mut cols = [[Col::EMPTY; N]; N];
    let mut height_range = (f32::INFINITY, f32::NEG_INFINITY);
    for z in 0..N {
        for x in 0..N {
            let (cz, cx) = (z + margin, x + margin);
            let h = tops_geo[cz * nn + cx];
            let off = 0.25
                * (corner_off[z][x]
                    + corner_off[z][x + 1]
                    + corner_off[z + 1][x]
                    + corner_off[z + 1][x + 1]);
            let dx = (corner_h[cz * nc + cx + 1] - corner_h[cz * nc + cx])
                .abs()
                .max((corner_h[(cz + 1) * nc + cx + 1] - corner_h[(cz + 1) * nc + cx]).abs());
            let dz = (corner_h[(cz + 1) * nc + cx] - corner_h[cz * nc + cx])
                .abs()
                .max((corner_h[(cz + 1) * nc + cx + 1] - corner_h[cz * nc + cx + 1]).abs());
            let mut local_min = f32::INFINITY;
            let mut local_max = f32::NEG_INFINITY;
            for rz in cz.saturating_sub(2)..=(cz + 2).min(nn - 1) {
                for rx in cx.saturating_sub(2)..=(cx + 2).min(nn - 1) {
                    let nearby = tops_geo[rz * nn + rx];
                    local_min = local_min.min(nearby);
                    local_max = local_max.max(nearby);
                }
            }
            let (lat, lon) =
                frame0.column_latlon((x as f64 + 0.5) / N as f64, (z as f64 + 0.5) / N as f64);
            let climate = climate_at(lat, lon, h);
            let col = Col {
                top: off + h,
                sea: if h < 0.0 { off } else { f32::NEG_INFINITY },
                elev: h,
                lat_deg: lat.to_degrees(),
                lon_deg: lon.to_degrees(),
                bathymetry: 0.0,
                landscape_variation: art_direction::landscape_variation(
                    lat.to_degrees(),
                    lon.to_degrees(),
                ),
                slope: (dx.max(dz) as f64 / voxel.x.max(1e-9)).atan() as f32,
                relief: local_max - local_min,
                climate,
                regional: crate::regional_landscape::resolve(lat, lon, h, climate, imagery_month),
                img: sources.imagery.and_then(|src| src.color(lat, lon)),
                img_detail: sources
                    .imagery
                    .and_then(|src| src.color_detail(lat, lon, voxel.y * SAMPLE_ZOOM_FACTOR)),
                img_hr: sources
                    .imagery
                    .and_then(|src| src.color_hr(lat, lon, voxel.y * SAMPLE_ZOOM_FACTOR)),
            };
            height_range = (height_range.0.min(h), height_range.1.max(h));
            cols[z][x] = col;
        }
    }

    // Some global elevation products contain landmark roofs and monuments
    // even though this channel is used as bare-earth terrain. Resolve clean
    // perimeter levels once in the landmark's canonical frame, then replace
    // only opted-in architectural footprints with a feathered level pad.
    // The exact same target later anchors the landmark mesh, preventing the DEM
    // pyramid/building from being rendered underneath a second copy.
    let mut flattened_terrain = false;
    if !lms_active.is_empty() {
        for z in 0..N {
            for x in 0..N {
                let point = frame0.local_to_ecef(DVec3::new(x as f64 + 0.5, 0.0, z as f64 + 0.5));
                for active in &lms_active {
                    let Some((mx, _, mz)) = active.column_ecef(point, voxel.x * 0.5) else {
                        continue;
                    };
                    let col = &mut cols[z][x];
                    if let Some((corrected, weight)) = active.flattened_terrain(mx, mz, col.elev) {
                        let delta = corrected - col.elev;
                        col.elev = corrected;
                        col.top += delta;
                        col.slope *= (1.0 - weight) as f32;
                        let (lat, lon) = frame0.column_latlon(
                            (x as f64 + 0.5) / N as f64,
                            (z as f64 + 0.5) / N as f64,
                        );
                        col.climate = climate_at(lat, lon, corrected);
                        col.regional = regional_landscape::resolve(
                            lat,
                            lon,
                            corrected,
                            col.climate,
                            imagery_month,
                        );
                        flattened_terrain = true;
                    }
                }
            }
        }
    }
    if flattened_terrain {
        height_range = (f32::INFINITY, f32::NEG_INFINITY);
        for col in cols.iter().flatten() {
            height_range = (height_range.0.min(col.elev), height_range.1.max(col.elev));
        }
    }

    // Grade road columns toward the smoothed
    // along-way DEM profile so roads climb hillsides instead of
    // stairstepping. Geodetic targets convert through the same off+h mapping
    // as terrain; `sea` stays derived from the raw DEM so grading
    // can never conjure ocean.
    let elev_en = {
        let (lat0, lon0) = frame0.column_latlon(0.5, 0.5);
        move |e: f64, n: f64| {
            let lat = lat0 + n / vearth_core::ellipsoid::MEAN_RADIUS;
            let lon = lon0 + e / (vearth_core::ellipsoid::MEAN_RADIUS * lat0.cos());
            sources
                .elevation
                .elevation_m(lat, lon, voxel.y * SAMPLE_ZOOM_FACTOR)
        }
    };
    let bridge_elev_en = {
        let (lat, lon) = frame0.column_latlon(0.5, 0.5);
        move |east: f64, north: f64| {
            let sample_lat = lat + north / vearth_core::ellipsoid::MEAN_RADIUS;
            let sample_lon = lon + east / (vearth_core::ellipsoid::MEAN_RADIUS * lat.cos());
            let raw = sources.elevation.elevation_m(
                sample_lat,
                sample_lon,
                crate::datum_pitch_m(sample_lat),
            );
            raw
        }
    };
    let mut road_surface_corners = None;
    if let Some(pack) = &pack
        && let Some(mut grades) = tier0::road_surface_grades(pack, &frame0, cell.level, &elev_en)
    {
        // Apply architectural ground corrections after along-way smoothing.
        // Otherwise the raw DEM road profile can restore roofs over cleared
        // landmark pads. Evaluate the shared geographic lattice so the same
        // correction reaches roads, terrain, and neighboring cell borders.
        let correct_target = |fx: f64, fz: f64, target: &mut (f32, f32)| {
            if target.0 == 0.0 {
                return;
            }
            let (lat, lon) = frame0.column_latlon(fx, fz);
            for active in &lms_active {
                if let Some((mx, mz)) = active.column_at(lat, lon, 0.0)
                    && let Some((height, _)) = active.flattened_terrain(mx, mz, target.1)
                {
                    target.1 = height;
                }
            }
        };
        if !lms_active.is_empty() {
            for z in 0..N {
                for x in 0..N {
                    correct_target(
                        (x as f64 + 0.5) / N as f64,
                        (z as f64 + 0.5) / N as f64,
                        &mut grades.columns[z][x],
                    );
                }
            }
            for z in 0..=N {
                for x in 0..=N {
                    correct_target(
                        x as f64 / N as f64,
                        z as f64 / N as f64,
                        &mut grades.corners[z][x],
                    );
                }
            }
        }
        for z in 0..N {
            for x in 0..N {
                let (w, target) = grades.columns[z][x];
                if w > 0.0 {
                    let col = &mut cols[z][x];
                    let delta = (target - col.elev).clamp(-15.0, 15.0) * w;
                    col.elev += delta;
                    col.top += delta;
                }
            }
        }
        road_surface_corners = Some(grades.corners);
    }

    // Activate curated landmark models whose footprint can touch
    // this cell, then resolve each column's model-space coordinates once.
    // These horizontal contexts only classify semantic exclusions and bounds.
    let mut lm_hits: Vec<Vec<&'static landmarks::Landmark>> = Vec::new();
    if !lms_active.is_empty() {
        lm_hits = vec![Vec::new(); N * N];
        for z in 0..N {
            for x in 0..N {
                let point = frame0.local_to_ecef(DVec3::new(x as f64 + 0.5, 0.0, z as f64 + 0.5));
                for a in &lms_active {
                    if a.excludes_source_at(point, voxel.x * 0.5) {
                        lm_hits[z * N + x].push(a.lm);
                    }
                }
            }
        }
    }

    // Roof authority samples only source buildings. The roughness gate rejects
    // canopy and roof-edge discontinuities before the per-building verdict.
    let surf_sampler = sources
        .surface
        .filter(|_| cell.level >= SURFACE_MIN_LEVEL)
        .map(|surf| {
            let hint = voxel.y * SAMPLE_ZOOM_FACTOR;
            let ring = voxel.x * 0.35;
            move |lat: f64, lon: f64| -> Option<f32> {
                const ROUGH_MAX_M: f32 = 4.0;
                let center = surf.elevation_opt(lat, lon, hint)?;
                let (mut lo, mut hi) = (center, center);
                let dlat = ring / vearth_core::ellipsoid::MEAN_RADIUS;
                let dlon = ring / (vearth_core::ellipsoid::MEAN_RADIUS * lat.cos().max(1e-6));
                for (sa, so) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                    // A NoData hole inside the ring is crown-shaped too
                    // (water-classified points under leaves).
                    let s = surf.elevation_opt(lat + sa * dlat, lon + so * dlon, hint)?;
                    lo = lo.min(s);
                    hi = hi.max(s);
                }
                (hi - lo <= ROUGH_MAX_M).then_some(center)
            }
        });
    let curated_near = cell_may_intersect_flower_destination(cell, &frame0);
    // Vector overlay, where enabled by source or where a
    // compact exact-site registry shape needs a visual-only fallback.
    generation_profile.checkpoint(1, cell.level);
    let overlay = pack
        .as_ref()
        .map(|pack| {
            let sparse_elevations = std::cell::RefCell::new(HashMap::new());
            let elev_geo = |x: i32, z: i32| {
                let gx = x + margin as i32;
                let gz = z + margin as i32;
                if (0..nn as i32).contains(&gx) && (0..nn as i32).contains(&gz) {
                    return tops_geo[gz as usize * nn + gx as usize];
                }
                // Exact neighboring roots can test a cliff stencil beyond
                // their admitted elevation margin. Sample only those columns
                // and keep the same corner average as interior columns.
                *sparse_elevations
                    .borrow_mut()
                    .entry((x, z))
                    .or_insert_with(|| {
                        [(0, 0), (1, 0), (0, 1), (1, 1)]
                            .into_iter()
                            .map(|(dx, dz)| {
                                let (lat, lon) = frame0.column_latlon(
                                    f64::from(x + dx) / N as f64,
                                    f64::from(z + dz) / N as f64,
                                );
                                sources.elevation.elevation_m(
                                    lat,
                                    lon,
                                    voxel.y * SAMPLE_ZOOM_FACTOR,
                                )
                            })
                            .sum::<f32>()
                            * 0.25
                    })
            };
            let surface_sampler = surf_sampler.as_ref().map(|at| tier0::SurfaceSampler {
                at: at as &dyn Fn(f64, f64) -> Option<f32>,
            });
            let height_eligible = |seed: u64| night_eligible_ids.contains(&seed);
            let night_eligible: Option<&dyn Fn(u64) -> bool> =
                Some(&height_eligible as &dyn Fn(u64) -> bool);
            let source_tree_columns = std::array::from_fn(|z| {
                (0..N).fold(0_u32, |mask, x| {
                    let unchanged =
                        (cols[z][x].elev - tops_geo[(z + margin) * nn + x + margin]).abs() < 1.0e-3;
                    let landmark = !lm_hits.is_empty() && !lm_hits[z * N + x].is_empty();
                    if unchanged && !landmark && cols[z][x].top > cols[z][x].sea {
                        mask | (1 << x)
                    } else {
                        mask
                    }
                })
            });
            let tree_ground = terrain_surface::SourceTreeGround::new(
                frame0,
                &corner_h,
                margin,
                source_tree_columns,
                sources.elevation,
            );
            let root_elevation = |lat, lon| tree_ground.elevation_at(lat, lon);
            tier0::build_overlay_with_tree_ground(
                cell,
                &frame0,
                pack,
                &elev_geo,
                margin,
                surface_sampler.as_ref(),
                None,
                night_eligible,
                Some(&root_elevation),
            )
        })
        .or_else(|| curated_near.then(tier0::CellOverlay::empty));
    // Landmark suppression, per-column half: roads and trees clear
    // where the model's footprint covers them (approach roads legitimately
    // continue beyond the bbox). Buildings are handled earlier and as whole
    // source features: the vector pack discards every ordinary footprint that
    // intersects a landmark replacement zone before massing, roofs, facades,
    // LiDAR or night-light channels can be derived from it. That decision is
    // therefore identical in every cell and cannot leave chopped fragments at
    // landmark or cell boundaries.
    let mut overlay = overlay;
    if let Some(overlay) = &mut overlay
        && curated_near
    {
        apply_curated_flower_destinations(cell, &frame0, overlay, &cols);
    }
    if let (Some(ov), false) = (&mut overlay, lm_hits.is_empty()) {
        for z in 0..N {
            for x in 0..N {
                for h in &lm_hits[z * N + x] {
                    if h.suppress.roads {
                        ov.cols[z][x].road = None;
                    }
                }
            }
        }
    }
    // Mapped coastlines own ocean classification; complete inland source coverage
    // keeps below-sea depressions dry. The direct water builder owns water levels.
    if let Some(ov) = &overlay {
        for z in 0..N {
            for x in 0..N {
                let col = &mut cols[z][x];
                if ov.cols[z][x].ocean {
                    col.sea = col.top - col.elev;
                } else if complete {
                    col.sea = f32::NEG_INFINITY;
                }
            }
        }
    }
    // Terrain geometry has already decided which columns are genuinely
    // ocean (including OSM-carved coast and complete-pack polders). Only
    // those columns pay for the extra fixed-level sample; ordinary land
    // generation keeps its previous sampling cost.
    for z in 0..N {
        for x in 0..N {
            let col = &mut cols[z][x];
            if col.sea > f32::NEG_INFINITY && cell.level >= WATER_BATHYMETRY_MIN_LEVEL {
                let (lat, lon) =
                    frame0.column_latlon((x as f64 + 0.5) / N as f64, (z as f64 + 0.5) / N as f64);
                col.bathymetry =
                    (-sources
                        .elevation
                        .elevation_m(lat, lon, WATER_BATHYMETRY_SAMPLE_M))
                    .max(0.0);
            } else {
                col.bathymetry = (-col.elev).max(0.0);
            }
        }
    }

    if let Some(overlay) = &mut overlay {
        resolve_crop_catalog(overlay, &frame0, &cols);
    }
    generation_profile.checkpoint(2, cell.level);
    // Apply crack-free 3D geomorphology & micro-hydrology relief (jointed cliff
    // slabs, mountain gullies/couloirs, cliff-base talus fans, coastal sea-cliffs,
    // emergent riparian gravel bars, and aerodynamic erg sand dunes) under a strict
    // deterministic protection mask before shading normals and triangles are built.
    let mut corner_geomorph: Option<Box<[cliff_relief::GeomorphSample; (N + 1) * (N + 1)]>> = None;
    if cell.level >= 11 && !flattened_terrain {
        let spacing_m = frame0.grid_scale.x.max(frame0.grid_scale.z) as f32;
        if spacing_m < 145.0 {
            let allow_cliff_detail = cell.level >= 13 && spacing_m < 48.0;
            let (lat0, lon0) = frame0.column_latlon(0.5, 0.5);
            let chunk_climate = climate_at(lat0, lon0, 0.0);
            let chunk_hyper_arid = chunk_climate.arid >= 0.72 && chunk_climate.temp_c >= 8.5;
            let chunk_may_have_erg = chunk_hyper_arid
                || [(0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
                    .into_iter()
                    .any(|(fx, fz)| {
                        let (clat, clon) = frame0.column_latlon(fx, fz);
                        desert_weights(clat.to_degrees(), clon.to_degrees()).erg_dune > 1e-4
                    });
            let has_arid_sand_polys = pack
                .as_ref()
                .is_some_and(|p| p.ground.iter().any(|(k, _)| *k == tier0::GroundKind::Sand))
                && chunk_climate.arid >= 0.55;
            if allow_cliff_detail || chunk_may_have_erg || has_arid_sand_polys {
                let mut geomorph_grid =
                    Box::new([cliff_relief::GeomorphSample::default(); (N + 1) * (N + 1)]);
                let raw_h = corner_h.clone();
                let raw_at = |x: i32, z: i32| {
                    let cx = (x + margin as i32).clamp(0, nc as i32 - 1) as usize;
                    let cz = (z + margin as i32).clamp(0, nc as i32 - 1) as usize;
                    raw_h[cz * nc + cx]
                };
                let span = (spacing_m * 2.0).max(0.5);
                let point_seg_d2 = |p: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
                    let dx = b[0] - a[0];
                    let dy = b[1] - a[1];
                    let len2 = dx * dx + dy * dy;
                    if len2 <= 1e-12 {
                        return (p[0] - a[0]).hypot(p[1] - a[1]).powi(2);
                    }
                    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
                    let qx = a[0] + t * dx;
                    let qy = a[1] + t * dy;
                    (p[0] - qx).powi(2) + (p[1] - qy).powi(2)
                };
                let point_rings_dist =
                    |p: [f32; 2], rings: &vearth_data::vectors::Rings, max_d: f32| -> Option<f32> {
                        let mut inside = false;
                        let mut min_d2 = f32::INFINITY;
                        let max_d2 = max_d * max_d;
                        for ring in rings {
                            if ring.len() < 2 {
                                continue;
                            }
                            for i in 0..ring.len() {
                                let a = ring[i];
                                let b = ring[(i + 1) % ring.len()];
                                if (a[1] > p[1]) != (b[1] > p[1]) {
                                    let t = (p[1] - a[1]) / (b[1] - a[1]);
                                    if p[0] < a[0] + t * (b[0] - a[0]) {
                                        inside = !inside;
                                    }
                                }
                                let d2 = point_seg_d2(p, a, b);
                                if d2 < min_d2 {
                                    min_d2 = d2;
                                }
                            }
                        }
                        if inside {
                            Some(0.0)
                        } else if min_d2 <= max_d2 {
                            Some(min_d2.sqrt())
                        } else {
                            None
                        }
                    };
                let rings_bbox = |rings: &vearth_data::vectors::Rings| -> [f64; 4] {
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
                };
                let pts_bbox = |pts: &[[f32; 2]]| -> [f64; 4] {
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
                };
                let point_rings_interior_edge_dist =
                    |p: [f32; 2], rings: &vearth_data::vectors::Rings| -> Option<f32> {
                        let mut inside = false;
                        let mut min_d2 = f32::INFINITY;
                        for ring in rings {
                            if ring.len() < 2 {
                                continue;
                            }
                            for i in 0..ring.len() {
                                let a = ring[i];
                                let b = ring[(i + 1) % ring.len()];
                                if (a[1] > p[1]) != (b[1] > p[1]) {
                                    let t = (p[1] - a[1]) / (b[1] - a[1]);
                                    if p[0] < a[0] + t * (b[0] - a[0]) {
                                        inside = !inside;
                                    }
                                }
                                let d2 = point_seg_d2(p, a, b);
                                if d2 < min_d2 {
                                    min_d2 = d2;
                                }
                            }
                        }
                        inside.then(|| min_d2.sqrt())
                    };
                struct CliffFeatureIndex<'a> {
                    road_grid: built_surface::SpatialAabbGrid<8>,
                    bldg_grid: built_surface::SpatialAabbGrid<8>,
                    urban_ground_rings: Vec<&'a vearth_data::vectors::Rings>,
                    urban_ground_grid: built_surface::SpatialAabbGrid<8>,
                    sand_ground_rings: Vec<&'a vearth_data::vectors::Rings>,
                    sand_ground_grid: built_surface::SpatialAabbGrid<8>,
                    water_grid: built_surface::SpatialAabbGrid<8>,
                    wc_grid: built_surface::SpatialAabbGrid<8>,
                }
                let mut cliff_index: Option<CliffFeatureIndex<'_>> = None;
                let has_inland_riparian = pack.as_ref().is_some_and(|p| {
                    !p.watercourses.is_empty()
                        || p.water
                            .iter()
                            .any(|w| w.kind != vearth_data::vectors::WaterRegionKind::Ocean)
                });

                for z in -(margin as i32)..=(N as i32 + margin as i32) {
                    for x in -(margin as i32)..=(N as i32 + margin as i32) {
                        let idx = (z + margin as i32) as usize * nc + (x + margin as i32) as usize;
                        let elev = raw_h[idx];
                        if !elev.is_finite() || elev <= 0.5 {
                            continue;
                        }
                        let hl = raw_at(x - 1, z);
                        let hr = raw_at(x + 1, z);
                        let hd = raw_at(x, z - 1);
                        let hu = raw_at(x, z + 1);
                        if !(hl.is_finite() && hr.is_finite() && hd.is_finite() && hu.is_finite()) {
                            continue;
                        }
                        // Clamp synthetic open-sea sentinels (`<= -29 m`) to 0 m so
                        // flat coastlines never compute fake 60–82° slopes or trigger
                        // coastal sea-cliff notches on gentle beaches.
                        let land_nb = |v: f32| if v <= -29.0 { 0.0 } else { v };
                        let hl = land_nb(hl);
                        let hr = land_nb(hr);
                        let hd = land_nb(hd);
                        let hu = land_nb(hu);
                        let gx = (hr - hl) / span;
                        let gz = (hu - hd) / span;
                        let slope_tan = gx.hypot(gz);

                        // Compute 5-pt Laplacian and uphill steepness before scanning vector
                        // features so flat non-riparian corners skip all O(N) feature checks.
                        let laplacian_m = (hl + hr + hd + hu) * 0.25 - elev;
                        let mut uphill_steep_tan = slope_tan;
                        for nb_h in [hl, hr, hd, hu] {
                            if nb_h > elev {
                                let step_tan = (nb_h - elev) / spacing_m.max(0.5);
                                uphill_steep_tan = uphill_steep_tan.max(step_tan);
                            }
                        }
                        let can_steep_or_talus = allow_cliff_detail
                            && (slope_tan > 0.28
                                || (slope_tan > 0.14
                                    && elev > 20.0
                                    && laplacian_m > 0.0
                                    && uphill_steep_tan > 0.48));
                        let can_gravel_bar = allow_cliff_detail
                            && slope_tan < 0.14
                            && spacing_m < 28.0
                            && has_inland_riparian;
                        let can_erg_dune = (chunk_may_have_erg || has_arid_sand_polys)
                            && spacing_m < 145.0
                            && elev > 8.0
                            && slope_tan < 0.85;
                        if !can_steep_or_talus && !can_gravel_bar && !can_erg_dune {
                            continue;
                        }

                        // Compute strict deterministic protection mask (0.0 on roads + 3x3
                        // feather, buildings + 4m buffer, water/watercourses + 2.5m shore
                        // buffer, flattened landmarks), a wider pure-vector erg dune feather
                        // (`erg_protect_mask`, 36..52 m cubic falloff so desert highways sit
                        // on gently sloping sand with zero vertical trenches), plus nearest
                        // river distance.
                        let mut protect_mask = 1.0f32;
                        let mut erg_protect_mask = 1.0f32;
                        let mut river_dist_m = f32::INFINITY;
                        let mut sand_poly_interior = 0.0f32;

                        // Interior road-grade 3x3 feather check.
                        if let Some(grades) = road_surface_corners.as_ref() {
                            let mut max_rw = 0.0f32;
                            for dz in -1i32..=1 {
                                for dx in -1i32..=1 {
                                    let rx = x + dx;
                                    let rz = z + dz;
                                    if (0..=N as i32).contains(&rx) && (0..=N as i32).contains(&rz)
                                    {
                                        let w = grades[rz as usize][rx as usize].0;
                                        let ring_scale =
                                            if dx == 0 && dz == 0 { 1.0 } else { 0.85 };
                                        max_rw = max_rw.max(w * ring_scale);
                                    }
                                }
                            }
                            if max_rw > 0.05 {
                                protect_mask *= (1.0 - max_rw * 1.25).clamp(0.0, 1.0);
                            }
                        }

                        let (surface, _) =
                            frame0.column_surface(x as f64 / N as f64, z as f64 / N as f64);
                        let (lat, lon) = vearth_core::ellipsoid::surface_latlon_along(surface);
                        let up = vearth_core::ellipsoid::geodetic_normal(surface);
                        let ecef = surface + up * f64::from(elev);
                        if protect_mask > 1e-4
                            && let Some(pack) = pack.as_ref()
                        {
                            let index = cliff_index.get_or_insert_with(|| {
                                let road_bounds = pack
                                    .roads
                                    .iter()
                                    .map(|r| {
                                        let bb = pts_bbox(&r.pts);
                                        let hw = f64::from(r.width_m() * 0.5);
                                        [bb[0] - hw, bb[1] - hw, bb[2] + hw, bb[3] + hw]
                                    })
                                    .collect();
                                let bldg_bounds = pack
                                    .buildings
                                    .iter()
                                    .map(|b| rings_bbox(&b.rings))
                                    .collect();
                                let mut urban_ground_rings = Vec::new();
                                let mut urban_ground_bounds = Vec::new();
                                let mut sand_ground_rings = Vec::new();
                                let mut sand_ground_bounds = Vec::new();
                                for (kind, rings) in &pack.ground {
                                    if matches!(
                                        kind,
                                        tier0::GroundKind::Urban
                                            | tier0::GroundKind::Paved
                                            | tier0::GroundKind::Farmyard
                                            | tier0::GroundKind::RailwayArea
                                            | tier0::GroundKind::AirportArea
                                            | tier0::GroundKind::RunwayArea
                                    ) {
                                        urban_ground_rings.push(rings);
                                        urban_ground_bounds.push(rings_bbox(rings));
                                    } else if has_arid_sand_polys
                                        && *kind == tier0::GroundKind::Sand
                                    {
                                        sand_ground_rings.push(rings);
                                        sand_ground_bounds.push(rings_bbox(rings));
                                    }
                                }
                                let water_bounds =
                                    pack.water.iter().map(|w| rings_bbox(&w.rings)).collect();
                                let wc_bounds = pack
                                    .watercourses
                                    .iter()
                                    .map(|wc| {
                                        let bb = rings_bbox(&wc.paths);
                                        let hw = f64::from(wc.width_m * 0.5);
                                        [bb[0] - hw, bb[1] - hw, bb[2] + hw, bb[3] + hw]
                                    })
                                    .collect();
                                CliffFeatureIndex {
                                    road_grid: built_surface::SpatialAabbGrid::new(road_bounds),
                                    bldg_grid: built_surface::SpatialAabbGrid::new(bldg_bounds),
                                    urban_ground_rings,
                                    urban_ground_grid: built_surface::SpatialAabbGrid::new(
                                        urban_ground_bounds,
                                    ),
                                    sand_ground_rings,
                                    sand_ground_grid: built_surface::SpatialAabbGrid::new(
                                        sand_ground_bounds,
                                    ),
                                    water_grid: built_surface::SpatialAabbGrid::new(water_bounds),
                                    wc_grid: built_surface::SpatialAabbGrid::new(wc_bounds),
                                }
                            });
                            let dlon = (lon - lon0 + std::f64::consts::PI)
                                .rem_euclid(std::f64::consts::TAU)
                                - std::f64::consts::PI;
                            let pt = [
                                (dlon * lat0.cos() * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
                                ((lat - lat0) * vearth_core::ellipsoid::MEAN_RADIUS) as f32,
                            ];
                            let px = f64::from(pt[0]);
                            let py = f64::from(pt[1]);
                            if can_erg_dune && !index.sand_ground_rings.is_empty() {
                                index.sand_ground_grid.for_each_within(px, py, 0.5, |si| {
                                    if let Some(edge_d) = point_rings_interior_edge_dist(
                                        pt,
                                        index.sand_ground_rings[si],
                                    ) {
                                        sand_poly_interior =
                                            sand_poly_interior.max(smoothstep01(edge_d / 28.0));
                                        if sand_poly_interior >= 1.0 {
                                            return false;
                                        }
                                    }
                                    true
                                });
                            }
                            // On flat corners, only riparian gravel bars (within 26 m of inland
                            // water) or active erg dunes can produce non-zero output. Check first
                            // to skip all road/building/urban scans across flat city grids.
                            if !can_steep_or_talus && !can_erg_dune {
                                let near_riparian =
                                    index.water_grid.any_within(px, py, 26.0, |wi| {
                                        pack.water[wi].kind
                                            != vearth_data::vectors::WaterRegionKind::Ocean
                                    }) || index.wc_grid.any_within(px, py, 26.0, |_| true);
                                if !near_riparian {
                                    continue;
                                }
                            }
                            // Constant metric radii for erg dune feathering so adjacent cells
                            // evaluate identical smooth cubic falloffs across shared seams.
                            const ERG_ROAD_INNER_M: f32 = 8.0;
                            const ERG_ROAD_OUTER_M: f32 = 52.0;
                            const ERG_BLDG_INNER_M: f32 = 4.0;
                            const ERG_BLDG_OUTER_M: f32 = 40.0;
                            const ERG_WATER_INNER_M: f32 = 4.0;
                            const ERG_WATER_OUTER_M: f32 = 44.0;
                            // Road 3x3 spacing feather (pure vector distance works identically across seams).
                            let road_pad = (spacing_m * 1.5).max(3.0);
                            let road_search = if can_erg_dune {
                                road_pad.max(ERG_ROAD_OUTER_M)
                            } else {
                                road_pad
                            };
                            index
                                .road_grid
                                .for_each_within(px, py, f64::from(road_search), |ri| {
                                    let road = &pack.roads[ri];
                                    let half_w = road.width_m() * 0.5;
                                    let outer = half_w + road_search;
                                    let outer2 = outer * outer;
                                    for seg in road.pts.windows(2) {
                                        let d2 = point_seg_d2(pt, seg[0], seg[1]);
                                        if d2 <= outer2 {
                                            let d = d2.sqrt();
                                            let edge_d = d - half_w;
                                            if edge_d <= road_pad {
                                                let t = (edge_d / road_pad).clamp(0.0, 1.0);
                                                protect_mask =
                                                    protect_mask.min(t * t * (3.0 - 2.0 * t));
                                            }
                                            if can_erg_dune && edge_d <= ERG_ROAD_OUTER_M {
                                                let te = ((edge_d - ERG_ROAD_INNER_M)
                                                    / (ERG_ROAD_OUTER_M - ERG_ROAD_INNER_M))
                                                    .clamp(0.0, 1.0);
                                                erg_protect_mask = erg_protect_mask.min(
                                                    cliff_relief::planar_ramp_asym(te, 0.16, 0.16),
                                                );
                                            }
                                            if protect_mask <= 1e-4 {
                                                return false;
                                            }
                                        }
                                    }
                                    protect_mask > 1e-4
                                });
                            // Building + 4 m buffer (plus smooth 4..40 m erg dune feather).
                            if protect_mask > 1e-4 {
                                if can_erg_dune {
                                    index.bldg_grid.for_each_within(
                                        px,
                                        py,
                                        f64::from(ERG_BLDG_OUTER_M),
                                        |bi| {
                                            if let Some(d) = point_rings_dist(
                                                pt,
                                                &pack.buildings[bi].rings,
                                                ERG_BLDG_OUTER_M,
                                            ) {
                                                if d <= ERG_BLDG_INNER_M {
                                                    protect_mask = 0.0;
                                                    erg_protect_mask = 0.0;
                                                    return false;
                                                }
                                                let te = ((d - ERG_BLDG_INNER_M)
                                                    / (ERG_BLDG_OUTER_M - ERG_BLDG_INNER_M))
                                                    .clamp(0.0, 1.0);
                                                erg_protect_mask = erg_protect_mask
                                                    .min(te * te * (3.0 - 2.0 * te));
                                            }
                                            protect_mask > 1e-4
                                        },
                                    );
                                } else if index.bldg_grid.any_within(px, py, 4.0, |bi| {
                                    point_rings_dist(pt, &pack.buildings[bi].rings, 4.0).is_some()
                                }) {
                                    protect_mask = 0.0;
                                }
                            }
                            // Detailed urban/paved/transport ground polygons + 4 m seam-safe feather
                            // (plus smooth 4..40 m erg dune feather).
                            if protect_mask > 1e-4 {
                                let urban_search =
                                    if can_erg_dune { ERG_BLDG_OUTER_M } else { 4.0 };
                                index.urban_ground_grid.for_each_within(
                                    px,
                                    py,
                                    f64::from(urban_search),
                                    |ui| {
                                        let rings = index.urban_ground_rings[ui];
                                        if let Some(d) = point_rings_dist(pt, rings, urban_search) {
                                            if d <= 1.5 {
                                                protect_mask = 0.0;
                                                erg_protect_mask = 0.0;
                                                return false;
                                            }
                                            if d <= 4.0 {
                                                let t = ((d - 1.5) / 2.5).clamp(0.0, 1.0);
                                                protect_mask =
                                                    protect_mask.min(t * t * (3.0 - 2.0 * t));
                                            }
                                            if can_erg_dune {
                                                let te = ((d - ERG_BLDG_INNER_M)
                                                    / (ERG_BLDG_OUTER_M - ERG_BLDG_INNER_M))
                                                    .clamp(0.0, 1.0);
                                                erg_protect_mask = erg_protect_mask
                                                    .min(te * te * (3.0 - 2.0 * te));
                                            }
                                        }
                                        protect_mask > 1e-4
                                    },
                                );
                            }
                            // Water polygons + 2.5 m shore buffer (and inland river bank distance,
                            // plus smooth 4..44 m erg dune feather).
                            if protect_mask > 1e-4 {
                                let water_search = if can_erg_dune {
                                    ERG_WATER_OUTER_M
                                } else {
                                    26.0
                                };
                                index.water_grid.for_each_within(
                                    px,
                                    py,
                                    f64::from(water_search),
                                    |wi| {
                                        let w = &pack.water[wi];
                                        let search_r = if can_erg_dune {
                                            ERG_WATER_OUTER_M
                                        } else if w.kind
                                            != vearth_data::vectors::WaterRegionKind::Ocean
                                        {
                                            26.0
                                        } else {
                                            2.5
                                        };
                                        if let Some(d) = point_rings_dist(pt, &w.rings, search_r) {
                                            if d <= 2.5 {
                                                protect_mask = 0.0;
                                                erg_protect_mask = 0.0;
                                                return false;
                                            }
                                            if can_erg_dune {
                                                let te = ((d - ERG_WATER_INNER_M)
                                                    / (ERG_WATER_OUTER_M - ERG_WATER_INNER_M))
                                                    .clamp(0.0, 1.0);
                                                erg_protect_mask = erg_protect_mask
                                                    .min(te * te * (3.0 - 2.0 * te));
                                            }
                                            if w.kind
                                                != vearth_data::vectors::WaterRegionKind::Ocean
                                                && d <= 26.0
                                            {
                                                river_dist_m = river_dist_m.min(d);
                                            }
                                        }
                                        true
                                    },
                                );
                            }
                            // Watercourses + 2.5 m shore buffer & riparian distance up to 26 m
                            // (plus smooth 4..44 m erg dune feather).
                            if protect_mask > 1e-4 {
                                let wc_search = if can_erg_dune {
                                    ERG_WATER_OUTER_M
                                } else {
                                    26.0
                                };
                                index.wc_grid.for_each_within(
                                    px,
                                    py,
                                    f64::from(wc_search),
                                    |wci| {
                                        let wc = &pack.watercourses[wci];
                                        let half_w = wc.width_m * 0.5;
                                        let max_d = half_w + wc_search;
                                        let max_d2 = max_d * max_d;
                                        for path in &wc.paths {
                                            for seg in path.windows(2) {
                                                let d2 = point_seg_d2(pt, seg[0], seg[1]);
                                                if d2 <= max_d2 {
                                                    let bank_d = (d2.sqrt() - half_w).max(0.0);
                                                    if bank_d <= 2.5 {
                                                        protect_mask = 0.0;
                                                        erg_protect_mask = 0.0;
                                                        return false;
                                                    }
                                                    if can_erg_dune {
                                                        let te = ((bank_d - ERG_WATER_INNER_M)
                                                            / (ERG_WATER_OUTER_M
                                                                - ERG_WATER_INNER_M))
                                                            .clamp(0.0, 1.0);
                                                        erg_protect_mask = erg_protect_mask
                                                            .min(te * te * (3.0 - 2.0 * te));
                                                    }
                                                    if bank_d <= 26.0 {
                                                        river_dist_m = river_dist_m.min(bank_d);
                                                    }
                                                }
                                            }
                                        }
                                        true
                                    },
                                );
                            }
                        }
                        if protect_mask <= 1e-4 {
                            continue;
                        }
                        let erg_dune_strength = if can_erg_dune {
                            cliff_relief::erg_dune_region_strength(
                                ecef,
                                elev,
                                slope_tan,
                                sand_poly_interior,
                            )
                        } else {
                            0.0
                        };
                        if !can_steep_or_talus
                            && erg_dune_strength <= 1e-4
                            && !(2.5..=26.0).contains(&river_dist_m)
                        {
                            continue;
                        }

                        // 5x5 min elevation for coastal sea-cliff detection (clamp
                        // synthetic `-30 m` sea sentinels to `0.0 m`).
                        let mut min_5x5_m = elev;
                        for dz in -2i32..=2 {
                            for dx in -2i32..=2 {
                                let v = raw_at(x + dx, z + dz);
                                if v.is_finite() {
                                    min_5x5_m = min_5x5_m.min(if v <= -29.0 { 0.0 } else { v });
                                }
                            }
                        }

                        let grad_ecef =
                            frame0.x_axis * f64::from(gx) + frame0.z_axis * f64::from(gz);
                        let horiz_grad = grad_ecef - up * grad_ecef.dot(up);
                        let downhill = if horiz_grad.length_squared() > 1e-8 {
                            -horiz_grad.normalize()
                        } else {
                            DVec3::ZERO
                        };

                        let sample = cliff_relief::geomorph_sample(cliff_relief::GeomorphInput {
                            ecef_pos: ecef,
                            up,
                            downhill,
                            raw_slope_tan: slope_tan,
                            elev_m: elev,
                            spacing_m,
                            laplacian_m,
                            uphill_steep_tan,
                            min_5x5_m,
                            river_dist_m,
                            protect_mask,
                            erg_protect_mask,
                            erg_dune_strength,
                        });
                        if sample.disp_m != 0.0 {
                            corner_h[idx] = elev + sample.disp_m;
                        }
                        if (0..=N as i32).contains(&x) && (0..=N as i32).contains(&z) {
                            geomorph_grid[z as usize * (N + 1) + x as usize] = sample;
                        }
                    }
                }
                corner_geomorph = Some(geomorph_grid);
            }
        }
    }
    let water_catalog = water_catalog::Candidates::for_frame(&frame0);
    let terrain_shading = terrain_appearance::sample_with_geomorph(
        &frame0,
        sources,
        pack.as_ref(),
        &corner_h,
        margin,
        corner_geomorph.as_deref(),
        Some(&water_catalog),
    );
    let mut terrain = TerrainSurfaceData {
        heights_m: Box::new(std::array::from_fn(|i| {
            let (x, z) = (i % (N + 1), i / (N + 1));
            let source = corner_h[(z + margin) * nc + x + margin];
            road_surface_corners.as_ref().map_or(source, |grades| {
                let (weight, target) = grades[z][x];
                source + (target - source).clamp(-15.0, 15.0) * weight
            })
        })),
        shading: Some(terrain_shading),
        source_columns: [u32::MAX; N],
    };
    let appearance = std::array::from_fn(|z| {
        std::array::from_fn(|x| {
            let col = &cols[z][x];
            let jitter = hash01(cell, x as u32, z as u32);
            let value = if let Some(flora) = overlay.as_ref().and_then(|o| o.cols[z][x].flora) {
                field_surface_appearance(flora, col, cell, x, z)
            } else if let Some(ground) = overlay.as_ref().and_then(|o| o.cols[z][x].ground) {
                let (lat, lon) =
                    frame0.column_latlon((x as f64 + 0.5) / N as f64, (z as f64 + 0.5) / N as f64);
                ground_appearance_at(ground, col, lat, lon, jitter, jitter_scale)
            } else {
                terrain_appearance(col, col.top, jitter, jitter_scale)
            };
            SurfaceAppearance {
                material: value.material,
                tint: value.tint,
            }
        })
    });
    generation_profile.checkpoint(3, cell.level);
    let bilerp_col_grid = |px: f64, pz: f64, f: &dyn Fn(usize, usize) -> f32| -> f32 {
        let gx = (px - 0.5).clamp(0.0, (N - 1) as f64);
        let gz = (pz - 0.5).clamp(0.0, (N - 1) as f64);
        let x0 = (gx.floor() as usize).min(N - 1);
        let z0 = (gz.floor() as usize).min(N - 1);
        let x1 = (x0 + 1).min(N - 1);
        let z1 = (z0 + 1).min(N - 1);
        let tx = (gx - x0 as f64) as f32;
        let tz = (gz - z0 as f64) as f32;
        let v00 = f(x0, z0);
        let v10 = f(x1, z0);
        let v01 = f(x0, z1);
        let v11 = f(x1, z1);
        let v0 = v00 + (v10 - v00) * tx;
        let v1 = v01 + (v11 - v01) * tx;
        v0 + (v1 - v0) * tz
    };
    let resolve_water_optical_depth =
        |lat: f64, lon: f64, depth: f32, kind: vearth_data::vectors::WaterRegionKind| -> f32 {
            let p = frame0.ecef_to_local(vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, 0.0));
            let inland = kind != vearth_data::vectors::WaterRegionKind::Ocean;
            if inland {
                let shore = overlay.as_ref().map_or(1.0, |o| {
                    bilerp_col_grid(p.x, p.z, &|cx, cz| o.cols[cz][cx].water_shore)
                });
                let base = inland_water_depth(depth, shore);
                if base < 2.2 {
                    let ecef = vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, 0.0);
                    let braid = cliff_relief::riverbed_braid_offset_m(ecef);
                    let shallow_fade = 1.0 - smoothstep01((base - 1.4) / 0.8);
                    (base + braid * shallow_fade).max(0.15)
                } else {
                    base
                }
            } else {
                let raw_bathy =
                    bilerp_col_grid(p.x, p.z, &|cx, cz| cols[cz][cx].bathymetry.max(0.0));
                // Coarse LODs or incomplete vector packs without a resolved
                // coastline index retain the bathymetry-driven ocean shelf.
                let Some(coast) = coast_index.as_ref() else {
                    let shore = overlay.as_ref().map_or(1.0, |o| {
                        bilerp_col_grid(p.x, p.z, &|cx, cz| o.cols[cz][cx].water_shore)
                    });
                    return ocean_water_depth(raw_bathy, shore);
                };
                // Continuous per-vertex shore distance in metres directly from
                // the ocean polygon boundary (never `floor()` on the coarse
                // 32×32 column grid), eliminating rectangular cyan depth blocks.
                // Search out to 140 m and match `ocean_water_depth` smoothly at
                // the outer edge so L13↔L12 cell boundaries have zero seam.
                let shore_m = coast.ocean_shore_dist_m(lat, lon, 140.0);
                let climate = climate_at(lat, lon, 0.0);
                let abs_lat_deg = lat.to_degrees().abs() as f32;
                // Smoothly tapered tropical/subtropical clear-shallow latitude
                // band (`20..28°` + warm climate) so coral and silica coasts
                // including Rainbow Beach (`-25.9°`) get clear turquoise shallows.
                let tropical_w = (1.0 - smoothstep01((abs_lat_deg - 20.0) / 8.5))
                    * smoothstep01((climate.temp_c - 17.5) / 5.0)
                    * smoothstep01((climate.humidity - 0.35) / 0.20);
                let shelf_tropical = 0.08 + 0.024 * shore_m + 0.0008 * shore_m * shore_m;
                let shelf_temperate = 0.14 + 0.048 * shore_m + 0.0018 * shore_m * shore_m;
                let shelf_d = shelf_temperate + (shelf_tropical - shelf_temperate) * tropical_w;
                // Only honor genuine steep cliff/harbor bed depths near shore
                // (`< 18 m`); never let synthetic `-30 m` Mapterhorn ocean floor
                // snap shallow beaches into deep navy rings at 25..50 m offshore.
                let near_depth = if depth > 1.2 && depth < 16.0 && shore_m < 28.0 {
                    shelf_d.max(depth * smoothstep01(shore_m / 8.0 + 0.12))
                } else {
                    shelf_d
                };
                let open_bathy = ocean_water_depth(raw_bathy, 1.0);
                let offshore_w = smoothstep01((shore_m - 55.0) / 75.0);
                (near_depth + (open_bathy - near_depth) * offshore_w).max(0.08)
            }
        };
    let water = water_surface::build_corrected_with_optical_depth::<true>(
        &frame0,
        &mut terrain,
        pack.as_ref(),
        &|lat, lon| {
            sources
                .elevation
                .elevation_opt(lat, lon, crate::datum_pitch_m(lat))
        },
        &|lat, lon, depth, _surface, kind| {
            let p = frame0.ecef_to_local(vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, 0.0));
            let x = (p.x.floor() as i32).clamp(0, N as i32 - 1) as usize;
            let z = (p.z.floor() as i32).clamp(0, N as i32 - 1) as usize;
            let inland = kind != vearth_data::vectors::WaterRegionKind::Ocean;
            let optical_depth = resolve_water_optical_depth(lat, lon, depth, kind);
            let mut color_col = cols[z][x];
            // Evaluate continuous climate and variation at the shared vertex so
            // water tint never shows 32×32 column-grid steps or cell-border seams.
            color_col.climate = climate_at(lat, lon, 0.0);
            color_col.landscape_variation = water_color::variation(
                lat,
                lon,
                frame0.grid_scale.x.max(frame0.grid_scale.z) as f32,
            );
            let value = water_appearance(optical_depth, &color_col, inland);
            SurfaceAppearance {
                material: value.material,
                tint: water_catalog.apply(
                    lat,
                    lon,
                    optical_depth,
                    frame0.grid_scale.x.max(frame0.grid_scale.z) as f32,
                    kind,
                    value.tint,
                ),
            }
        },
        &|lat, lon, height| {
            lms_active.iter().fold(height, |height, active| {
                active.corrected_water_height(lat, lon, height)
            })
        },
        &resolve_water_optical_depth,
    );
    complete &= water.complete;
    generation_profile.record_incomplete(4, cell.level, water.complete);
    generation_profile.checkpoint(4, cell.level);
    let ground =
        terrain_surface::build_with_water(&frame0, &terrain, &appearance, &water.triangles);
    generation_profile.checkpoint(5, cell.level);
    let mut solid_triangles = ground.triangles;
    let mut building_collision = Vec::new();
    let mut batches = Vec::new();
    let push_raw =
        |batches: &mut Vec<SurfaceBatch>, mesh: MeshBuffers, detail, shadow_omissions| {
            if !mesh.indices.is_empty() {
                batches.push(SurfaceBatch {
                    addr: frame0.addr,
                    mesh,
                    detail,
                    shadow_omissions,
                });
            }
        };
    let push_built = |batches: &mut Vec<SurfaceBatch>,
                      mesh: MeshBuffers,
                      detail,
                      shadow_omissions,
                      max_step_m: f64| {
        if !mesh.indices.is_empty() {
            built_surface::split_and_pack_built_batch(
                cell,
                SurfaceBatch {
                    addr: frame0.addr,
                    mesh,
                    detail,
                    shadow_omissions,
                },
                max_step_m,
                batches,
            );
        }
    };
    // Terrain and water surfaces stay full-precision (Full20) because adjacent
    // cube-sphere cells have distinct `ChunkFrame::grid_scale.y` and curvature
    // offsets: per-cell `1/64`-grid quantization does not land on a shared
    // vertical lattice and would open water-tile seams and break exact
    // heightfield-to-triangle collision equality.
    push_raw(&mut batches, ground.mesh, None, ground.shadow_omissions);
    solid_triangles.extend(triangles_from_mesh(&water.mesh, &frame0));
    push_raw(&mut batches, water.mesh, None, Vec::new());
    let road_exclusions: Vec<_> = lms_active
        .iter()
        .flat_map(|landmark| landmark.road_exclusions(&frame0))
        .collect();
    generation_profile.checkpoint(9, cell.level);
    if let Some((pack, overlay)) = pack.as_ref().zip(overlay.as_ref()) {
        push_built(
            &mut batches,
            hedgerow::build(&frame0, pack, overlay, &terrain, &road_exclusions, &lm_hits),
            None,
            Vec::new(),
            0.085,
        );
        let measured_roof = |lat: f64, lon: f64, hint: f32| {
            let source = sources.surface?;
            let centre = source.elevation_opt(lat, lon, f64::from(hint))?;
            let delta = 0.75 / vearth_core::ellipsoid::MEAN_RADIUS;
            let longitude_delta = delta / lat.cos().abs().max(1e-6);
            let (mut lo, mut hi) = (centre, centre);
            for (a, b) in [(-1., -1.), (1., -1.), (-1., 1.), (1., 1.)] {
                let value = source.elevation_opt(
                    lat + a * delta,
                    lon + b * longitude_delta,
                    f64::from(hint),
                )?;
                lo = lo.min(value);
                hi = hi.max(value);
            }
            (hi - lo <= 4.0).then_some(centre)
        };
        if let Some(building) = building_surface::generate(
            &frame0,
            pack,
            overlay,
            &[u32::MAX; N],
            &|lat, lon, hint| {
                sources
                    .elevation
                    .elevation_opt(lat, lon, f64::from(hint))
                    .map(|raw| landmarks::corrected_source_building_ground(lat, lon, raw))
            },
            &measured_roof,
        ) {
            complete &= building.complete;
            generation_profile.record_incomplete(5, cell.level, building.complete);
            // Admit whole building envelopes after ground/deck support. Never
            // truncate a closed prism or let optional building physics evict
            // valid terrain and bridges from an otherwise renderable cell.
            if building.collision.len() <= collision::MAX_COLLISION_TRIANGLES {
                building_collision = building.collision;
            }
            height_range = include_geometry_height_range(height_range, &frame0, &building.mesh);
            push_built(
                &mut batches,
                building.mesh,
                None,
                building.shadow_omissions,
                0.085,
            );
            for detail in building.details {
                push_built(
                    &mut batches,
                    detail.mesh,
                    Some(built_surface::BuiltDetailBounds {
                        center: detail.bound_center,
                        radius_m: detail.radius_m,
                        min_screen_px: detail.min_screen_px,
                    }),
                    Vec::new(),
                    0.085,
                );
            }
        }
        generation_profile.checkpoint(6, cell.level);
        if let Some(bridge) =
            bridges::source_surface(&frame0, pack, &road_exclusions, &bridge_elev_en)
        {
            complete &= bridge.complete;
            generation_profile.record_incomplete(6, cell.level, bridge.complete);
            solid_triangles.extend(bridge.collision);
            push_built(&mut batches, bridge.mesh, None, Vec::new(), 0.085);
        }
        generation_profile.checkpoint(7, cell.level);
        if let Some(road) =
            road_surface::build(&frame0, pack, &terrain, &road_exclusions, &water.triangles)
        {
            complete &= road.complete;
            generation_profile.record_incomplete(7, cell.level, road.complete);
            solid_triangles.extend(triangles_from_mesh(&road.mesh, &frame0));
            // Thin road ribbons (aprons 22 mm, sidewalks 28 mm, roads 35 mm,
            // lane markings +28 mm above crown) must stay full-float whenever
            // the 1/64-grid quantum exceeds 14 mm (L17 ~38 mm, L18 ~19 mm) so
            // markings and paved layers never quantize coplanar with asphalt
            // or terrain.
            push_built(&mut batches, road.mesh, None, Vec::new(), 0.014);
        }
        let streetscape = streetscape::build(
            &frame0,
            pack,
            overlay,
            &terrain,
            &road_exclusions,
            &water.triangles,
        );
        complete &= streetscape.complete;
        push_built(
            &mut batches,
            streetscape.mandatory_mesh,
            None,
            Vec::new(),
            0.085,
        );
        if let Some(bounds) = streetscape.detail_bounds {
            push_built(
                &mut batches,
                streetscape.detail_mesh,
                Some(bounds),
                Vec::new(),
                0.085,
            );
        }
        let harbor = harbor_anchors::build(&frame0, pack, &terrain, &water.triangles, cell.level);
        complete &= harbor.complete;
        push_built(&mut batches, harbor.mandatory_mesh, None, Vec::new(), 0.085);
        if let Some(bounds) = harbor.boats_detail {
            push_built(
                &mut batches,
                harbor.boats_mesh,
                Some(bounds),
                Vec::new(),
                0.085,
            );
        }
        let rural = rural_anchors::build(&frame0, pack, &terrain, cell.level);
        complete &= rural.complete;
        push_built(&mut batches, rural.mandatory_mesh, None, Vec::new(), 0.085);
        if let Some(bounds) = rural.detail_bounds {
            push_built(
                &mut batches,
                rural.detail_mesh,
                Some(bounds),
                Vec::new(),
                0.085,
            );
        }
        generation_profile.checkpoint(8, cell.level);
    }
    generation_profile.checkpoint(9, cell.level);
    let landmark = landmarks::generate(&frame0, &lms_active);
    solid_triangles.extend(landmark.collision);
    push_built(&mut batches, landmark.mesh, None, Vec::new(), 0.085);
    let wall = crate::great_wall::generate(&frame0, &great_wall, &|lat, lon| {
        f64::from(
            sources
                .elevation
                .elevation_m(lat, lon, crate::great_wall::SAMPLE_M),
        )
    });
    solid_triangles.extend(wall.collision);
    push_raw(&mut batches, wall.mesh, None, Vec::new());
    let flora = build_flora_descriptors(
        cell,
        &frame0,
        overlay.as_ref(),
        &cols,
        &lm_hits,
        ground.collision.as_ref(),
    );
    let mut tree_instances = overlay
        .as_mut()
        .map_or_else(Vec::new, |o| std::mem::take(&mut o.tree_instances));
    // All L15..=L19 cells are rendered via instanced 3D near trees and GPU
    // impostors; skip baking redundant LOD 2 tree geometry into terrain batches.
    if cell.level < 15 {
        tree_render::append_surfaces(cell, &tree_instances, &mut batches);
    }
    // Populate lightweight impostor-only distant forests & chaparral shrubs on
    // L15/L16 cells (out to ~6.5 km) without baking heavy LOD 2 meshes into
    // terrain chunks, and persist compact 3D hillside shrubs across L17..=L19.
    if let Some(ov) = overlay.as_ref() {
        if matches!(cell.level, 15 | 16) {
            append_distant_forest_stands(
                cell,
                &frame0,
                ov,
                pack.as_ref(),
                &cols,
                &terrain,
                &lm_hits,
                &mut tree_instances,
            );
        } else if matches!(cell.level, 17..=19) {
            append_near_shrub_stands(
                cell,
                &frame0,
                ov,
                pack.as_ref(),
                coast_index.as_ref(),
                &cols,
                &terrain,
                &lm_hits,
                &mut tree_instances,
            );
        }
    }
    let road_guides = pack
        .as_ref()
        .map_or_else(Vec::new, |p| build_road_guides(cell, &frame0, p));
    generation_profile.checkpoint(9, cell.level);
    let terrain_step_m = (0..N)
        .flat_map(|z| (0..N).map(move |x| (x, z)))
        .map(|(x, z)| {
            let h = terrain.heights_m[z * (N + 1) + x];
            (terrain.heights_m[z * (N + 1) + x + 1] - h)
                .abs()
                .max((terrain.heights_m[(z + 1) * (N + 1) + x] - h).abs())
        })
        .fold(0.0_f32, f32::max);
    let terrain_relief_m = terrain_relief_m(&terrain);
    height_range = include_source_height_range(height_range, &frame0, &terrain);
    for batch in &batches {
        let frame = ChunkFrame::of(batch.addr);
        height_range = include_geometry_height_range(height_range, &frame, &batch.mesh);
    }
    for tree in &tree_instances {
        height_range.1 = height_range.1.max(tree.elevation_m + tree.height_m * 1.1);
    }
    if building_collision.len()
        <= collision::MAX_COLLISION_TRIANGLES.saturating_sub(solid_triangles.len())
    {
        solid_triangles.extend(building_collision);
    }
    let mut terrain_collision = ground.collision;
    let solid_collision =
        SurfaceCollision::from_bounded_triangles(solid_triangles, &mut terrain_collision);
    for (stage, sampled) in [
        (1, &elevation_complete),
        (2, &surface_complete),
        (3, &imagery_complete),
    ] {
        let sampled_complete = sampled.load(std::sync::atomic::Ordering::Relaxed);
        generation_profile.record_incomplete(stage, cell.level, sampled_complete);
        complete &= sampled_complete;
    }
    generation_profile.record_incomplete(8, cell.level, complete);
    let terrain_detail = elevation_complete
        .load(std::sync::atomic::Ordering::Relaxed)
        .then(|| TerrainDetailGrid::from_source(&terrain))
        .flatten();
    generation_profile.finish_generation();
    let result = SurfaceCell {
        cell,
        batches,
        height_range,
        terrain_relief_m,
        terrain_step_m,
        terrain_detail,
        terrain_collision,
        solid_collision,
        water: water.triangles,
        road_guides,
        night_lights: Vec::new(),
        tree_instances,
        flora,
        complete,
    };
    generation_profile.checkpoint(10, cell.level);
    generation_profile.finish();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use vearth_data::vectors::FeaturePack;

    fn original_coarse_height_range(
        mut range: (f32, f32),
        frame: &ChunkFrame,
        mesh: &MeshBuffers,
    ) -> (f32, f32) {
        for vertex in &mesh.vertices {
            let p = DVec3::from_array(vertex.pos.map(f64::from));
            let (_, _, h) = vearth_core::ellipsoid::ecef_to_geodetic(frame.local_to_ecef(p));
            if !h.is_finite() {
                continue;
            }
            let rounded = h as f32;
            let low = if f64::from(rounded) > h {
                rounded.next_down()
            } else {
                rounded
            };
            let high = if f64::from(rounded) < h {
                rounded.next_up()
            } else {
                rounded
            };
            range.0 = range.0.min(low);
            range.1 = range.1.max(high);
        }
        range
    }

    fn range_bits(range: (f32, f32)) -> (u32, u32) {
        (range.0.to_bits(), range.1.to_bits())
    }

    fn height_memo_mesh(positions: impl IntoIterator<Item = [f32; 3]>) -> MeshBuffers {
        MeshBuffers {
            vertices: positions
                .into_iter()
                .enumerate()
                .map(|(index, pos)| vearth_core::mesh::SurfaceVertex {
                    pos,
                    face_ao: index as u32,
                    rgba: [index as u8; 4],
                })
                .collect(),
            indices: Vec::new(),
        }
    }

    fn height_memo_frame(face: u8, level: u8, k: i32) -> ChunkFrame {
        ChunkFrame::of(ChunkAddr {
            cell: CellId {
                face: vearth_core::cubesphere::Face(face),
                level,
                i: (1 << level) - 1,
                j: (1 << level) / 2,
            },
            k,
        })
    }

    #[test]
    fn coarse_height_memo_matches_original_bits_across_frames_and_special_values() {
        for face in 0..6 {
            for level in [0, 3, 7, 10] {
                for k in [-3, 0, 4] {
                    let frame = height_memo_frame(face, level, k);
                    let mut positions: Vec<_> = [
                        (0.0, 0.0, -14_500.0),
                        (1.0, 1.0, 12_000.0),
                        (0.4, 0.7, 350.0),
                    ]
                    .into_iter()
                    .map(|(x, z, h)| {
                        let (surface, _) = frame.column_surface(x, z);
                        let normal = vearth_core::ellipsoid::geodetic_normal(surface);
                        frame
                            .ecef_to_local(surface + normal * h)
                            .as_vec3()
                            .to_array()
                    })
                    .collect();
                    positions.extend([
                        [0.0, 0.0, 0.0],
                        [-0.0, 0.0, 0.0],
                        [0.0, -0.0, 0.0],
                        [0.0, 0.0, -0.0],
                        [f32::INFINITY, 1.0, 2.0],
                        [f32::NEG_INFINITY, 1.0, 2.0],
                        [f32::from_bits(0x7fc0_0001), 1.0, 2.0],
                        [f32::from_bits(0x7fc0_0002), 1.0, 2.0],
                        [f32::MAX, -f32::MAX, f32::MAX],
                    ]);
                    positions.extend(positions.clone().into_iter().rev());
                    let mesh = height_memo_mesh(positions);
                    for initial in [
                        (-16_000.0, 10_000.0),
                        (f32::INFINITY, f32::NEG_INFINITY),
                        (-0.0, 0.0),
                        (0.0, -0.0),
                        (f32::NAN, f32::NAN),
                    ] {
                        assert_eq!(
                            range_bits(include_geometry_height_range(initial, &frame, &mesh)),
                            range_bits(original_coarse_height_range(initial, &frame, &mesh)),
                            "face={face} level={level} k={k} initial={initial:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn coarse_height_memo_reuses_inverse_for_generated_terrain_and_skirts() {
        for face in 0..6 {
            for level in [3, 7, 10] {
                let frame = height_memo_frame(face, level, 0);
                let source = TerrainSurfaceData {
                    heights_m: Box::new(std::array::from_fn(|i| {
                        let (x, z) = (i % (N + 1), i / (N + 1));
                        -300.0 + x as f32 * 19.25 + z as f32 * 23.75
                    })),
                    shading: None,
                    source_columns: [u32::MAX; N],
                };
                let geometry = terrain_surface::build(
                    &frame,
                    &source,
                    &[[SurfaceAppearance {
                        material: material::ROCK,
                        tint: [110, 115, 109],
                    }; N]; N],
                );
                let mesh = &geometry.mesh;
                let unique: rustc_hash::FxHashSet<_> = mesh
                    .vertices
                    .iter()
                    .map(|vertex| vertex.pos.map(f32::to_bits))
                    .collect();
                assert!(unique.len() < COARSE_HEIGHT_MEMO_LIMIT);
                let mut inverse_calls = 0;
                let initial = (-900.0, 1_600.0);
                let cached = include_coarse_geometry_height_range(initial, mesh, |position| {
                    inverse_calls += 1;
                    rounded_geometry_height(&frame, position)
                });
                assert_eq!(inverse_calls, unique.len());
                assert!(inverse_calls * 4 < mesh.vertices.len());
                assert_eq!(
                    range_bits(cached),
                    range_bits(original_coarse_height_range(initial, &frame, mesh))
                );
                assert_eq!(
                    range_bits(cached),
                    range_bits(include_geometry_height_range(initial, &frame, mesh))
                );
            }
        }
    }

    #[test]
    fn coarse_height_memo_bounds_capacity_and_caches_invalid_positions() {
        let frame = height_memo_frame(4, 10, -2);
        let overflow = 32;
        let unique = COARSE_HEIGHT_MEMO_LIMIT + overflow;
        let positions: Vec<_> = (0..unique)
            .map(|i| [i as f32 * 0.003, -5.0 + (i % 17) as f32, 9.0])
            .collect();
        let mesh = height_memo_mesh(positions.iter().copied().chain(positions.iter().copied()));
        let mut inverse_calls = 0;
        let cached = include_coarse_geometry_height_range((-0.0, 0.0), &mesh, |position| {
            inverse_calls += 1;
            rounded_geometry_height(&frame, position)
        });
        assert_eq!(inverse_calls, COARSE_HEIGHT_MEMO_LIMIT + 2 * overflow);
        assert_eq!(
            range_bits(cached),
            range_bits(original_coarse_height_range((-0.0, 0.0), &frame, &mesh))
        );

        let invalid = [f32::from_bits(0x7fc0_0013), 0.0, -0.0];
        let mesh = height_memo_mesh([invalid; 16]);
        let mut inverse_calls = 0;
        let initial = (-0.0, 0.0);
        let cached = include_coarse_geometry_height_range(initial, &mesh, |position| {
            inverse_calls += 1;
            rounded_geometry_height(&frame, position)
        });
        assert_eq!(inverse_calls, 1);
        assert_eq!(range_bits(cached), range_bits(initial));
    }

    #[test]
    fn coarse_height_memo_preserves_signed_zero_keys_and_original_fold_order() {
        let mesh = height_memo_mesh([
            [-0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]);
        let bound = |position: [f32; 3]| Some((position[0], position[0]));
        let initial = (0.0_f32, -0.0_f32);
        let mut expected = initial;
        for vertex in &mesh.vertices {
            let (low, high) = bound(vertex.pos).unwrap();
            expected.0 = expected.0.min(low);
            expected.1 = expected.1.max(high);
        }
        let mut calls = 0;
        let actual = include_coarse_geometry_height_range(initial, &mesh, |position| {
            calls += 1;
            bound(position)
        });
        assert_eq!(calls, 2);
        assert_eq!(range_bits(actual), range_bits(expected));
        assert_eq!(
            range_bits(include_coarse_geometry_height_range(
                initial,
                &MeshBuffers::default(),
                |_| panic!("empty mesh must not invoke inverse")
            )),
            range_bits(initial)
        );
    }

    fn previous_box_height_range(
        mut range: (f32, f32),
        frame: &ChunkFrame,
        mesh: &MeshBuffers,
    ) -> (f32, f32) {
        let mut low = DVec3::splat(f64::INFINITY);
        let mut high = DVec3::splat(f64::NEG_INFINITY);
        for vertex in &mesh.vertices {
            let p = DVec3::from_array(vertex.pos.map(f64::from));
            low = low.min(p);
            high = high.max(p);
        }
        if !low.is_finite() {
            return range;
        }
        for i in 0..8 {
            let p = DVec3::new(
                if i & 1 == 0 { low.x } else { high.x },
                if i & 2 == 0 { low.y } else { high.y },
                if i & 4 == 0 { low.z } else { high.z },
            );
            let (_, _, h) = vearth_core::ellipsoid::ecef_to_geodetic(frame.local_to_ecef(p));
            range.0 = range.0.min(h as f32);
            range.1 = range.1.max(h as f32);
        }
        range
    }

    #[test]
    fn coarse_height_range_tracks_generated_surface_instead_of_box_corners() {
        let direction = vearth_core::ellipsoid::geodetic_to_ecef(
            51.9225_f64.to_radians(),
            4.47917_f64.to_radians(),
            0.0,
        );
        for (level, height) in [(3, 0.0_f32), (4, -500.0), (3, 9_000.0)] {
            let cell = CellId::from_dir(direction, level);
            let source = vearth_data::FnElevation(move |_, _| height);
            let output = generate_surface_cell(cell, &Sources::terrain_only(&source));
            assert!(output.complete);
            assert!(!output.batches.is_empty());
            assert_eq!(output.terrain_relief_m, 0.0);
            assert_eq!(output.terrain_step_m, 0.0);
            let grid = output.terrain_detail.as_ref().unwrap();
            assert!(grid.heights_m.iter().all(|sample| *sample == height));
            let range = TerrainDetailSummary::from_grid(grid)
                .unwrap()
                .query(cell, cell)
                .unwrap();
            assert_eq!(
                (range.min_m, range.max_m, range.step_m),
                (height, height, 0.0)
            );
            // Explore uses height_range as its floor fallback when the
            // curved globe has no compact terrain heightfield collider.
            assert!(output.terrain_collision.is_none());
            assert!(output.height_range.0 <= height);
            assert!(output.height_range.1 >= height);
            assert!(
                output.height_range.1 <= height.max(0.0) + 0.25,
                "L{level} source {height}: {:?}",
                output.height_range
            );
            let mut previous = (height, height);
            for batch in &output.batches {
                let frame = ChunkFrame::of(batch.addr);
                previous = previous_box_height_range(previous, &frame, &batch.mesh);
                for vertex in &batch.mesh.vertices {
                    let local = DVec3::from_array(vertex.pos.map(f64::from));
                    let (_, _, h) =
                        vearth_core::ellipsoid::ecef_to_geodetic(frame.local_to_ecef(local));
                    assert!(h >= f64::from(output.height_range.0));
                    assert!(h <= f64::from(output.height_range.1));
                }
            }
            if level == 3 && height == 0.0 {
                assert!(previous.1 > 50_000.0, "{previous:?}");
                assert!(output.height_range.0 < -70_000.0, "skirts must remain");
                eprintln!(
                    "Rotterdam sea L3: previous synthetic range={previous:?}, physical={:?}",
                    output.height_range
                );
            }
        }
    }

    #[test]
    fn terrain_relief_respects_owned_corners_and_finite_source_values() {
        let mut source = TerrainSurfaceData {
            heights_m: Box::new([9_000.0; (N + 1) * (N + 1)]),
            shading: None,
            source_columns: [0; N],
        };
        assert_eq!(terrain_relief_m(&source), 0.0);
        source.source_columns[N - 1] = 1 << (N - 1);
        let corners = [
            (N - 1) * (N + 1) + N - 1,
            (N - 1) * (N + 1) + N,
            N * (N + 1) + N - 1,
            N * (N + 1) + N,
        ];
        for (index, height) in corners.into_iter().zip([-350.0, -100.0, f32::NAN, 350.0]) {
            source.heights_m[index] = height;
        }
        // The last row/column belong to the active quad. Unowned high corners
        // and nonfinite values do not become terrain relief.
        assert_eq!(terrain_relief_m(&source), 700.0);
        for index in corners {
            source.heights_m[index] = f32::NAN;
        }
        assert_eq!(terrain_relief_m(&source), 0.0);
        source.heights_m[corners[0]] = -500.0;
        source.heights_m[corners[1]] = f32::INFINITY;
        source.heights_m[corners[2]] = f32::NEG_INFINITY;
        assert_eq!(terrain_relief_m(&source), 0.0);
        source.heights_m[corners[0]] = -f32::MAX;
        source.heights_m[corners[3]] = f32::MAX;
        assert_eq!(terrain_relief_m(&source), f32::MAX);
    }

    #[test]
    fn terrain_relief_preserves_hills_without_counting_tall_structures() {
        use vearth_data::vectors::{Building, BuildingKind, RoofShape};
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 17,
            i: 1 << 16,
            j: 1 << 16,
        };
        let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
        let (latitude, _) = frame.column_latlon(0.5, 0.5);
        let hills = vearth_data::FnElevation(
            move |lat: f64, _: f64| {
                if lat < latitude { 100.0 } else { 800.0 }
            },
        );
        let mountain = generate_surface_cell(cell, &Sources::terrain_only(&hills));
        assert!(mountain.complete);
        assert!(
            (690.0..=720.0).contains(&mountain.terrain_relief_m),
            "unexpected relief: {}",
            mountain.terrain_relief_m
        );
        assert!(
            (690.0..=720.0).contains(&mountain.terrain_step_m),
            "unexpected step: {}",
            mountain.terrain_step_m
        );
        assert!(mountain.height_range.1 >= 800.0);
        let range = TerrainDetailSummary::from_grid(mountain.terrain_detail.as_ref().unwrap())
            .unwrap()
            .query(cell, cell)
            .unwrap();
        assert!(
            (90.0..=110.0).contains(&range.min_m)
                && (790.0..=820.0).contains(&range.max_m)
                && (690.0..=720.0).contains(&range.step_m),
            "unexpected detail range: {range:?}"
        );

        struct Vectors(bool);
        impl VectorSource for Vectors {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                let mut pack = FeaturePack::empty();
                if self.0 {
                    pack.buildings.push(Building {
                        location_rad: None,
                        roof_shape: Some(RoofShape::Flat),
                        use_kind: Default::default(),
                        landmark_role: Default::default(),
                        rings: vec![vec![[-9.0, -8.0], [9.0, -8.0], [9.0, 8.0], [-9.0, 8.0]]],
                        height_m: 800.0,
                        min_height_m: 0.0,
                        seed: 17,
                        kind: BuildingKind::Building,
                    });
                }
                pack
            }
        }
        let ground = vearth_data::FnElevation(|_, _| 30.0);
        let generate = |has_building| {
            let vectors = Vectors(has_building);
            generate_surface_cell(
                cell,
                &Sources {
                    elevation: &ground,
                    surface: None,
                    imagery: None,
                    vectors: Some(&vectors),
                },
            )
        };
        let plain = generate(false);
        let built = generate(true);
        assert!(plain.complete && built.complete);
        assert!(built.height_range.1 > plain.height_range.1 + 750.0);
        assert_eq!(plain.terrain_relief_m, 0.0);
        assert_eq!(built.terrain_relief_m, 0.0);
        assert_eq!(built.terrain_step_m, plain.terrain_step_m);
        assert_eq!(built.terrain_detail, plain.terrain_detail);
        let fingerprint = contracts::surface_cell_fingerprint(&built);
        let mut changed_metric = built.clone();
        changed_metric.terrain_relief_m = 1.0;
        assert_ne!(
            fingerprint,
            contracts::surface_cell_fingerprint(&changed_metric)
        );
        for change in 0..3 {
            let mut changed = built.clone();
            match change {
                0 => changed.terrain_detail = None,
                1 => changed.terrain_detail.as_mut().unwrap().heights_m[0] += 1.0,
                _ => changed.terrain_detail.as_mut().unwrap().source_columns[0] ^= 1,
            }
            assert_ne!(fingerprint, contracts::surface_cell_fingerprint(&changed));
        }
    }

    #[test]
    fn coarse_height_range_preserves_authored_extrema_across_frames() {
        for face in 0..6 {
            for level in [3, 5, 10] {
                for k in [-2, 0, 3] {
                    let frame = ChunkFrame::of(ChunkAddr {
                        cell: CellId {
                            face: vearth_core::cubesphere::Face(face),
                            level,
                            i: (1 << level) - 1,
                            j: (1 << level) / 2,
                        },
                        k,
                    });
                    let vertices = [
                        (0.0, 0.0, -14_500.0),
                        (1.0, 1.0, 12_000.0),
                        (0.4, 0.7, 350.0),
                    ]
                    .map(|(x, z, h)| {
                        let (surface, _) = frame.column_surface(x, z);
                        let normal = vearth_core::ellipsoid::geodetic_normal(surface);
                        vearth_core::mesh::SurfaceVertex {
                            pos: frame
                                .ecef_to_local(surface + normal * h)
                                .as_vec3()
                                .to_array(),
                            face_ao: 0,
                            rgba: [255; 4],
                        }
                    });
                    let mesh = MeshBuffers {
                        vertices: vertices.to_vec(),
                        indices: vec![0, 1, 2],
                    };
                    let range = include_geometry_height_range((-16_000.0, 10_000.0), &frame, &mesh);
                    assert!(range.0 <= -16_000.0);
                    assert!(range.1 > 11_999.0);
                    for vertex in &mesh.vertices {
                        let local = DVec3::from_array(vertex.pos.map(f64::from));
                        let (_, _, h) =
                            vearth_core::ellipsoid::ecef_to_geodetic(frame.local_to_ecef(local));
                        assert!(
                            h >= f64::from(range.0) && h <= f64::from(range.1),
                            "{range:?} {h}"
                        );
                    }
                    assert_eq!(
                        include_geometry_height_range(range, &frame, &MeshBuffers::default()),
                        range
                    );
                }
            }
        }
    }

    #[test]
    fn fine_height_range_keeps_existing_geometry_bounds() {
        let mesh = MeshBuffers {
            vertices: [[-64.0, -8.0, 5.0], [128.0, 80.0, 96.0], [10.0, 6.0, -40.0]]
                .map(|pos| vearth_core::mesh::SurfaceVertex {
                    pos,
                    face_ao: 0,
                    rgba: [255; 4],
                })
                .to_vec(),
            indices: vec![0, 1, 2],
        };
        for face in 0..6 {
            for level in [tier0::BUILDINGS_MIN_LEVEL, 19] {
                for k in [-3, 0, 4] {
                    let frame = ChunkFrame::of(ChunkAddr {
                        cell: CellId {
                            face: vearth_core::cubesphere::Face(face),
                            level,
                            i: (1 << level) - 1,
                            j: 1 << (level - 1),
                        },
                        k,
                    });
                    for geometry in [&mesh, &MeshBuffers::default()] {
                        let range = (-35.0, 450.0);
                        assert_eq!(
                            include_geometry_height_range(range, &frame, geometry),
                            previous_box_height_range(range, &frame, geometry)
                        );
                    }
                }
            }
        }
    }

    fn sample_status_cell() -> CellId {
        CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 10,
            i: 1 << 9,
            j: 1 << 9,
        }
    }

    #[test]
    fn repeated_missing_sample_remains_incomplete_without_new_global_errors() {
        struct Missing;
        impl ElevationSource for Missing {
            fn elevation_m(&self, _: f64, _: f64, _: f64) -> f32 {
                0.0
            }
            fn sample_elevation(&self, _: f64, _: f64, _: f64) -> vearth_data::SourceSample<f32> {
                vearth_data::SourceSample::unavailable()
            }
        }
        for _ in 0..2 {
            let output =
                generate_surface_cell(sample_status_cell(), &Sources::terrain_only(&Missing));
            assert!(
                !output.complete,
                "a live tombstone is still a missing dependency"
            );
            assert!(output.terrain_detail.is_none());
        }
    }

    #[test]
    fn valid_sample_is_complete_despite_concurrent_unrelated_provider_errors() {
        struct SharedProvider {
            errors: AtomicUsize,
            first: std::sync::atomic::AtomicBool,
            barrier: std::sync::Barrier,
        }
        impl ElevationSource for SharedProvider {
            fn elevation_m(&self, _: f64, _: f64, _: f64) -> f32 {
                if self.first.swap(false, Ordering::Relaxed) {
                    self.barrier.wait();
                    self.barrier.wait();
                }
                100.0
            }
            fn fetch_errors(&self) -> u64 {
                self.errors.load(Ordering::Relaxed) as u64
            }
        }
        let source = SharedProvider {
            errors: AtomicUsize::new(0),
            first: std::sync::atomic::AtomicBool::new(true),
            barrier: std::sync::Barrier::new(2),
        };
        vearth_platform::thread::scope(|scope| {
            scope.spawn(|| {
                source.barrier.wait();
                source.errors.fetch_add(1, Ordering::Relaxed);
                source.barrier.wait();
            });
            let output =
                generate_surface_cell(sample_status_cell(), &Sources::terrain_only(&source));
            assert!(
                output.complete,
                "another cell's failed sample cannot invalidate this geometry"
            );
            assert!(output.terrain_detail.is_some());
        });
        assert_eq!(source.fetch_errors(), 1);
    }

    #[test]
    fn degraded_sample_preserves_geometry_but_cannot_be_cached_as_complete() {
        struct Degraded;
        impl ElevationSource for Degraded {
            fn elevation_m(&self, _: f64, _: f64, _: f64) -> f32 {
                100.0
            }
            fn sample_elevation(&self, _: f64, _: f64, _: f64) -> vearth_data::SourceSample<f32> {
                vearth_data::SourceSample {
                    value: Some(100.0),
                    complete: false,
                }
            }
        }
        let expected = generate_surface_cell(
            sample_status_cell(),
            &Sources::terrain_only(&vearth_data::FnElevation(|_, _| 100.0)),
        );
        let actual = generate_surface_cell(sample_status_cell(), &Sources::terrain_only(&Degraded));
        assert!(expected.complete);
        assert!(!actual.complete);
        assert!(expected.terrain_detail.is_some());
        assert!(actual.terrain_detail.is_none());
        let mut actual = actual;
        actual.complete = true;
        actual.terrain_detail = expected.terrain_detail.clone();
        assert_eq!(
            contracts::surface_cell_fingerprint(&actual),
            contracts::surface_cell_fingerprint(&expected)
        );
    }

    #[test]
    fn terrain_detail_survives_unrelated_feature_incompleteness() {
        struct MissingVectors {
            calls: AtomicUsize,
        }
        impl VectorSource for MissingVectors {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let mut pack = FeaturePack::empty();
                pack.complete = false;
                pack
            }
        }
        let elevation = vearth_data::FnElevation(|_, _| -12.0);
        let vectors = MissingVectors {
            calls: AtomicUsize::new(0),
        };
        let cell = sample_status_cell().children()[0];
        assert_eq!(cell.level, tier0::WATER_MIN_LEVEL);
        let output = generate_surface_cell(
            cell,
            &Sources {
                elevation: &elevation,
                surface: None,
                imagery: None,
                vectors: Some(&vectors),
            },
        );
        assert_eq!(vectors.calls.load(Ordering::Relaxed), 1);
        assert!(!output.complete);
        let summary =
            TerrainDetailSummary::from_grid(output.terrain_detail.as_ref().unwrap()).unwrap();
        let range = summary.query(output.cell, output.cell).unwrap();
        assert_eq!(
            (range.min_m, range.max_m, range.step_m),
            (-12.0, -12.0, 0.0)
        );
    }

    #[test]
    fn acquired_vector_features_preserve_generation_and_skip_the_second_query() {
        use vearth_data::vectors::{Building, BuildingKind, Road, RoadClass};
        struct Vectors {
            calls: AtomicUsize,
        }
        impl VectorSource for Vectors {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let mut pack = FeaturePack::empty();
                pack.buildings.push(Building {
                    location_rad: None,
                    roof_shape: None,
                    use_kind: Default::default(),
                    landmark_role: Default::default(),
                    rings: vec![vec![[-9.0, -8.0], [9.0, -8.0], [9.0, 8.0], [-9.0, 8.0]]],
                    height_m: 13.0,
                    min_height_m: 0.0,
                    seed: 17,
                    kind: BuildingKind::Building,
                });
                pack.roads.push(Road {
                    profile: Default::default(),
                    pts: vec![[-35.0, 20.0], [35.0, 20.0]],
                    class: RoadClass::Minor,
                    is_bridge: false,
                });
                pack
            }
        }
        let vectors = Vectors {
            calls: AtomicUsize::new(0),
        };
        let ground = vearth_data::FnElevation(|_, _| 100.0);
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 17,
            i: 1 << 16,
            j: 1 << 16,
        };
        let sources = Sources {
            elevation: &ground,
            surface: None,
            imagery: None,
            vectors: Some(&vectors),
        };
        let expected = generate_surface_cell(cell, &sources);
        assert_eq!(vectors.calls.load(Ordering::Relaxed), 1);
        let (lat, lon, half_e, half_n) = vector_query_bounds(cell);
        let pack = vectors.features(lat, lon, half_e, half_n);
        let actual = generate_surface_cell_with_features(cell, &sources, pack);
        assert_eq!(vectors.calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            contracts::surface_cell_fingerprint(&actual),
            contracts::surface_cell_fingerprint(&expected)
        );
    }

    #[test]
    fn cells_without_source_buildings_do_not_scan_surface_models() {
        struct EmptyVectors;
        impl VectorSource for EmptyVectors {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                FeaturePack::empty()
            }
        }
        let calls = AtomicUsize::new(0);
        let ground = vearth_data::FnElevation(|_, _| 100.0);
        let dsm = vearth_data::FnElevation(|_, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            120.0
        });
        let empty = EmptyVectors;
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 17,
            i: 1 << 16,
            j: 1 << 16,
        };
        for vectors in [None, Some(&empty as &dyn VectorSource)] {
            let output = generate_surface_cell(
                cell,
                &Sources {
                    elevation: &ground,
                    surface: Some(&dsm),
                    imagery: None,
                    vectors,
                },
            );
            assert!(output.complete);
            assert_eq!(calls.load(Ordering::Relaxed), 0);
        }
    }
    #[test]
    fn road_grading_preserves_curated_garden_ground() {
        use vearth_data::vectors::{Road, RoadClass};
        struct GardenPaths;
        impl VectorSource for GardenPaths {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                let mut pack = FeaturePack::empty();
                pack.roads.push(Road {
                    profile: vearth_data::road_profile::RoadProfile {
                        detail: vearth_data::road_profile::RoadDetail::Pedestrian,
                        ..Default::default()
                    },
                    pts: vec![[-200.0, 0.0], [200.0, 0.0]],
                    class: RoadClass::Path,
                    is_bridge: false,
                });
                pack
            }
        }
        let landmark = landmarks::LANDMARKS
            .iter()
            .find(|lm| lm.name == "singapore-supertrees")
            .unwrap();
        let cell = CellId::from_dir(
            vearth_core::ellipsoid::geodetic_to_ecef(
                landmark.lat_deg.to_radians(),
                landmark.lon_deg.to_radians(),
                0.0,
            ),
            19,
        );
        let roof_dem = vearth_data::FnElevation(|_, _| 40.0);
        let sources = Sources {
            elevation: &roof_dem,
            surface: None,
            imagery: None,
            vectors: Some(&GardenPaths),
        };
        let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
        let raw_grades = tier0::road_surface_grades(
            &GardenPaths.features(0.0, 0.0, 0.0, 0.0),
            &frame,
            cell.level,
            &|_, _| 40.0,
        )
        .unwrap();
        assert!(
            raw_grades
                .corners
                .iter()
                .flatten()
                .any(|(w, h)| *w > 0.9 && *h == 40.0)
        );
        let generated = generate_surface_cell(cell, &sources);
        assert!(generated.complete);
        let terrain = generated.terrain_detail.unwrap();
        assert!(
            terrain.heights_m.iter().all(|h| (*h - 5.28).abs() < 0.001),
            "road grading must not lift the corrected garden above its authored base"
        );
    }
    #[test]
    fn hongyadong_riverfront_road_and_terrain_stay_below_the_cliff_village() {
        use vearth_data::vectors::{Road, RoadClass};
        struct RiverfrontRoad {
            is_bridge: bool,
        }
        impl VectorSource for RiverfrontRoad {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                let mut pack = FeaturePack::empty();
                pack.roads.push(Road {
                    profile: Default::default(),
                    pts: vec![[-100.0, 0.0], [100.0, 0.0]],
                    class: RoadClass::Minor,
                    is_bridge: self.is_bridge,
                });
                pack
            }
        }
        let landmark = landmarks::LANDMARKS
            .iter()
            .find(|lm| lm.name == "hongyadong")
            .unwrap();
        // This correction is a sloping cliff cap, not a level-pad registration.
        // The test must exercise it even though terrain_flatten() is empty.
        assert!(landmark.terrain_flatten().is_empty());
        let landmarks::Base::Fixed(base) = landmark.base else {
            panic!("Hongya's audited datum must remain independent of the DEM sample pitch");
        };
        let ground = f64::from(base - 50.8);
        let lat = landmark.lat_deg.to_radians();
        let lon = landmark.lon_deg.to_radians();
        let anchor = vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, 0.0);
        let east = DVec3::new(-lon.sin(), lon.cos(), 0.0);
        let north = DVec3::new(-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos());
        let (sin_h, cos_h) = landmark.heading_deg.to_radians().sin_cos();
        let mut tested = None;
        // Select a real maximum-detail cell entirely on the riverfront cap,
        // avoiding the outer feather and the upper part of the sloped cliff.
        'find: for x in [-60.0, -30.0, 0.0, 30.0, 60.0] {
            for z in [45.0, 50.0, 55.0, 60.0] {
                let point =
                    anchor + east * (x * cos_h + z * sin_h) + north * (-x * sin_h + z * cos_h);
                let cell = CellId::from_dir(point.normalize(), vearth_core::cell::MAX_LEVEL);
                let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
                let active = landmarks::active_for(cell, &frame, &|_, _| 231.0)
                    .into_iter()
                    .find(|a| a.lm.name == landmark.name)
                    .unwrap();
                if [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
                    .iter()
                    .all(|&(x, z)| {
                        let (lat, lon) = frame.column_latlon(x, z);
                        active
                            .column_at(lat, lon, 0.0)
                            .is_some_and(|(x, z)| x.abs() < 90.0 && (35.0..69.0).contains(&z))
                    })
                {
                    tested = Some((cell, frame));
                    break 'find;
                }
            }
        }
        let (cell, cell_frame) = tested.expect("Hongya riverfront cap must contain a fine cell");
        let active = landmarks::active_for(cell, &cell_frame, &|_, _| 231.0)
            .into_iter()
            .find(|a| a.lm.name == landmark.name)
            .unwrap();
        let contaminated_dem = vearth_data::FnElevation(|_, _| 231.0);
        for is_bridge in [false, true] {
            let output = generate_surface_cell(
                cell,
                &Sources {
                    elevation: &contaminated_dem,
                    surface: None,
                    imagery: None,
                    vectors: Some(&RiverfrontRoad { is_bridge }),
                },
            );
            assert!(output.complete);
            let terrain = output.terrain_detail.as_ref().unwrap();
            assert!(
                terrain
                    .heights_m
                    .iter()
                    .all(|h| (f64::from(*h) - ground).abs() < 0.001),
                "the original 231m cliff DEM must not return through road-grade corners"
            );
            assert!(output.terrain_relief_m < 0.001 && output.terrain_step_m < 0.001);
            let mut road_vertices = 0;
            for batch in &output.batches {
                let frame = ChunkFrame::of(batch.addr);
                for vertex in &batch.mesh.vertices {
                    if (vertex.face_ao >> 5) & 255 != u32::from(crate::material::ASPHALT) {
                        continue;
                    }
                    let point = frame.local_to_ecef(DVec3::from_array(vertex.pos.map(f64::from)));
                    let (lat, lon, height) = vearth_core::ellipsoid::ecef_to_geodetic(point);
                    let (x, z) = active.column_at(lat, lon, 0.0).unwrap();
                    // The bridge uses its independent 8m geographic terrain
                    // lattice. Inspect its flat interior, clear of lattice
                    // triangles that legitimately touch the outer feather.
                    if is_bridge && (x.abs() > 80.0 || !(42.0..59.0).contains(&z)) {
                        continue;
                    }
                    let expected = ground + if is_bridge { 5.0 } else { 0.035 };
                    let max_crown = if is_bridge { 0.015 } else { 0.14 };
                    assert!(
                        height >= expected - 0.015 && height <= expected + max_crown,
                        "riverfront asphalt floated over the lowered cliff terrain: {height}m"
                    );
                    road_vertices += 1;
                }
            }
            assert!(
                road_vertices > 0,
                "the retained riverfront road must actually render"
            );
        }
    }

    #[test]
    fn distant_l15_l16_hillside_forests_cover_humid_mountains_and_respect_exclusions() {
        use vearth_data::vectors::{FloraRegion, FloraRegionKind, GroundKind, Water};

        struct EmptyVectors;
        impl vearth_data::vectors::VectorSource for EmptyVectors {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                FeaturePack::empty()
            }
        }

        struct ExcludedVectors(fn() -> FeaturePack);
        impl vearth_data::vectors::VectorSource for ExcludedVectors {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                (self.0)()
            }
        }

        let sloped_cell_trees =
            |lat_deg: f64,
             lon_deg: f64,
             level: u8,
             base_elev: f32,
             vectors: &dyn vearth_data::vectors::VectorSource| {
                let dir = vearth_core::ellipsoid::geodetic_to_ecef(
                    lat_deg.to_radians(),
                    lon_deg.to_radians(),
                    0.0,
                )
                .normalize();
                let cell = CellId::from_dir(dir, level);
                let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
                let (lat0, lon0) = frame.column_latlon(0.5, 0.5);
                let elev = vearth_data::FnElevation(|lat, lon| {
                    let north_m = (lat - lat0) * vearth_core::ellipsoid::MEAN_RADIUS;
                    let east_m = (lon - lon0) * lat0.cos() * vearth_core::ellipsoid::MEAN_RADIUS;
                    base_elev + (north_m * 0.26 + east_m * 0.08) as f32
                });
                generate_surface_cell(
                    cell,
                    &Sources {
                        elevation: &elev,
                        surface: None,
                        imagery: None,
                        vectors: Some(vectors),
                    },
                )
                .tree_instances
            };

        // Humid unmapped mountain slopes (Kanazawa Japan with coastal precip dropout
        // & Queenstown NZ) populate continuous distant forests at both L15 and L16.
        for (name, lat, lon, elev) in [
            ("Kanazawa", 36.561_f64, 136.656_f64, 240.0_f32),
            ("Queenstown", -45.031, 168.662, 520.0),
        ] {
            for level in [15u8, 16] {
                let trees = sloped_cell_trees(lat, lon, level, elev, &EmptyVectors);
                assert!(
                    trees.len() >= 60,
                    "{name} L{level} humid unmapped hillside should carry sweeping distant forest, got {}",
                    trees.len()
                );
            }
        }

        // Strict exclusions: Urban, Paved, Farmland, Water stay strictly zero at L15/L16.
        fn full_ring() -> Vec<Vec<[f32; 2]>> {
            vec![vec![
                [-5_000.0, -5_000.0],
                [5_000.0, -5_000.0],
                [5_000.0, 5_000.0],
                [-5_000.0, 5_000.0],
            ]]
        }
        let excluded_packs: [(&str, fn() -> FeaturePack); 4] = [
            ("Urban", || {
                let mut p = FeaturePack::empty();
                p.ground.push((GroundKind::Urban, full_ring()));
                p
            }),
            ("Paved", || {
                let mut p = FeaturePack::empty();
                p.ground.push((GroundKind::Paved, full_ring()));
                p
            }),
            ("Farmland", || {
                let mut p = FeaturePack::empty();
                p.flora.push(FloraRegion {
                    location_rad: None,
                    rings: full_ring(),
                    kind: FloraRegionKind::Farmland,
                    seed: 42,
                });
                p
            }),
            ("Water", || {
                let mut p = FeaturePack::empty();
                p.water.push(Water::inland(full_ring()));
                p
            }),
        ];
        for (label, builder) in excluded_packs {
            let vectors = ExcludedVectors(builder);
            let trees = sloped_cell_trees(36.561, 136.656, 16, 240.0, &vectors);
            assert!(
                trees.is_empty(),
                "distant hillside forest must emit 0 trees on {label}, got {}",
                trees.len()
            );
        }

        // Arid desert (Sahara) and above-treeline alpine peak (Matterhorn) stay strictly 0.
        assert!(sloped_cell_trees(31.150, -3.980, 16, 720.0, &EmptyVectors).is_empty());
        assert!(sloped_cell_trees(46.0, 7.66, 16, 3550.0, &EmptyVectors).is_empty());

        // Coastal chaparral hills (Big Sur, including NaturalGrass-tagged slopes)
        // emit compact 3D bushes (`height_m <= 5.5 m`) at both L16 and near L17.
        let grass_vectors = ExcludedVectors(|| {
            let mut p = FeaturePack::empty();
            p.ground.push((GroundKind::NaturalGrass, full_ring()));
            p
        });
        let big_sur_climate =
            crate::climate_at(36.370_f64.to_radians(), (-121.900_f64).to_radians(), 180.0);
        let big_sur_l16 = sloped_cell_trees(36.370, -121.900, 16, 180.0, &grass_vectors);
        let big_sur_shrubs_l16 = big_sur_l16.iter().filter(|t| t.height_m <= 5.5).count();
        assert!(
            big_sur_shrubs_l16 >= 10,
            "Big Sur coastal hillside should host compact 3D chaparral shrubs at L16, got {big_sur_shrubs_l16} of {} (temp={}, arid={}, precip={}, humid={})",
            big_sur_l16.len(),
            big_sur_climate.temp_c,
            big_sur_climate.arid,
            big_sur_climate.precipitation_mm_day,
            big_sur_climate.humidity,
        );
        let big_sur_l17 = sloped_cell_trees(36.370, -121.900, 17, 180.0, &grass_vectors);
        assert!(
            big_sur_l17
                .iter()
                .any(|t| (2.2..=5.5).contains(&t.height_m)),
            "Big Sur coastal hillside should retain compact 3D shrubs at near L17, got {}",
            big_sur_l17.len()
        );
        for (label, builder) in excluded_packs {
            let vectors = ExcludedVectors(builder);
            let trees = sloped_cell_trees(36.370, -121.900, 17, 180.0, &vectors);
            assert!(
                trees.is_empty(),
                "near-field hillside shrubs must emit 0 instances on {label}, got {}",
                trees.len()
            );
        }
    }

    #[test]
    fn coastal_conditioning_grades_beaches_smoothly_and_preserves_cliffs_and_harbors() {
        use vearth_data::vectors::{GroundKind, Water, WaterRegionKind};

        struct ConstElev(f32);
        impl ElevationSource for ConstElev {
            fn elevation_m(&self, _: f64, _: f64, _: f64) -> f32 {
                self.0
            }
        }

        // Whitehaven-like subtropical coast at L17 (~2.4 m spacing).
        let dir = vearth_core::ellipsoid::geodetic_to_ecef(
            (-20.28_f64).to_radians(),
            149.04_f64.to_radians(),
            0.0,
        )
        .normalize();
        let cell = CellId::from_dir(dir, 17);
        let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
        let margin = 2usize;
        let nc = N + 2 * margin + 1;
        let m = margin as i64;

        // 1. Gentle sandy beach with +4.0 m DEM meeting ocean at E = 0 m.
        let mut beach_pack = FeaturePack::empty();
        // Two overlapping MVT ocean tiles meeting at E = -12 m verify interior
        // tile seams are stripped and never treated as fake shorelines.
        beach_pack.water.push(Water::ocean(vec![vec![
            [-250.0, -250.0],
            [-12.0, -250.0],
            [-12.0, 250.0],
            [-250.0, 250.0],
        ]]));
        beach_pack.water.push(Water::ocean(vec![vec![
            [-12.0, -250.0],
            [0.0, -250.0],
            [0.0, 250.0],
            [-12.0, 250.0],
        ]]));
        beach_pack.ground.push((
            GroundKind::Sand,
            vec![vec![
                [0.0, -250.0],
                [120.0, -250.0],
                [120.0, 250.0],
                [0.0, 250.0],
            ]],
        ));
        let coast =
            OceanCoastIndex::build(&frame, &beach_pack, &ConstElev(4.0), margin, 88.0).unwrap();
        let mut beach_h = vec![4.0_f32; nc * nc];
        condition_coastal_elevation(
            &frame,
            &beach_pack,
            &coast,
            &ConstElev(4.0),
            margin,
            &mut beach_h,
        );

        let mut min_near_shore = f32::INFINITY;
        let mut max_near_shore = f32::NEG_INFINITY;
        let mut seen_seabed = false;
        let mut seen_inland_full = false;
        for gz in 0..nc {
            for gx in 0..nc {
                let (lat, lon) = frame.column_latlon(
                    (gx as i64 - m) as f64 / N as f64,
                    (gz as i64 - m) as f64 / N as f64,
                );
                let pt = coast.en_of(lat, lon);
                let h = beach_h[gz * nc + gx];
                if pt[0].abs() < 1.5 {
                    min_near_shore = min_near_shore.min(h);
                    max_near_shore = max_near_shore.max(h);
                }
                if (-22.0..-6.0).contains(&pt[0]) {
                    seen_seabed = true;
                    assert!(
                        (-2.0..-0.15).contains(&h),
                        "nearshore seabed at E={} must slope smoothly below 0: {h}",
                        pt[0]
                    );
                }
                if pt[0] > 28.0 {
                    seen_inland_full = true;
                    assert!((h - 4.0).abs() < 1e-4, "inland DEM stays untouched: {h}");
                }
            }
        }
        assert!(seen_seabed && seen_inland_full);
        assert!(
            min_near_shore >= -0.4 && max_near_shore <= 0.4,
            "gentle beach must grade smoothly through 0.0 m at waterline: [{min_near_shore}, {max_near_shore}]"
        );

        // 2. Genuine steep sea cliff (+25 m) stays steep on land and plunges steeply offshore.
        let mut cliff_pack = FeaturePack::empty();
        cliff_pack.water.push(Water::ocean(vec![vec![
            [-250.0, -250.0],
            [0.0, -250.0],
            [0.0, 250.0],
            [-250.0, 250.0],
        ]]));
        let cliff_coast =
            OceanCoastIndex::build(&frame, &cliff_pack, &ConstElev(25.0), margin, 88.0).unwrap();
        let mut cliff_h = vec![25.0_f32; nc * nc];
        condition_coastal_elevation(
            &frame,
            &cliff_pack,
            &cliff_coast,
            &ConstElev(25.0),
            margin,
            &mut cliff_h,
        );
        for gz in 0..nc {
            for gx in 0..nc {
                let (lat, lon) = frame.column_latlon(
                    (gx as i64 - m) as f64 / N as f64,
                    (gz as i64 - m) as f64 / N as f64,
                );
                let pt = cliff_coast.en_of(lat, lon);
                let h = cliff_h[gz * nc + gx];
                if pt[0] > 2.0 {
                    assert!(
                        h >= 24.5,
                        "genuine sea cliff at E={} must remain steep: {h}",
                        pt[0]
                    );
                } else if (-20.0..-12.0).contains(&pt[0]) {
                    assert!(
                        h < -3.0,
                        "sea cliff offshore bed at E={} must plunge deeply: {h}",
                        pt[0]
                    );
                }
            }
        }

        // 3. Engineered harbor dock keeps quay unflattened.
        let mut harbor_pack = FeaturePack::empty();
        harbor_pack.water.push(Water::ocean(vec![vec![
            [-250.0, -250.0],
            [0.0, -250.0],
            [0.0, 250.0],
            [-250.0, 250.0],
        ]]));
        let mut dock = Water::inland(vec![vec![
            [-10.0, -250.0],
            [0.0, -250.0],
            [0.0, 250.0],
            [-10.0, 250.0],
        ]]);
        dock.kind = WaterRegionKind::Dock;
        harbor_pack.water.push(dock);
        harbor_pack.ground.push((
            GroundKind::Paved,
            vec![vec![
                [0.0, -250.0],
                [120.0, -250.0],
                [120.0, 250.0],
                [0.0, 250.0],
            ]],
        ));
        let harbor_coast =
            OceanCoastIndex::build(&frame, &harbor_pack, &ConstElev(2.5), margin, 88.0).unwrap();
        let mut harbor_h = vec![2.5_f32; nc * nc];
        condition_coastal_elevation(
            &frame,
            &harbor_pack,
            &harbor_coast,
            &ConstElev(2.5),
            margin,
            &mut harbor_h,
        );
        for gz in 0..nc {
            for gx in 0..nc {
                let (lat, lon) = frame.column_latlon(
                    (gx as i64 - m) as f64 / N as f64,
                    (gz as i64 - m) as f64 / N as f64,
                );
                let pt = harbor_coast.en_of(lat, lon);
                if pt[0] > 1.0 {
                    assert!(
                        (harbor_h[gz * nc + gx] - 2.5).abs() < 0.05,
                        "engineered harbor quay must stay crisp at E={}: {}",
                        pt[0],
                        harbor_h[gz * nc + gx]
                    );
                }
            }
        }
    }

    #[test]
    fn active_sandy_beaches_exclude_near_shrubs_and_mangroves() {
        use vearth_data::vectors::{GroundKind, Water};

        struct BeachElev;
        impl ElevationSource for BeachElev {
            fn elevation_m(&self, _: f64, _: f64, _: f64) -> f32 {
                2.5
            }
        }
        struct BeachVectors;
        impl VectorSource for BeachVectors {
            fn features(&self, _: f64, _: f64, _: f64, _: f64) -> FeaturePack {
                let mut p = FeaturePack::empty();
                p.water.push(Water::ocean(vec![vec![
                    [-200.0, -200.0],
                    [-20.0, -200.0],
                    [-20.0, 200.0],
                    [-200.0, 200.0],
                ]]));
                p.ground.push((
                    GroundKind::Sand,
                    vec![vec![
                        [-20.0, -200.0],
                        [200.0, -200.0],
                        [200.0, 200.0],
                        [-20.0, 200.0],
                    ]],
                ));
                p
            }
        }

        // Tropical sandy beach (Whitehaven latitude) at L17.
        let dir = vearth_core::ellipsoid::geodetic_to_ecef(
            (-20.28_f64).to_radians(),
            149.04_f64.to_radians(),
            0.0,
        )
        .normalize();
        let cell = CellId::from_dir(dir, 17);
        let elev = BeachElev;
        let vecs = BeachVectors;
        let sources = Sources {
            elevation: &elev,
            surface: None,
            imagery: None,
            vectors: Some(&vecs),
        };
        let out = generate_surface_cell(cell, &sources);
        assert!(
            out.tree_instances.is_empty(),
            "mapped sandy beach (< 4 m) must not spawn shrubs or mangroves, got {}",
            out.tree_instances.len()
        );
    }
}

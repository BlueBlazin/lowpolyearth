//! Direct terrain geometry and collision from shared geographic height samples.

use crate::{SurfaceAppearance, TerrainSurfaceData, material};
use glam::{DVec3, Vec3};
use std::cell::RefCell;
use std::collections::HashMap;
use vearth_core::cell::{CellId, ChunkAddr};
use vearth_core::chunk::CHUNK_DIM as N;
use vearth_core::frame::ChunkFrame;
use vearth_core::mesh::{
    MeshBuffers, SURFACE_NORMAL_FLAG, SurfaceVertex, TERRAIN_BLEND_FACE, decode_surface_normal,
    encode_surface_normal,
};

#[path = "terrain_water.rs"]
mod water_bed;

const EDGE: usize = N + 1;
const SMOOTH_CREASE_COS: f32 = 0.70710677;

/// Source-derived appearance at a shared terrain corner. This sample stays in
/// generated cell data; rendered vertices retain the packed world ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainCornerShading {
    /// Fourteen-bit octahedral normal in the cell's unscaled local frame.
    pub normal_oct: u16,
    pub material: u8,
    /// Two-bit physical sub-biome (`0..=3`) packed into payload bits `13..=14`
    /// on [`TERRAIN_BLEND_FACE`].
    pub subtype: u8,
    /// Natural corners already include their terrain pigment.
    pub tint: [u8; 3],
    /// Linear-light pigment ratio, 128 = neutral, for surfaces whose colour is
    /// owned per column (cultivated fields).
    pub pigment: [u8; 3],
}

impl TerrainCornerShading {
    pub fn new(normal: [f32; 3], material: u8, tint: [u8; 3]) -> Self {
        Self {
            normal_oct: ((encode_surface_normal(0, normal) >> 16) & 0x3fff) as u16,
            material,
            subtype: 0,
            tint,
            pigment: crate::terrain_pigment::NEUTRAL,
        }
    }

    fn normal(self) -> Vec3 {
        Vec3::from_array(
            decode_surface_normal(SURFACE_NORMAL_FLAG | (u32::from(self.normal_oct) << 16))
                .unwrap(),
        )
    }
}

struct RootOwner {
    frame: ChunkFrame,
    corners: HashMap<usize, (f32, f32)>,
    landmarks: Vec<crate::landmarks::ActiveLandmark>,
}

/// Generation-only root sampler. Owner and halo use the same source terrain
/// plane; the current cell reuses its already fetched geographic corners.
pub(crate) struct SourceTreeGround<'a> {
    frame: ChunkFrame,
    corners: &'a [f32],
    margin: usize,
    eligible: [u32; N],
    elevation: &'a dyn vearth_data::ElevationSource,
    owners: RefCell<HashMap<CellId, RootOwner>>,
}

impl<'a> SourceTreeGround<'a> {
    pub(crate) fn new(
        frame: ChunkFrame,
        corners: &'a [f32],
        margin: usize,
        eligible: [u32; N],
        elevation: &'a dyn vearth_data::ElevationSource,
    ) -> Self {
        Self {
            frame,
            corners,
            margin,
            eligible,
            elevation,
            owners: RefCell::new(HashMap::new()),
        }
    }

    fn corner(&self, owner: &mut RootOwner, x: usize, z: usize) -> (f32, f32) {
        *owner.corners.entry(z * EDGE + x).or_insert_with(|| {
            let source = if owner.frame.addr.cell == self.frame.addr.cell {
                let edge = EDGE + self.margin * 2;
                self.corners[(z + self.margin) * edge + x + self.margin]
            } else {
                let (lat, lon) = owner
                    .frame
                    .column_latlon(x as f64 / N as f64, z as f64 / N as f64);
                self.elevation.elevation_m(
                    lat,
                    lon,
                    owner.frame.grid_scale.y * crate::SAMPLE_ZOOM_FACTOR,
                )
            };
            let (_, offset) = owner
                .frame
                .column_surface(x as f64 / N as f64, z as f64 / N as f64);
            let local = ((f64::from(source) + offset) / owner.frame.grid_scale.y) as f32;
            (source, local)
        })
    }

    pub(crate) fn elevation_at(&self, lat: f64, lon: f64) -> Option<f32> {
        let surface = vearth_core::ellipsoid::geodetic_to_ecef(lat, lon, 0.0);
        if !surface.is_finite() {
            return None;
        }
        let cell = CellId::from_dir(surface, self.frame.addr.cell.level);
        let mut owners = self.owners.borrow_mut();
        let owner = owners.entry(cell).or_insert_with(|| {
            let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
            RootOwner {
                frame,
                corners: HashMap::new(),
                // Only horizontal ownership is queried. Resolving its frame
                // does not require fetching the landmark's terrain-base DEM.
                landmarks: crate::landmarks::active_for(cell, &frame, &|_, _| 0.0),
            }
        });
        let origin = owner.frame.ecef_to_local(surface);
        let up = vearth_core::ellipsoid::geodetic_normal(surface);
        let direction = owner.frame.ecef_to_local(surface + up) - origin;
        let mut altitude = 0.0;
        for _ in 0..4 {
            let p = origin + direction * altitude;
            if !(0.0..=N as f64).contains(&p.x) || !(0.0..=N as f64).contains(&p.z) {
                return None;
            }
            let x = (p.x.floor() as usize).min(N - 1);
            let z = (p.z.floor() as usize).min(N - 1);
            if cell == self.frame.addr.cell && self.eligible[z] & (1 << x) == 0 {
                return None;
            }
            let centre = owner
                .frame
                .local_to_ecef(DVec3::new(x as f64 + 0.5, 0.0, z as f64 + 0.5));
            if owner
                .landmarks
                .iter()
                .any(|landmark| landmark.excludes_source_at(centre, owner.frame.grid_scale.x * 0.5))
            {
                return None;
            }
            let samples = [(x, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)]
                .map(|(x, z)| self.corner(owner, x, z));
            // Below-sea source columns can be carved or explicitly restored
            // by coast ownership. Owner and halo both retain that fallback.
            if samples.iter().map(|sample| sample.0).sum::<f32>() <= 0.0 {
                return None;
            }
            let [h00, h10, h01, h11] = samples.map(|sample| f64::from(sample.1));
            if [h00, h10, h01, h11].iter().any(|h| !h.is_finite()) {
                return None;
            }
            let (a, b) = if p.z - z as f64 <= p.x - x as f64 {
                (h10 - h00, h11 - h10)
            } else {
                (h11 - h01, h01 - h00)
            };
            let c = h00 - a * x as f64 - b * z as f64;
            let denominator = direction.y - a * direction.x - b * direction.z;
            if denominator <= 1.0e-12 {
                return None;
            }
            let next = (c + a * origin.x + b * origin.z - origin.y) / denominator;
            if !next.is_finite() {
                return None;
            }
            if (next - altitude).abs() < 1.0e-5 {
                return Some(next as f32);
            }
            altitude = next;
        }
        None
    }
}

/// Shared piecewise-planar terrain; every height is a rendered vertex value.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainCollision {
    pub heights_local: Box<[f32; EDGE * EDGE]>,
    pub source_columns: [u32; N],
}

impl TerrainCollision {
    pub fn sample_local(&self, x: f64, z: f64) -> Option<f64> {
        if !x.is_finite()
            || !z.is_finite()
            || !(0.0..=N as f64).contains(&x)
            || !(0.0..=N as f64).contains(&z)
        {
            return None;
        }
        let cx = (x.floor() as usize).min(N - 1);
        let cz = (z.floor() as usize).min(N - 1);
        if self.source_columns[cz] & (1 << cx) == 0 {
            return None;
        }
        let fx = x - cx as f64;
        let fz = z - cz as f64;
        let a = f64::from(self.heights_local[cz * EDGE + cx]);
        let b = f64::from(self.heights_local[cz * EDGE + cx + 1]);
        let c = f64::from(self.heights_local[(cz + 1) * EDGE + cx]);
        let d = f64::from(self.heights_local[(cz + 1) * EDGE + cx + 1]);
        Some(if fz <= fx {
            a + (b - a) * fx + (d - b) * fz
        } else {
            a + (d - c) * fx + (c - a) * fz
        })
    }
    pub fn heap_bytes(&self) -> usize {
        std::mem::size_of_val(self.heights_local.as_ref())
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.heights_local.iter().any(|h| !h.is_finite()) {
            Err("terrain has a non-finite corner".into())
        } else {
            Ok(())
        }
    }
}

pub(crate) struct TerrainGeometry {
    pub mesh: MeshBuffers,
    pub collision: Option<TerrainCollision>,
    pub triangles: Vec<crate::collision::CollisionTriangle>,
    pub shadow_omissions: Vec<crate::ShadowOmission>,
}

/// Minimum cell level that performs exact polygon-level wet-footprint
/// subdivision (`water_bed::carve`). Coarser cells (`L11..=L13`) depress wet
/// grid corners directly to prevent coastal triangle explosions.
const POLYGON_WATER_CARVE_MIN_LEVEL: u8 = 14;

#[cfg(test)]
pub(crate) fn build(
    frame: &ChunkFrame,
    source: &TerrainSurfaceData,
    appearance: &[[SurfaceAppearance; N]; N],
) -> TerrainGeometry {
    build_with_water(frame, source, appearance, &[])
}

fn depress_coarse_water_bed(
    frame: &ChunkFrame,
    water: &[crate::water_surface::WaterTriangle],
    heights_local: &mut [f32; EDGE * EDGE],
    projected: &mut Option<Box<[Vec3; EDGE * EDGE]>>,
) {
    for wt in water {
        let p0 = glam::DVec2::new(f64::from(wt.vertices[0][0]), f64::from(wt.vertices[0][2]));
        let p1 = glam::DVec2::new(f64::from(wt.vertices[1][0]), f64::from(wt.vertices[1][2]));
        let p2 = glam::DVec2::new(f64::from(wt.vertices[2][0]), f64::from(wt.vertices[2][2]));
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            continue;
        }
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let det = e1.perp_dot(e2);
        if det.abs() < 1.0e-12 {
            continue;
        }
        let y0 = f64::from(wt.vertices[0][1]);
        let y1 = f64::from(wt.vertices[1][1]);
        let y2 = f64::from(wt.vertices[2][1]);
        if !y0.is_finite() || !y1.is_finite() || !y2.is_finite() {
            continue;
        }
        let bed_depth_local = if wt.kind.is_ocean() { 0.04 } else { 1.2 } / frame.grid_scale.y;
        let min_x = p0.x.min(p1.x).min(p2.x).floor().clamp(0.0, N as f64) as usize;
        let max_x = p0.x.max(p1.x).max(p2.x).ceil().clamp(0.0, N as f64) as usize;
        let min_z = p0.y.min(p1.y).min(p2.y).floor().clamp(0.0, N as f64) as usize;
        let max_z = p0.y.max(p1.y).max(p2.y).ceil().clamp(0.0, N as f64) as usize;
        let inv_det = 1.0 / det;
        for cz in min_z..=max_z {
            for cx in min_x..=max_x {
                let v = glam::DVec2::new(cx as f64, cz as f64) - p0;
                let w1 = v.perp_dot(e2) * inv_det;
                let w2 = e1.perp_dot(v) * inv_det;
                let w0 = 1.0 - w1 - w2;
                if w0 < -1.0e-5 || w1 < -1.0e-5 || w2 < -1.0e-5 {
                    continue;
                }
                let y_water = w0 * y0 + w1 * y1 + w2 * y2;
                let target_y = (y_water - bed_depth_local) as f32;
                let idx = cz * EDGE + cx;
                if heights_local[idx].is_finite()
                    && target_y.is_finite()
                    && target_y < heights_local[idx]
                {
                    if let Some(proj) = projected.as_deref_mut() {
                        let delta_m = f64::from(heights_local[idx] - target_y) * frame.grid_scale.y;
                        let ecef = frame
                            .local_to_ecef(DVec3::from_array(proj[idx].to_array().map(f64::from)));
                        let down = vearth_core::ellipsoid::geodetic_normal(ecef);
                        proj[idx] = frame.ecef_to_local(ecef - down * delta_m).as_vec3();
                    }
                    heights_local[idx] = target_y;
                }
            }
        }
    }
}

fn water_may_need_carve(
    frame: &ChunkFrame,
    heights_local: &[f32; EDGE * EDGE],
    water: &[crate::water_surface::WaterTriangle],
) -> bool {
    for wt in water {
        let xs = [wt.vertices[0][0], wt.vertices[1][0], wt.vertices[2][0]];
        let ys = [wt.vertices[0][1], wt.vertices[1][1], wt.vertices[2][1]];
        let zs = [wt.vertices[0][2], wt.vertices[1][2], wt.vertices[2][2]];
        if xs.iter().chain(&ys).chain(&zs).any(|v| !v.is_finite()) {
            continue;
        }
        let max_depth = if wt.kind.is_ocean() { 1.5 } else { 1.2 } / frame.grid_scale.y;
        let min_y = f64::from(ys[0].min(ys[1]).min(ys[2]));
        let threshold = (min_y - max_depth) as f32;
        let min_x = f64::from(xs[0].min(xs[1]).min(xs[2]))
            .floor()
            .clamp(0.0, N as f64) as usize;
        let max_x = f64::from(xs[0].max(xs[1]).max(xs[2]))
            .ceil()
            .clamp(0.0, N as f64) as usize;
        let min_z = f64::from(zs[0].min(zs[1]).min(zs[2]))
            .floor()
            .clamp(0.0, N as f64) as usize;
        let max_z = f64::from(zs[0].max(zs[1]).max(zs[2]))
            .ceil()
            .clamp(0.0, N as f64) as usize;
        for cz in min_z..=max_z {
            for cx in min_x..=max_x {
                let h = heights_local[cz * EDGE + cx];
                if h.is_finite() && h > threshold {
                    return true;
                }
            }
        }
    }
    false
}

fn grid_decimation_error_m(heights_local: &[f32; EDGE * EDGE], scale_y: f64, step: usize) -> f32 {
    let mut max_err = 0.0_f32;
    let inv_step = 1.0 / step as f32;
    for bz in (0..N).step_by(step) {
        for bx in (0..N).step_by(step) {
            let h00 = heights_local[bz * EDGE + bx];
            let h10 = heights_local[bz * EDGE + bx + step];
            let h01 = heights_local[(bz + step) * EDGE + bx];
            let h11 = heights_local[(bz + step) * EDGE + bx + step];
            for dz in 0..=step {
                let fz = dz as f32 * inv_step;
                let row = (bz + dz) * EDGE + bx;
                for dx in 0..=step {
                    if (dx == 0 || dx == step) && (dz == 0 || dz == step) {
                        continue;
                    }
                    let fx = dx as f32 * inv_step;
                    let h = heights_local[row + dx];
                    let h_tri = if fz <= fx {
                        h00 + (h10 - h00) * fx + (h11 - h10) * fz
                    } else {
                        h00 + (h11 - h01) * fx + (h01 - h00) * fz
                    };
                    let h_bi = (1.0 - fz) * ((1.0 - fx) * h00 + fx * h10)
                        + fz * ((1.0 - fx) * h01 + fx * h11);
                    let err = (h - h_tri).abs().max((h - h_bi).abs());
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
        }
    }
    (f64::from(max_err) * scale_y) as f32
}

fn tint_max_delta(a: [u8; 3], b: [u8; 3]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}

fn surface_uniform_for_step(
    appearance: &[[SurfaceAppearance; N]; N],
    shading: Option<&[TerrainCornerShading; EDGE * EDGE]>,
    step: usize,
    level: u8,
    require_whole_cell_uniform: bool,
) -> bool {
    if require_whole_cell_uniform {
        let base = appearance[0][0];
        let base_natural = natural_family(base.material).is_some();
        for row in appearance {
            for &cell in row {
                if cell.material != base.material {
                    return false;
                }
                if !base_natural && tint_max_delta(cell.tint, base.tint) > 12 {
                    return false;
                }
            }
        }
    }
    let inv_step = 1.0 / step as f32;
    let check_shading_detail = shading.is_some() && (require_whole_cell_uniform || level > 14);
    for bz in (0..N).step_by(step) {
        for bx in (0..N).step_by(step) {
            let base = appearance[bz][bx];
            let base_natural = natural_family(base.material).is_some();
            if !require_whole_cell_uniform {
                for dz in 0..step {
                    for dx in 0..step {
                        let cell = appearance[bz + dz][bx + dx];
                        let cell_natural = natural_family(cell.material).is_some();
                        if base_natural != cell_natural {
                            return false;
                        }
                        if (level > 13 || !base_natural) && cell.material != base.material {
                            return false;
                        }
                        if !base_natural && tint_max_delta(cell.tint, base.tint) > 12 {
                            return false;
                        }
                    }
                }
            }
            if check_shading_detail && let Some(sh) = shading {
                let c00 = sh[bz * EDGE + bx];
                let c10 = sh[bz * EDGE + bx + step];
                let c01 = sh[(bz + step) * EDGE + bx];
                let c11 = sh[(bz + step) * EDGE + bx + step];
                let corner_classes =
                    [c00, c10, c01, c11].map(|c| (natural_family(c.material), c.subtype & 3));
                let tint_limit = if require_whole_cell_uniform { 24 } else { 28 };
                let n_avg =
                    (c00.normal() + c10.normal() + c01.normal() + c11.normal()).normalize_or_zero();
                for dz in 0..=step {
                    let fz = dz as f32 * inv_step;
                    for dx in 0..=step {
                        if (dx == 0 || dx == step) && (dz == 0 || dz == step) {
                            continue;
                        }
                        let s = sh[(bz + dz) * EDGE + (bx + dx)];
                        let class = (natural_family(s.material), s.subtype & 3);
                        if !corner_classes.contains(&class) {
                            return false;
                        }
                        if level > 13 {
                            let fx = dx as f32 * inv_step;
                            let interp_tint = std::array::from_fn(|ch| {
                                let t0 = (1.0 - fx) * f32::from(c00.tint[ch])
                                    + fx * f32::from(c10.tint[ch]);
                                let t1 = (1.0 - fx) * f32::from(c01.tint[ch])
                                    + fx * f32::from(c11.tint[ch]);
                                ((1.0 - fz) * t0 + fz * t1).round().clamp(0.0, 255.0) as u8
                            });
                            if tint_max_delta(s.tint, interp_tint) > tint_limit {
                                return false;
                            }
                            if level > 14
                                && n_avg.length_squared() > 0.25
                                && s.normal().dot(n_avg) < SMOOTH_CREASE_COS
                            {
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

fn choose_grid_step(
    frame: &ChunkFrame,
    heights_local: &[f32; EDGE * EDGE],
    source: &TerrainSurfaceData,
    appearance: &[[SurfaceAppearance; N]; N],
    full_grid: bool,
    will_polygon_carve: bool,
) -> (usize, f32) {
    let level = frame.addr.cell.level;
    // Curved globe shells (`level < 11`) stay 32×32 for ellipsoid fidelity.
    // Near-camera walking/driving/flora LODs (`level >= 17`) stay 32×32 so
    // rendered triangles match `TerrainCollision` to `< 1e-6` and flora
    // surface changes never alter terrain mesh topology.
    if !(11..=16).contains(&level) || !full_grid || will_polygon_carve {
        return (1, 0.0);
    }
    let sample_pitch_m = frame.grid_scale.x.max(frame.grid_scale.z) as f32;
    // At L14, an 8×8 chord spans ~76 m whose Earth-curvature sagitta (~0.15 mm)
    // exceeds the dry-bank sub-millimetre invariance bound; L14 decimates to
    // 16×16 while L11..=L13 and L15..=L16 can decimate all the way to 8×8.
    let allow_8x8 = level != 14;
    if allow_8x8 {
        let err_8 = grid_decimation_error_m(heights_local, frame.grid_scale.y, 4);
        let tol_8 = 0.12 * sample_pitch_m;
        let coarse_distant = level <= 13 && sample_pitch_m >= 18.0;
        if err_8 <= tol_8
            && surface_uniform_for_step(
                appearance,
                source.shading.as_deref(),
                4,
                level,
                !coarse_distant,
            )
        {
            return (4, err_8);
        }
    }
    let err_16 = grid_decimation_error_m(heights_local, frame.grid_scale.y, 2);
    let tol_16 = if level <= 14 {
        0.25 * sample_pitch_m
    } else {
        0.16 * sample_pitch_m
    };
    if err_16 <= tol_16
        && surface_uniform_for_step(appearance, source.shading.as_deref(), 2, level, false)
    {
        return (2, err_16);
    }
    (1, 0.0)
}

pub(crate) fn build_with_water(
    frame: &ChunkFrame,
    source: &TerrainSurfaceData,
    appearance: &[[SurfaceAppearance; N]; N],
    water: &[crate::water_surface::WaterTriangle],
) -> TerrainGeometry {
    let exact_globe = frame.addr.cell.level < 11;
    let mut projected = exact_globe.then(|| Box::new([Vec3::ZERO; EDGE * EDGE]));
    let mut heights_local = Box::new(std::array::from_fn(|i| {
        let (x, z) = (i % EDGE, i / EDGE);
        let (surface, offset) = frame.column_surface(x as f64 / N as f64, z as f64 / N as f64);
        if let Some(projected) = &mut projected {
            let normal = vearth_core::ellipsoid::geodetic_normal(surface);
            projected[i] = frame
                .ecef_to_local(surface + normal * f64::from(source.heights_m[i]))
                .as_vec3();
        }
        ((f64::from(source.heights_m[i]) + offset) / frame.grid_scale.y) as f32
    }));
    let allow_polygon_carve = frame.addr.cell.level >= POLYGON_WATER_CARVE_MIN_LEVEL;
    if !allow_polygon_carve && !water.is_empty() {
        depress_coarse_water_bed(frame, water, &mut heights_local, &mut projected);
    }
    let mut collision = TerrainCollision {
        heights_local,
        source_columns: source.source_columns,
    };
    let full_grid = collision.source_columns.iter().all(|&row| row == u32::MAX)
        && collision
            .heights_local
            .iter()
            .all(|height| height.is_finite());
    let will_polygon_carve = allow_polygon_carve
        && !water.is_empty()
        && water_may_need_carve(frame, &collision.heights_local, water);
    let (step, decimation_err_m) = choose_grid_step(
        frame,
        &collision.heights_local,
        source,
        appearance,
        full_grid,
        will_polygon_carve,
    );
    let grid_dim = N / step;
    // Corner normals are shared by up to six emitted vertices. Keep the
    // decode/re-encode arithmetic, including octahedral boundary rounding.
    let shading_normals = source
        .shading
        .as_ref()
        .filter(|_| {
            full_grid
                && appearance
                    .iter()
                    .flatten()
                    .any(|owner| natural_family(owner.material).is_some())
        })
        .map(|shading| {
            Box::new(std::array::from_fn::<_, { EDGE * EDGE }, _>(|i| {
                let normal = shading[i].normal();
                (normal, encode_surface_normal(0, normal.to_array()))
            }))
        });
    let mut mesh = if full_grid {
        // Match Vec's growth headroom: streamed trees can append to this batch.
        MeshBuffers {
            vertices: Vec::with_capacity(
                (grid_dim * grid_dim * 6 + grid_dim * 4 * 4).next_power_of_two(),
            ),
            indices: Vec::with_capacity(
                (grid_dim * grid_dim * 6 + grid_dim * 4 * 6).next_power_of_two(),
            ),
        }
    } else {
        // Missing or sparse terrain retains demand-driven allocation.
        MeshBuffers::default()
    };
    for z in (0..N).step_by(step) {
        for x in (0..N).step_by(step) {
            if step == 1 && collision.source_columns[z] & (1 << x) == 0 {
                continue;
            }
            let corners = [
                z * EDGE + x,
                z * EDGE + x + step,
                (z + step) * EDGE + x + step,
                (z + step) * EDGE + x,
            ];
            if corners
                .iter()
                .any(|i| !collision.heights_local[*i].is_finite())
            {
                if step == 1 {
                    collision.source_columns[z] &= !(1 << x);
                }
                continue;
            }
            let points = corners.map(|i| {
                projected.as_ref().map_or_else(
                    || {
                        Vec3::new(
                            (i % EDGE) as f32,
                            collision.heights_local[i],
                            (i / EDGE) as f32,
                        )
                    },
                    |p| p[i],
                )
            });
            let owner = appearance[z][x];
            let owner_family = natural_family(owner.material);
            for triangle in [[0, 3, 2], [0, 2, 1]] {
                let geometric = (points[triangle[1]] - points[triangle[0]])
                    .cross(points[triangle[2]] - points[triangle[0]])
                    .normalize();
                let base = mesh.vertices.len() as u32;
                let mut geometric_encoded = None;
                for i in triangle {
                    let source_corner = source.shading.as_ref().map(|s| s[corners[i]]);
                    let (normal, tint, family, subtype) = if owner_family.is_some() {
                        source_corner.map_or((None, owner.tint, owner_family, 0u8), |s| {
                            let prepared =
                                shading_normals.as_ref().map(|normals| normals[corners[i]]);
                            let n = prepared.map_or_else(|| s.normal(), |prepared| prepared.0);
                            (
                                (n.dot(geometric) >= SMOOTH_CREASE_COS).then(|| {
                                    prepared.map_or_else(
                                        || encode_surface_normal(0, n.to_array()),
                                        |prepared| prepared.1,
                                    )
                                }),
                                s.tint,
                                natural_family(s.material),
                                s.subtype & 3,
                            )
                        })
                    } else {
                        let tint = source_corner
                            .filter(|_| material::is_field_surface(owner.material))
                            .map_or(owner.tint, |s| {
                                crate::terrain_pigment::apply_multiplier(owner.tint, s.pigment)
                            });
                        (None, tint, None, 0u8)
                    };
                    let payload = family.map_or(2 | (3 << 3), |family| {
                        TERRAIN_BLEND_FACE | (family << 3) | (u32::from(subtype & 3) << 13)
                    }) | (u32::from(owner.material) << 5);
                    mesh.vertices.push(SurfaceVertex {
                        pos: points[i].to_array(),
                        face_ao: payload
                            | normal.unwrap_or_else(|| {
                                *geometric_encoded.get_or_insert_with(|| {
                                    encode_surface_normal(0, geometric.to_array())
                                })
                            }),
                        rgba: [tint[0], tint[1], tint[2], 255],
                    });
                }
                mesh.indices.extend([base, base + 1, base + 2]);
            }
        }
    }
    let conditioned_boundary = if !will_polygon_carve || mesh.indices.is_empty() {
        None
    } else {
        water_bed::carve(frame, &mesh, water, &mut collision.source_columns).map(|conditioned| {
            mesh = conditioned.mesh;
            conditioned.boundary
        })
    };
    // Normal columns are already represented by the compact heightfield.
    // Only altered shore/bank geometry and the true coarse globe need stored
    // metric triangles; visual skirts never participate in collision.
    let triangles = if !exact_globe && collision.source_columns.iter().all(|&row| row == u32::MAX) {
        Vec::new()
    } else {
        let metric = crate::collision::MetricFrame::of(frame);
        mesh.indices
            .chunks_exact(3)
            .filter_map(|ids| {
                let points = [0, 1, 2].map(|i| mesh.vertices[ids[i] as usize].pos);
                if !exact_globe {
                    let p = points.map(|p| DVec3::from_array(p.map(f64::from)));
                    let center = (p[0] + p[1] + p[2]) / 3.0;
                    let x = center.x.floor().clamp(0.0, (N - 1) as f64) as usize;
                    let z = center.z.floor().clamp(0.0, (N - 1) as f64) as usize;
                    if (p[1] - p[0]).cross(p[2] - p[0]).y > 0.0
                        && collision.source_columns[z] & (1 << x) != 0
                    {
                        return None;
                    }
                }
                crate::collision::triangle_from_local(points, &metric)
            })
            .collect()
    };
    // Direct skirts seal mixed-resolution T junctions (including 8/16/32
    // adaptive grids). They are visibility closures only; ground queries
    // continue to use the shared height field.
    let lo = source
        .heights_m
        .iter()
        .copied()
        .filter(|h| h.is_finite())
        .fold(f32::INFINITY, f32::min);
    let hi = source
        .heights_m
        .iter()
        .copied()
        .filter(|h| h.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let pitch_m = frame.grid_scale.x.max(frame.grid_scale.z);
    let depth_m = (f64::from(hi - lo) * 1.25)
        .max(pitch_m * (2.0_f64).max(step as f64 * 0.75))
        .max(f64::from(decimation_err_m) * 2.0 + pitch_m * 0.5)
        .max(0.25);
    let depth = (depth_m / frame.grid_scale.y) as f32;
    let drop_skirt = |p: Vec3| -> Vec3 {
        if exact_globe {
            let ecef = frame.local_to_ecef(DVec3::from_array(p.to_array().map(f64::from)));
            let down = vearth_core::ellipsoid::geodetic_normal(ecef);
            frame.ecef_to_local(ecef - down * depth_m).as_vec3()
        } else {
            p - Vec3::Y * depth
        }
    };
    let skirt_first_index = mesh.indices.len() as u32;
    if let Some(boundary) = conditioned_boundary {
        if exact_globe {
            for [a, b] in boundary {
                let top0 = Vec3::from_array(a.pos);
                let top1 = Vec3::from_array(b.pos);
                let bot1 = drop_skirt(top1);
                let bot0 = drop_skirt(top0);
                let n = (top1 - top0).cross(bot1 - top0);
                if n.length_squared() < 1e-20 {
                    continue;
                }
                let mut vertices = [a, b, b, a];
                vertices[2].pos = bot1.to_array();
                vertices[3].pos = bot0.to_array();
                let encoded = encode_surface_normal(0, n.normalize().to_array());
                for v in &mut vertices {
                    // Preserve smooth corner normals and terrain-blend metadata on
                    // natural terrain edges so exposed LOD skirts match the ground.
                    if (v.face_ao & (SURFACE_NORMAL_FLAG | 7))
                        != (SURFACE_NORMAL_FLAG | TERRAIN_BLEND_FACE)
                    {
                        v.face_ao = (v.face_ao & 0x7fff) | (encoded & !0x7fff);
                    }
                }
                let first = mesh.vertices.len() as u32;
                mesh.vertices.extend(vertices);
                mesh.indices
                    .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
            }
        } else {
            water_bed::append_skirts(&mut mesh, boundary, depth);
        }
    } else {
        for i in (0..N).step_by(step) {
            for (a, b, x, z) in [
                ((i, 0), (i + step, 0), i, 0),
                ((N, i), (N, i + step), N - step, i),
                ((i + step, N), (i, N), i, N - step),
                ((0, i + step), (0, i), 0, i),
            ] {
                if step == 1 && collision.source_columns[z] & (1 << x) == 0 {
                    continue;
                }
                let indices = [a.1 * EDGE + a.0, b.1 * EDGE + b.0];
                let top = indices.map(|j| {
                    projected.as_ref().map_or_else(
                        || {
                            Vec3::new(
                                (j % EDGE) as f32,
                                collision.heights_local[j],
                                (j / EDGE) as f32,
                            )
                        },
                        |p| p[j],
                    )
                });
                if top.iter().any(|p| !p.is_finite()) {
                    continue;
                }
                let points = [top[0], top[1], drop_skirt(top[1]), drop_skirt(top[0])];
                let normal = (points[1] - points[0])
                    .cross(points[2] - points[0])
                    .normalize();
                let owner = appearance[z][x];
                let owner_family = natural_family(owner.material);
                let fallback_face_ao = encode_surface_normal(
                    2 | (3 << 3) | (u32::from(owner.material) << 5),
                    normal.to_array(),
                );
                let base = mesh.vertices.len() as u32;
                for (j, point) in points.into_iter().enumerate() {
                    let corner_idx = indices[usize::from(j == 1 || j == 2)];
                    let (tint, face_ao) =
                        if let Some(s) = source.shading.as_ref().map(|sh| sh[corner_idx]) {
                            let corner_face_ao = if owner_family.is_some() {
                                if let Some(family) = natural_family(s.material) {
                                    let encoded_n = shading_normals.as_ref().map_or_else(
                                        || encode_surface_normal(0, s.normal().to_array()),
                                        |normals| normals[corner_idx].1,
                                    );
                                    (TERRAIN_BLEND_FACE
                                        | (family << 3)
                                        | (u32::from(s.subtype & 3) << 13)
                                        | (u32::from(owner.material) << 5))
                                        | (encoded_n & !0x7fff)
                                } else {
                                    fallback_face_ao
                                }
                            } else {
                                fallback_face_ao
                            };
                            (s.tint, corner_face_ao)
                        } else {
                            (owner.tint, fallback_face_ao)
                        };
                    mesh.vertices.push(SurfaceVertex {
                        pos: point.to_array(),
                        face_ao,
                        rgba: [tint[0], tint[1], tint[2], 255],
                    });
                }
                mesh.indices
                    .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }
    let _ = skirt_first_index;
    // Keep terrain skirts in sun shadow maps: omitting skirts opens S2 LOD
    // seams to grazing low-sun light leaks across steep coastal cliffs.
    TerrainGeometry {
        mesh,
        collision: (!exact_globe).then_some(collision),
        triangles,
        shadow_omissions: Vec::new(),
    }
}

fn natural_family(mat: u8) -> Option<u32> {
    match mat {
        material::SAND | material::SOIL | material::SALT | material::SEABED => Some(0),
        material::GRASS | material::WETLAND => Some(1),
        material::ROCK | material::VOLCANIC => Some(2),
        material::SNOW | material::ICE => Some(3),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::{cell::CellId, cubesphere::Face};
    fn frame() -> ChunkFrame {
        ChunkFrame::of(ChunkAddr {
            cell: CellId {
                face: Face(0),
                level: 17,
                i: 65536,
                j: 65536,
            },
            k: 0,
        })
    }

    #[test]
    fn missing_and_sparse_terrain_preserve_demand_driven_mesh_allocation() {
        use crate::water_surface::WaterTriangle;
        use vearth_data::vectors::WaterRegionKind;

        let frame = frame();
        let appearance = [[SurfaceAppearance {
            material: material::GRASS,
            tint: [83, 127, 62],
        }; N]; N];
        let mut source = TerrainSurfaceData {
            heights_m: Box::new([40.0; EDGE * EDGE]),
            shading: Some(Box::new(
                [TerrainCornerShading::new([0.2, 0.9, 0.1], material::GRASS, [70, 120, 80]);
                    EDGE * EDGE],
            )),
            source_columns: [0; N],
        };
        for kind in [WaterRegionKind::Ocean, WaterRegionKind::InlandWater] {
            let water = [WaterTriangle {
                vertices: [[0.0, 30.0, 0.0], [0.0, 30.0, 32.0], [32.0, 30.0, 32.0]],
                kind,
                depth_m: 3.0,
            }];
            let missing = build_with_water(&frame, &source, &appearance, &water);
            assert!(missing.mesh.vertices.is_empty() && missing.mesh.indices.is_empty());
            assert_eq!(missing.mesh.vertices.capacity(), 0);
            assert_eq!(missing.mesh.indices.capacity(), 0);
            assert!(missing.triangles.is_empty());
            assert_eq!(missing.collision.unwrap().source_columns, [0; N]);
        }

        source.source_columns.fill(u32::MAX);
        let full = build(&frame, &source, &appearance);
        for (x, z) in [(3, 5), (0, 0), (N - 1, N - 1)] {
            source.source_columns.fill(0);
            source.source_columns[z] = 1 << x;
            let sparse = build(&frame, &source, &appearance);
            let first = (z * N + x) * 6;
            assert_eq!(
                &sparse.mesh.vertices[..6],
                &full.mesh.vertices[first..first + 6]
            );
            let mut original_vertices = Vec::new();
            for &vertex in &sparse.mesh.vertices {
                original_vertices.push(vertex);
            }
            let mut original_indices = Vec::new();
            for indices in sparse.mesh.indices[..6].chunks_exact(3) {
                original_indices.extend_from_slice(indices);
            }
            for indices in sparse.mesh.indices[6..].chunks_exact(6) {
                original_indices.extend_from_slice(indices);
            }
            assert_eq!(
                sparse.mesh.vertices.capacity(),
                original_vertices.capacity()
            );
            assert_eq!(sparse.mesh.indices.capacity(), original_indices.capacity());
        }

        source.source_columns.fill(u32::MAX);
        source.heights_m.fill(f32::NAN);
        let invalid = build(&frame, &source, &appearance);
        assert_eq!(invalid.mesh.vertices.capacity(), 0);
        assert_eq!(invalid.mesh.indices.capacity(), 0);
        assert_eq!(invalid.collision.unwrap().source_columns, [0; N]);
    }

    #[test]
    fn shared_corner_preparation_preserves_all_normal_codes_and_crease_payloads() {
        let materials = [
            material::GRASS,
            material::ROCK,
            material::SNOW,
            material::SAND,
            material::SOIL,
            material::ASPHALT,
            material::FIELD_CROP,
        ];
        let appearance = std::array::from_fn(|z| {
            std::array::from_fn(|x| SurfaceAppearance {
                material: materials[(z * N + x) % materials.len()],
                tint: [83, 127, 62],
            })
        });
        for block in 0..16 {
            let frame = frame();
            let source = TerrainSurfaceData {
                heights_m: Box::new(std::array::from_fn(|i| {
                    40.0 + ((i * 17 % 31) as f32 - 15.0) * 0.4
                })),
                shading: Some(Box::new(std::array::from_fn(|i| TerrainCornerShading {
                    normal_oct: ((block * 1024 + i) & 0x3fff) as u16,
                    material: materials[(i / 7) % materials.len()],
                    subtype: (i % 4) as u8,
                    tint: [i as u8, (i / 3) as u8, (i / 5) as u8],
                    pigment: crate::terrain_pigment::NEUTRAL,
                }))),
                source_columns: [u32::MAX; N],
            };
            let geometry = build(&frame, &source, &appearance);
            for z in 0..N {
                for x in 0..N {
                    let corners = [
                        z * EDGE + x,
                        z * EDGE + x + 1,
                        (z + 1) * EDGE + x + 1,
                        (z + 1) * EDGE + x,
                    ];
                    let owner = appearance[z][x];
                    for (triangle_index, triangle) in [[0, 3, 2], [0, 2, 1]].into_iter().enumerate()
                    {
                        let first = (z * N + x) * 6 + triangle_index * 3;
                        let vertices = &geometry.mesh.vertices[first..first + 3];
                        let points = [0, 1, 2].map(|i| Vec3::from_array(vertices[i].pos));
                        let geometric = (points[1] - points[0])
                            .cross(points[2] - points[0])
                            .normalize();
                        for (vertex, corner) in vertices.iter().zip(triangle.map(|i| corners[i])) {
                            let s = source.shading.as_ref().unwrap()[corner];
                            let (normal, tint, family, subtype) =
                                if natural_family(owner.material).is_some() {
                                    let n = s.normal();
                                    (
                                        if n.dot(geometric) >= SMOOTH_CREASE_COS {
                                            n
                                        } else {
                                            geometric
                                        },
                                        s.tint,
                                        natural_family(s.material),
                                        s.subtype & 3,
                                    )
                                } else {
                                    (geometric, owner.tint, None, 0)
                                };
                            let payload = family.map_or(2 | (3 << 3), |family| {
                                TERRAIN_BLEND_FACE | (family << 3) | (u32::from(subtype & 3) << 13)
                            }) | (u32::from(owner.material) << 5);
                            assert_eq!(
                                vertex.face_ao,
                                encode_surface_normal(payload, normal.to_array()),
                                "normal={}",
                                s.normal_oct
                            );
                            assert_eq!(vertex.rgba, [tint[0], tint[1], tint[2], 255]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn direct_terrain_collision_matches_every_rendered_triangle() {
        let frame = frame();
        let source = TerrainSurfaceData {
            heights_m: Box::new(std::array::from_fn(|i| {
                (i % EDGE) as f32 * 0.231 + (i / EDGE) as f32 * 0.112 + 12.34567
            })),
            shading: None,
            source_columns: [u32::MAX; N],
        };
        let geometry = build(
            &frame,
            &source,
            &[[SurfaceAppearance {
                material: material::GRASS,
                tint: [80, 120, 65],
            }; N]; N],
        );
        assert_eq!(geometry.mesh.indices.len(), N * N * 6 + N * 4 * 6);
        for indices in geometry.mesh.indices.chunks_exact(3) {
            let p = [0, 1, 2].map(|i| {
                DVec3::from_array(
                    geometry.mesh.vertices[indices[i] as usize]
                        .pos
                        .map(f64::from),
                )
            });
            if (p[1] - p[0]).cross(p[2] - p[0]).y.abs() < 1e-12 {
                continue;
            }
            let centroid = (p[0] + p[1] + p[2]) / 3.0;
            assert!(
                (geometry
                    .collision
                    .as_ref()
                    .unwrap()
                    .sample_local(centroid.x, centroid.z)
                    .unwrap()
                    - centroid.y)
                    .abs()
                    < 1.0e-6
            );
            assert!((p[1] - p[0]).cross(p[2] - p[0]).y > 0.0);
        }
        assert!(
            geometry
                .collision
                .as_ref()
                .unwrap()
                .heights_local
                .iter()
                .any(|h| (h * 64.0).fract().abs() > 0.001)
        );
    }
    #[test]
    fn terrain_masks_only_explicit_missing_surfaces() {
        let mut collision = TerrainCollision {
            heights_local: Box::new([2.0; EDGE * EDGE]),
            source_columns: [u32::MAX; N],
        };
        collision.source_columns[3] &= !(1 << 4);
        assert_eq!(collision.sample_local(4.5, 3.5), None);
        assert_eq!(collision.sample_local(5.5, 3.5), Some(2.0));
        assert_eq!(collision.sample_local(32.0, 32.0), Some(2.0));
        assert_eq!(collision.sample_local(f64::NAN, 0.0), None);
    }
    #[test]
    fn coarse_globe_borders_use_shared_ecef_positions_and_exact_triangle_queries() {
        for level in [3, 5, 8, 10] {
            let i = (1 << level) / 2;
            let j = (1 << level) * 3 / 5;
            let a = ChunkFrame::of(ChunkAddr {
                cell: CellId {
                    face: Face(0),
                    level,
                    i,
                    j,
                },
                k: 0,
            });
            let b = ChunkFrame::of(ChunkAddr {
                cell: CellId {
                    face: Face(0),
                    level,
                    i: i + 1,
                    j,
                },
                k: 0,
            });
            let source = TerrainSurfaceData {
                heights_m: Box::new([100.0; EDGE * EDGE]),
                shading: None,
                source_columns: [u32::MAX; N],
            };
            let appearance = [[SurfaceAppearance {
                material: material::GRASS,
                tint: [90, 120, 80],
            }; N]; N];
            let ga = build(&a, &source, &appearance);
            let gb = build(&b, &source, &appearance);
            assert!(ga.collision.is_none() && gb.collision.is_none());
            assert_eq!(ga.triangles.len(), N * N * 2);
            let top_count = N * N * 6;
            for z in [0, 7, 16, 25, 32] {
                let (p, _) = a.column_surface(1.0, z as f64 / N as f64);
                let expected = p + vearth_core::ellipsoid::geodetic_normal(p) * 100.0;
                let nearest = |frame: &ChunkFrame, g: &TerrainGeometry| {
                    g.mesh.vertices[..top_count]
                        .iter()
                        .map(|v| frame.local_to_ecef(DVec3::from_array(v.pos.map(f64::from))))
                        .min_by(|p, q| {
                            p.distance_squared(expected)
                                .total_cmp(&q.distance_squared(expected))
                        })
                        .unwrap()
                };
                let pa = nearest(&a, &ga);
                let pb = nearest(&b, &gb);
                let tolerance = a.grid_scale.max_element() * 8e-6;
                assert!(
                    pa.distance(pb) < tolerance,
                    "L{level}: {} metre gap",
                    pa.distance(pb)
                );
                assert!(pa.distance(expected) < tolerance);
            }
        }
    }

    #[test]
    fn direct_skirts_cover_mixed_lod_edge_height_variation() {
        let frame = frame();
        let source = TerrainSurfaceData {
            heights_m: Box::new(std::array::from_fn(|i| {
                100.0 + 30.0 * (i as f32 * 0.19).sin()
            })),
            shading: None,
            source_columns: [u32::MAX; N],
        };
        let geometry = build(
            &frame,
            &source,
            &[[SurfaceAppearance {
                material: material::ROCK,
                tint: [110, 115, 109],
            }; N]; N],
        );
        let skirts = &geometry.mesh.vertices[N * N * 6..];
        assert_eq!(skirts.len(), N * 4 * 4);
        for quad in skirts.chunks_exact(4) {
            assert_eq!(
                (quad[0].pos[0], quad[0].pos[2]),
                (quad[3].pos[0], quad[3].pos[2])
            );
            assert_eq!(
                (quad[1].pos[0], quad[1].pos[2]),
                (quad[2].pos[0], quad[2].pos[2])
            );
            assert!((quad[0].pos[1] - quad[3].pos[1]) * frame.grid_scale.y as f32 > 60.0);
        }
        assert!(geometry.triangles.is_empty());
        assert!(geometry.collision.is_some());
    }

    #[test]
    fn exact_globe_skirts_drop_radially_along_local_geodetic_down() {
        let frame = ChunkFrame::of(ChunkAddr {
            cell: CellId {
                face: Face(0),
                level: 5,
                i: 16,
                j: 19,
            },
            k: 0,
        });
        let source = TerrainSurfaceData {
            heights_m: Box::new([250.0; EDGE * EDGE]),
            shading: None,
            source_columns: [u32::MAX; N],
        };
        let geometry = build(
            &frame,
            &source,
            &[[SurfaceAppearance {
                material: material::ROCK,
                tint: [110, 115, 109],
            }; N]; N],
        );
        let skirts = &geometry.mesh.vertices[N * N * 6..];
        assert_eq!(skirts.len(), N * 4 * 4);
        for quad in skirts.chunks_exact(4) {
            let top = frame.local_to_ecef(DVec3::from_array(quad[0].pos.map(f64::from)));
            let bot = frame.local_to_ecef(DVec3::from_array(quad[3].pos.map(f64::from)));
            let delta = top - bot;
            let up = vearth_core::ellipsoid::geodetic_normal(top);
            assert!(
                delta.normalize().dot(up) > 0.9999,
                "coarse globe skirt must drop strictly along radial geodetic down: dot={}",
                delta.normalize().dot(up)
            );
        }
    }

    #[test]
    fn natural_terrain_skirts_omit_shadows_and_inherit_smooth_corner_normals() {
        let frame = frame();
        let shading = Box::new(std::array::from_fn(|_| {
            let mut s =
                TerrainCornerShading::new([0.05, 0.998, -0.03], material::SAND, [220, 155, 95]);
            s.subtype = 1;
            s
        }));
        let source = TerrainSurfaceData {
            heights_m: Box::new([950.0; EDGE * EDGE]),
            shading: Some(shading),
            source_columns: [u32::MAX; N],
        };
        let geometry = build(
            &frame,
            &source,
            &[[SurfaceAppearance {
                material: material::SAND,
                tint: [220, 155, 95],
            }; N]; N],
        );
        assert!(geometry.shadow_omissions.is_empty());

        let skirts = &geometry.mesh.vertices[N * N * 6..];
        assert_eq!(skirts.len(), N * 4 * 4);
        for v in skirts {
            assert_eq!(
                v.face_ao & (SURFACE_NORMAL_FLAG | 7),
                SURFACE_NORMAL_FLAG | TERRAIN_BLEND_FACE,
                "natural terrain skirt must preserve TERRAIN_BLEND_FACE"
            );
            assert_eq!(
                (v.face_ao >> 13) & 3,
                1,
                "skirt must preserve corner subtype"
            );
            let n = Vec3::from_array(decode_surface_normal(v.face_ao).unwrap());
            assert!(
                n.y > 0.95,
                "natural terrain skirt must inherit smooth upward ground normal: {n:?}"
            );
        }
    }

    #[test]
    fn adaptive_grid_selects_8_16_32_by_error_and_material_boundaries() {
        let frame15 = ChunkFrame::of(ChunkAddr {
            cell: CellId {
                face: Face(0),
                level: 15,
                i: 1 << 14,
                j: 1 << 14,
            },
            k: 0,
        });
        let pitch_m = frame15.grid_scale.x.max(frame15.grid_scale.z) as f32;
        let uniform_grass = [[SurfaceAppearance {
            material: material::GRASS,
            tint: [85, 125, 65],
        }; N]; N];

        // 1. Flat uniform terrain at L15 (and L12) -> 8×8 (128 top + 32 skirt = 160 tris).
        let flat = TerrainSurfaceData {
            heights_m: Box::new([100.0; EDGE * EDGE]),
            shading: None,
            source_columns: [u32::MAX; N],
        };
        let g_flat = build(&frame15, &flat, &uniform_grass);
        assert_eq!(g_flat.mesh.indices.len(), 8 * 8 * 6 + 8 * 4 * 6);
        assert!(g_flat.shadow_omissions.is_empty());

        let frame12 = ChunkFrame::of(ChunkAddr {
            cell: CellId {
                face: Face(0),
                level: 12,
                i: 1 << 11,
                j: 1 << 11,
            },
            k: 0,
        });
        assert_eq!(
            build(&frame12, &flat, &uniform_grass).mesh.indices.len(),
            8 * 8 * 6 + 8 * 4 * 6
        );

        // 2. Gentle bowl whose 8×8 error exceeds 0.12*pitch (~0.30*pitch) while
        //    16×16 error stays within 0.16*pitch (~0.075*pitch) -> 16×16 (576 tris).
        let mut bowl_h = Box::new([100.0; EDGE * EDGE]);
        let a = (0.30 * pitch_m) / 4.0;
        for z in 0..EDGE {
            for x in 0..EDGE {
                let u = x as f32;
                bowl_h[z * EDGE + x] = 100.0 + a * u * u;
            }
        }
        let bowl = TerrainSurfaceData {
            heights_m: bowl_h,
            shading: None,
            source_columns: [u32::MAX; N],
        };
        let g_bowl = build(&frame15, &bowl, &uniform_grass);
        assert_eq!(g_bowl.mesh.indices.len(), 16 * 16 * 6 + 16 * 4 * 6);

        // 3. Rugged mountain ridge -> full 32×32 (2048 top + 256 skirt = 2304 tris).
        let rugged = TerrainSurfaceData {
            heights_m: Box::new(std::array::from_fn(|i| {
                100.0 + 45.0 * (i as f32 * 0.43).sin()
            })),
            shading: None,
            source_columns: [u32::MAX; N],
        };
        let g_rugged = build(&frame15, &rugged, &uniform_grass);
        assert_eq!(g_rugged.mesh.indices.len(), N * N * 6 + N * 4 * 6);

        // 4. Flat L15 cell with a narrow snow/rock boundary inside a 2×2 block -> stays 32×32.
        let mut mixed = uniform_grass;
        mixed[5][5] = SurfaceAppearance {
            material: material::SNOW,
            tint: [235, 240, 245],
        };
        let g_mixed = build(&frame15, &flat, &mixed);
        assert_eq!(g_mixed.mesh.indices.len(), N * N * 6 + N * 4 * 6);
    }

    #[test]
    fn coarse_l11_to_l13_water_depresses_corners_without_polygon_carve_explosion() {
        use crate::water_surface::WaterTriangle;
        use vearth_data::vectors::WaterRegionKind;

        for level in [11u8, 12, 13] {
            let frame = ChunkFrame::of(ChunkAddr {
                cell: CellId {
                    face: Face(0),
                    level,
                    i: 1 << (level - 1),
                    j: 1 << (level - 1),
                },
                k: 0,
            });
            let source = TerrainSurfaceData {
                heights_m: Box::new([20.0; EDGE * EDGE]),
                shading: None,
                source_columns: [u32::MAX; N],
            };
            let appearance = [[SurfaceAppearance {
                material: material::GRASS,
                tint: [80, 120, 60],
            }; N]; N];
            let (_, offset) = frame.column_surface(0.5, 0.5);
            let water_y = ((20.0 + offset) / frame.grid_scale.y) as f32;
            // Diagonal inland water strip crossing interior corners (10..22).
            let water = [
                WaterTriangle {
                    vertices: [
                        [10.0, water_y, 10.0],
                        [10.0, water_y, 22.0],
                        [22.0, water_y, 22.0],
                    ],
                    kind: WaterRegionKind::Lake,
                    depth_m: 3.0,
                },
                WaterTriangle {
                    vertices: [
                        [10.0, water_y, 10.0],
                        [22.0, water_y, 22.0],
                        [22.0, water_y, 10.0],
                    ],
                    kind: WaterRegionKind::Lake,
                    depth_m: 3.0,
                },
            ];
            let geometry = build_with_water(&frame, &source, &appearance, &water);
            // Must never exceed the 32×32 grid triangle budget (no polygon subdivision).
            assert!(
                geometry.mesh.indices.len() <= N * N * 6 + N * 4 * 6,
                "L{level} water cell exploded to {} indices",
                geometry.mesh.indices.len()
            );
            // Covered interior corner (16, 16) must be depressed below water_y.
            let collision = geometry.collision.as_ref().unwrap();
            let bed_y = collision.heights_local[16 * EDGE + 16];
            let dry_y = collision.heights_local[2 * EDGE + 2];
            assert!(
                bed_y < water_y - (1.0 / frame.grid_scale.y) as f32,
                "L{level} covered bed corner was not depressed: bed={bed_y}, water={water_y}"
            );
            assert!(
                (dry_y - water_y).abs() < 0.05,
                "L{level} dry corner unexpectedly moved: dry={dry_y}, water={water_y}"
            );
        }
    }
}

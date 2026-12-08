//! Global GPU-instanced natural ground cover (slender curved meadow grass tufts,
//! forest-floor shade ferns, standing golden wheat stalks, shoreline reeds,
//! woody forest understory shrubs, and half-buried weathered alpine/shoreline
//! boulders) extracted directly from uploaded terrain cells.
//!
//! Pure sand/desert (`mat_id == 2`) is intentionally excluded so desert dunes
//! and red washes remain pure wind-sculpted terrain without scrub carpets or
//! distance pop-out rings.

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use vearth_core::frame::ChunkFrame;
use vearth_core::mesh::{SurfaceVertex, decode_surface_normal};
use wgpu::util::DeviceExt;

use crate::prepared_render::{PackedRenderCell, TerrainIndices, TerrainVertices};

pub const GROUND_COVER_INNER_M: f64 = 105.0;
pub const GROUND_COVER_OUTER_M: f64 = 175.0;
pub const MAX_GROUND_COVER_INSTANCES: usize = 49_152;
const INITIAL_CAPACITY: usize = 8_192;
const INITIAL_ARENA_CAPACITY: u32 = 65_536;
const MAX_ARENA_CAPACITY: u32 = 1_048_576;
const INITIAL_ACTIVE_CELLS_CAPACITY: usize = 128;
const CULL_WORKGROUP_SIZE: u32 = 64;
const MASK_GRID_N: usize = 16;
/// 5 arched slender 3-segment blades per tuft * 15 vertices (5 triangles) per blade.
const VERTS_PER_TUFT: u32 = 75;
pub const TRIANGLES_PER_TUFT: u64 = (VERTS_PER_TUFT / 3) as u64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundCoverTuft {
    pub origin_ecef: DVec3,
    pub up_ecef: [f32; 3],
    pub color_linear: [f32; 3],
    pub height_m: f32,
    /// Single-blade base half-width in metres (`0.02..0.05 m`), shrub width
    /// (`0.58..1.08 m`), or boulder diameter (`0.46..2.75 m`).
    pub width_m: f32,
    pub yaw_rad: f32,
    pub rnd: f32,
    /// 0 = MeadowGrass, 1 = ShadeFern, 2 = StandingWheat, 3 = ShorelineReed,
    /// 4 = UnderstoryShrub, 5 = AlpineBoulder.
    pub kind: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GroundCoverInstanceGpu {
    pub origin_height: [f32; 4],
    pub up_width: [f32; 4],
    pub color_yaw: [f32; 4],
    pub params: [f32; 4],
}

/// Cell-relative persistent GPU arena record for one ground-cover tuft (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct CompactGroundCoverGpu {
    /// xyz: tuft.origin_ecef - cell_center_ecef as f32, w: height_m
    pub local_pos_height: [f32; 4],
    /// xyz: globe up unit vector, w: width_m
    pub up_width: [f32; 4],
    /// rgb: linear terrain-anchored base tint, w: yaw_rad
    pub color_yaw: [f32; 4],
    /// x: rnd [0..1], y: kind as f32 (0..5), z: unused, w: unused
    pub rnd_kind_pad: [f32; 4],
}

impl CompactGroundCoverGpu {
    #[inline]
    pub fn from_tuft(tuft: &GroundCoverTuft, cell_center_ecef: DVec3) -> Self {
        let local = tuft.origin_ecef - cell_center_ecef;
        Self {
            local_pos_height: [
                local.x as f32,
                local.y as f32,
                local.z as f32,
                tuft.height_m,
            ],
            up_width: [
                tuft.up_ecef[0],
                tuft.up_ecef[1],
                tuft.up_ecef[2],
                tuft.width_m,
            ],
            color_yaw: [
                tuft.color_linear[0],
                tuft.color_linear[1],
                tuft.color_linear[2],
                tuft.yaw_rad,
            ],
            rnd_kind_pad: [tuft.rnd, f32::from(tuft.kind), 0.0, 0.0],
        }
    }
}

/// Per-frame active cell descriptor uploaded to GPU compute culling (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct ActiveGroundCoverCellGpu {
    /// xyz: (cell_center_ecef - cam_pos) as `vec3<f32>`, w: cell LOD fade
    pub cell_center_rel_fade: [f32; 4],
    /// x: f32::from_bits(arena_offset), y: f32::from_bits(record_count),
    /// z: fully_inside (1.0 skips per-tuft frustum test), w: unused
    pub range_and_flags: [f32; 4],
    /// x: prefix_sum_start, y: total_candidate_count, z: 0, w: 0
    pub prefix_pad: [u32; 4],
}

/// Allocation handle inside [`GroundCoverSystem`]'s persistent GPU arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroundCoverArenaHandle {
    pub offset: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct VisibleCoverRefGpu {
    record_idx: u32,
    cell_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct CoverCullParamsGpu {
    cell_count: u32,
    total_candidates: u32,
    max_visible: u32,
    _pad0: u32,
    inner_m: f32,
    outer_m: f32,
    _pad1: f32,
    _pad2: f32,
    frustum_planes: [[f32; 4]; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct DrawIndirectArgsGpu {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

/// Packs a cell's ground cover tufts relative to `cell_center_ecef` for permanent GPU upload.
pub fn pack_compact_ground_cover(
    tufts: &[GroundCoverTuft],
    cell_center_ecef: DVec3,
) -> Vec<CompactGroundCoverGpu> {
    tufts
        .iter()
        .map(|t| CompactGroundCoverGpu::from_tuft(t, cell_center_ecef))
        .collect()
}

/// Computes the tight bounding sphere `(center_ecef, radius_m)` enclosing all tufts and their heights.
pub fn compute_ground_cover_bound(tufts: &[GroundCoverTuft]) -> Option<(DVec3, f32)> {
    if tufts.is_empty() {
        return None;
    }
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    let mut max_h = 1.0_f64;
    for tuft in tufts {
        lo = lo.min(tuft.origin_ecef);
        hi = hi.max(tuft.origin_ecef);
        max_h = max_h.max(f64::from(tuft.height_m));
    }
    let center = (lo + hi) * 0.5;
    let mut radius_sq = 0.0_f64;
    for tuft in tufts {
        radius_sq = radius_sq.max(tuft.origin_ecef.distance_squared(center));
    }
    Some((center, (radius_sq.sqrt() + max_h) as f32))
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash01(seed: u64) -> f32 {
    ((hash_u64(seed) >> 40) as f32) / 16_777_216.0
}

#[inline]
fn vertex_up_dot(v: SurfaceVertex) -> f32 {
    let face = v.face_ao & 7;
    if let Some(n) = decode_surface_normal(v.face_ao) {
        n[1]
    } else if face == 2 || face == 6 {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn organic_patch_density(ecef: DVec3) -> f32 {
    // Smooth low-frequency ECEF organic clumping (20-60 m patches) breaks uniform carpets.
    let a =
        ((ecef.x * 0.043 + ecef.z * 0.037).sin() * (ecef.y * 0.041 - ecef.x * 0.029).cos()) as f32;
    let b =
        ((ecef.z * 0.097 - ecef.y * 0.083).sin() * (ecef.x * 0.071 + ecef.z * 0.061).cos()) as f32;
    (0.5 + 0.34 * a + 0.22 * b).clamp(0.0, 1.0)
}

#[inline]
fn boulder_cluster_density(ecef: DVec3) -> f32 {
    // Organic 14-35 m geological talus/outcrop clumping so boulders form natural clusters.
    let a = ((ecef.x * 0.13 + ecef.z * 0.11).sin() * (ecef.y * 0.12 - ecef.x * 0.09).cos()) as f32;
    let b = ((ecef.z * 0.27 - ecef.y * 0.23).sin() * (ecef.x * 0.21 + ecef.z * 0.19).cos()) as f32;
    (0.5 + 0.36 * a + 0.24 * b).clamp(0.0, 1.0)
}

#[derive(Clone, Copy)]
struct EligibleTri {
    chunk_idx: usize,
    ti: usize,
    i0: usize,
    i1: usize,
    i2: usize,
    area_local: f32,
    up_dot: f32,
    is_wetland: bool,
    is_crop: bool,
    is_wheat: bool,
    is_dark_forest: bool,
    is_forest_edge: bool,
    is_dune_sand: bool,
    is_coastal_heath_sand: bool,
}

#[derive(Clone, Copy)]
struct EligibleBoulderTri {
    chunk_idx: usize,
    ti: usize,
    i0: usize,
    i1: usize,
    i2: usize,
    area_local: f32,
    is_rock: bool,
    is_talus_slope: bool,
    is_talus_apron: bool,
}

/// Extracts deterministic, grid-free natural ground-cover tufts directly from a
/// cell's uploaded terrain triangles using two-pass uniform area-weighted
/// barycentric scattering (zero mid-cell truncation seams).
pub fn extract_cell_ground_cover(packed: &PackedRenderCell) -> Vec<GroundCoverTuft> {
    let cell = packed.cell();
    // Support L15+ so low-altitude rural foreground cells never leave square holes.
    if cell.level < 15 || packed.chunks.is_empty() {
        return Vec::new();
    }
    let mut water_mask = [[false; MASK_GRID_N]; MASK_GRID_N];
    let mut blocked_mask = [[false; MASK_GRID_N]; MASK_GRID_N];
    let mut base_frame: Option<ChunkFrame> = None;

    let mark_vertex =
        |v: SurfaceVertex,
         water_mask: &mut [[bool; MASK_GRID_N]; MASK_GRID_N],
         blocked_mask: &mut [[bool; MASK_GRID_N]; MASK_GRID_N]| {
            if v.pos[0] < 0.0 || v.pos[0] >= 32.0 || v.pos[2] < 0.0 || v.pos[2] >= 32.0 {
                return;
            }
            let gx =
                ((v.pos[0] * (MASK_GRID_N as f32 / 32.0)).floor() as usize).min(MASK_GRID_N - 1);
            let gz =
                ((v.pos[2] * (MASK_GRID_N as f32 / 32.0)).floor() as usize).min(MASK_GRID_N - 1);
            let mat_id = ((v.face_ao >> 5) & 255) as u8;
            if mat_id == 1 {
                water_mask[gz][gx] = true;
            } else if (6..=12).contains(&mat_id) || mat_id >= 79 {
                blocked_mask[gz][gx] = true;
            }
        };

    for chunk in &packed.chunks {
        if chunk.detail.is_some() || chunk.has_calibration_landmark {
            continue;
        }
        if base_frame.is_none() && chunk.addr.k == 0 {
            base_frame = Some(ChunkFrame::of(chunk.addr));
        }
        match &chunk.vertices {
            TerrainVertices::Packed(verts) => {
                for &pv in verts {
                    mark_vertex(pv.to_full(), &mut water_mask, &mut blocked_mask);
                }
            }
            TerrainVertices::Full(verts) => {
                for &v in verts {
                    mark_vertex(v, &mut water_mask, &mut blocked_mask);
                }
            }
        }
    }

    let Some(frame) = base_frame else {
        return Vec::new();
    };
    let (cell_lat_rad, cell_lon_rad) = frame.column_latlon(0.5, 0.5);
    // Gate golden StandingWheat stalks to temperate/subtropical latitudes so
    // equatorial/tropical paddy and tea hills never sprout European wheat.
    let allow_standing_wheat = cell_lat_rad.to_degrees().abs() > 18.0;
    // Coastal dune grass only appears in non-arid maritime/humid climates,
    // ensuring hyper-arid desert dunes (Sahara/Namib/Atacama) remain 0 tufts.
    let surface_climate =
        vearth_data::climate::ClimateAtlas::bundled().annual_surface(cell_lat_rad, cell_lon_rad);
    let allow_coastal_dune_grass =
        surface_climate.precipitation_mm_day >= 0.7 || surface_climate.relative_humidity >= 0.50;
    let cell_seed = ((cell.face.0 as u64) << 56)
        ^ ((cell.level as u64) << 48)
        ^ ((cell.i as u64) << 24)
        ^ (cell.j as u64);

    // Pass 1: collect eligible vegetation triangles and rocky/talus/shoreline boulder
    // triangles with their total local areas so density scales uniformly across the
    // entire cell without any mid-cell cutoff line.
    let mut eligible = Vec::with_capacity(512);
    let mut total_eligible_area = 0.0_f32;
    let mut eligible_boulders = Vec::with_capacity(256);
    let mut total_boulder_area = 0.0_f32;

    for (chunk_idx, chunk) in packed.chunks.iter().enumerate() {
        if chunk.detail.is_some() || chunk.has_calibration_landmark || chunk.addr.k != 0 {
            continue;
        }
        let vlen = chunk.vertices.len();
        if vlen < 3 {
            continue;
        }
        let get_vert = |idx: usize| -> SurfaceVertex {
            match &chunk.vertices {
                TerrainVertices::Packed(verts) => verts[idx].to_full(),
                TerrainVertices::Full(verts) => verts[idx],
            }
        };
        let tri_count = chunk.indices.len() / 3;
        for ti in 0..tri_count {
            let (i0, i1, i2) = match &chunk.indices {
                TerrainIndices::U16(idx) => (
                    usize::from(idx[ti * 3]),
                    usize::from(idx[ti * 3 + 1]),
                    usize::from(idx[ti * 3 + 2]),
                ),
                TerrainIndices::U32(idx) => (
                    idx[ti * 3] as usize,
                    idx[ti * 3 + 1] as usize,
                    idx[ti * 3 + 2] as usize,
                ),
            };
            if i0 >= vlen || i1 >= vlen || i2 >= vlen {
                continue;
            }
            let v0 = get_vert(i0);
            let v1 = get_vert(i1);
            let v2 = get_vert(i2);

            let m0 = ((v0.face_ao >> 5) & 255) as u8;
            let m1 = ((v1.face_ao >> 5) & 255) as u8;
            let m2 = ((v2.face_ao >> 5) & 255) as u8;

            let area_local = 0.5
                * ((v1.pos[0] - v0.pos[0]) * (v2.pos[2] - v0.pos[2])
                    - (v2.pos[0] - v0.pos[0]) * (v1.pos[2] - v0.pos[2]))
                    .abs();
            if area_local < 1e-4 {
                continue;
            }

            let up_dot = (vertex_up_dot(v0) + vertex_up_dot(v1) + vertex_up_dot(v2)) / 3.0;

            let avg_r = (u16::from(v0.rgba[0]) + u16::from(v1.rgba[0]) + u16::from(v2.rgba[0])) / 3;
            let avg_g = (u16::from(v0.rgba[1]) + u16::from(v1.rgba[1]) + u16::from(v2.rgba[1])) / 3;
            let avg_b = (u16::from(v0.rgba[2]) + u16::from(v1.rgba[2]) + u16::from(v2.rgba[2])) / 3;

            // Boulder eligibility: rocky outcrops (`mat_id == 4`), steep talus margins
            // (`up_dot 0.58..0.86`), and shoreline margins (`near_water` checked in Pass 2).
            // Never on Sand (2), Wetland (70), cultivated crops (72), water, or built surfaces.
            let all_boulder_mats =
                matches!(m0, 3 | 4 | 76) && matches!(m1, 3 | 4 | 76) && matches!(m2, 3 | 4 | 76);
            if all_boulder_mats && up_dot >= 0.56 {
                let is_rock = m0 == 4 || m1 == 4 || m2 == 4;
                let is_talus_slope = (0.58..=0.86).contains(&up_dot);
                let is_scree_tint = avg_r.abs_diff(avg_g) <= 14 && (76..=160).contains(&avg_r);
                let is_talus_apron = is_talus_slope && (is_rock || is_scree_tint);
                total_boulder_area += area_local;
                eligible_boulders.push(EligibleBoulderTri {
                    chunk_idx,
                    ti,
                    i0,
                    i1,
                    i2,
                    area_local,
                    is_rock,
                    is_talus_slope,
                    is_talus_apron,
                });
            }

            // Elevated coastal barrier dunes (`mat_id == 2`, sub-biome 1, `elev >= 9.0 m`)
            // admit sparse olive coastal heath scrub (`kind = 4`), while marram-tinted
            // landward back-beach dunes (`elev >= 4.5 m`) admit wind-swept marram grass
            // (`kind = 0`, never freshwater cattails), and active beaches / arid desert
            // dunes stay strictly 0 tufts.
            let is_pure_sand = m0 == 2 && m1 == 2 && m2 == 2;
            if is_pure_sand {
                let is_calcareous_dune = ((v0.face_ao >> 13) & 3) == 1
                    || ((v1.face_ao >> 13) & 3) == 1
                    || ((v2.face_ao >> 13) & 3) == 1;
                let cx = f64::from(v0.pos[0] + v1.pos[0] + v2.pos[0]) / 3.0;
                let cy = f64::from(v0.pos[1] + v1.pos[1] + v2.pos[1]) / 3.0;
                let cz = f64::from(v0.pos[2] + v1.pos[2] + v2.pos[2]) / 3.0;
                let (_, _, elev_m) = vearth_core::ellipsoid::ecef_to_geodetic(
                    frame.local_to_ecef(DVec3::new(cx, cy, cz)),
                );
                if is_calcareous_dune && up_dot >= 0.72 && (9.0..65.0).contains(&elev_m) {
                    total_eligible_area += area_local;
                    eligible.push(EligibleTri {
                        chunk_idx,
                        ti,
                        i0,
                        i1,
                        i2,
                        area_local,
                        up_dot,
                        is_wetland: false,
                        is_crop: false,
                        is_wheat: false,
                        is_dark_forest: false,
                        is_forest_edge: false,
                        is_dune_sand: false,
                        is_coastal_heath_sand: true,
                    });
                } else if allow_coastal_dune_grass
                    && up_dot >= 0.78
                    && avg_r < 175
                    && (4.5..22.0).contains(&elev_m)
                {
                    let sum_r =
                        f32::from(v0.rgba[0]) + f32::from(v1.rgba[0]) + f32::from(v2.rgba[0]);
                    let sum_g =
                        f32::from(v0.rgba[1]) + f32::from(v1.rgba[1]) + f32::from(v2.rgba[1]);
                    if sum_r > 1.0 && sum_g >= sum_r * 0.88 {
                        total_eligible_area += area_local;
                        eligible.push(EligibleTri {
                            chunk_idx,
                            ti,
                            i0,
                            i1,
                            i2,
                            area_local,
                            up_dot,
                            is_wetland: false,
                            is_crop: false,
                            is_wheat: false,
                            is_dark_forest: false,
                            is_forest_edge: false,
                            is_dune_sand: true,
                            is_coastal_heath_sand: false,
                        });
                    }
                }
                continue;
            }

            // Strictly vegetated/farmland surfaces ONLY: Grass (3), Wetland (70),
            // FIELD_CROP (72), FIELD_MEADOW (76). Never Rock (4).
            if !(matches!(m0, 3 | 70 | 72 | 76)
                && matches!(m1, 3 | 70 | 72 | 76)
                && matches!(m2, 3 | 70 | 72 | 76))
            {
                continue;
            }
            if up_dot < 0.74 {
                continue;
            }

            let is_crop = m0 == 72 || m1 == 72 || m2 == 72;
            let mut is_wheat = false;
            if is_crop {
                // Skip dark brown ploughed loam (`srgb_r < 120 && srgb_g < 105`, or warm
                // terracotta plough soil) so tilled fields remain bare furrowed earth.
                let is_plough_loam =
                    (avg_r < 120 && avg_g < 105) || (avg_r > avg_g + 14 && avg_g < 112);
                if is_plough_loam {
                    continue;
                }
                // Never emit golden StandingWheat on lush green hillside tea fields
                // (`v.rgba[1] > v.rgba[0] + 6`), keeping terraced tea slopes emerald green.
                let is_lush_green = [v0, v1, v2]
                    .iter()
                    .any(|v| u16::from(v.rgba[1]) > u16::from(v.rgba[0]) + 6);
                // Warm golden/honey-gold standing cereal -> 3D StandingWheat (`kind = 2`).
                is_wheat =
                    allow_standing_wheat && !is_lush_green && avg_r >= avg_g + 4 && avg_r >= 122;
            }

            let is_wetland = m0 == 70 || m1 == 70 || m2 == 70;
            let is_dark_forest = !is_crop && avg_r < 85 && avg_g < 102 && avg_b < 68;
            // Forest-edge ecotone transition triangles span dark canopy and
            // brighter meadow/scrub vertices, boosting shrubs (2.4x) & ferns (1.6x).
            let v_dark = |v: SurfaceVertex| v.rgba[0] < 92 && v.rgba[1] < 108 && v.rgba[2] < 72;
            let dark_verts = [v0, v1, v2].into_iter().filter(|&v| v_dark(v)).count();
            let min_g = v0.rgba[1].min(v1.rgba[1]).min(v2.rgba[1]);
            let max_g = v0.rgba[1].max(v1.rgba[1]).max(v2.rgba[1]);
            let is_forest_edge = !is_crop
                && !is_wetland
                && (dark_verts == 1
                    || dark_verts == 2
                    || (is_dark_forest && max_g.saturating_sub(min_g) >= 14));

            total_eligible_area += area_local;
            eligible.push(EligibleTri {
                chunk_idx,
                ti,
                i0,
                i1,
                i2,
                area_local,
                up_dot,
                is_wetland,
                is_crop,
                is_wheat,
                is_dark_forest,
                is_forest_edge,
                is_dune_sand: false,
                is_coastal_heath_sand: false,
            });
        }
    }

    if (eligible.is_empty() || total_eligible_area < 1e-4)
        && (eligible_boulders.is_empty() || total_boulder_area < 1e-4)
    {
        return Vec::new();
    }

    // Physically consistent world-space tuft density across adjacent LOD cell
    // levels (L19/L18/L17/...) so cell boundaries never show density jumps,
    // capped per cell to keep instance budgets bounded on coarser cells.
    let m2_per_local_unit = (frame.grid_scale.x * frame.grid_scale.z) as f32;
    let eligible_area_m2 = total_eligible_area * m2_per_local_unit;
    let max_cell_tufts = match cell.level {
        15 => 700.0_f32,
        16 => 1_100.0_f32,
        _ => 1_500.0_f32,
    };
    let target_count = (eligible_area_m2 * 1.85_f32).min(max_cell_tufts);
    let max_density = 2.40_f32;
    let base_density = if total_eligible_area > 1e-4 {
        (target_count / total_eligible_area).min(max_density)
    } else {
        0.0
    };

    // Pass 2: scatter tufts (grass/fern/wheat/reed/understory shrub) uniformly.
    let mut tufts = Vec::with_capacity(target_count as usize + 128);

    for tri in eligible {
        let chunk = &packed.chunks[tri.chunk_idx];
        let get_vert = |idx: usize| -> SurfaceVertex {
            match &chunk.vertices {
                TerrainVertices::Packed(verts) => verts[idx].to_full(),
                TerrainVertices::Full(verts) => verts[idx],
            }
        };
        let v0 = get_vert(tri.i0);
        let v1 = get_vert(tri.i1);
        let v2 = get_vert(tri.i2);

        let tri_seed = hash_u64(
            cell_seed
                ^ ((tri.chunk_idx as u64) << 20)
                ^ ((tri.ti as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        );
        let density_scale = if tri.is_coastal_heath_sand {
            0.24
        } else if tri.is_dune_sand {
            0.30
        } else if tri.is_wetland {
            1.80
        } else if tri.is_forest_edge {
            1.45
        } else {
            1.0
        };
        let expected = tri.area_local * base_density * density_scale;
        let count = expected.floor() as usize + usize::from(hash01(tri_seed) < expected.fract());
        if count == 0 {
            continue;
        }

        let c0 = [
            srgb_u8_to_linear(v0.rgba[0]),
            srgb_u8_to_linear(v0.rgba[1]),
            srgb_u8_to_linear(v0.rgba[2]),
        ];
        let c1 = [
            srgb_u8_to_linear(v1.rgba[0]),
            srgb_u8_to_linear(v1.rgba[1]),
            srgb_u8_to_linear(v1.rgba[2]),
        ];
        let c2 = [
            srgb_u8_to_linear(v2.rgba[0]),
            srgb_u8_to_linear(v2.rgba[1]),
            srgb_u8_to_linear(v2.rgba[2]),
        ];

        for k in 0..count {
            let s = hash_u64(tri_seed ^ (k as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95));
            let mut u = hash01(s ^ 1);
            let mut v = hash01(s ^ 2);
            if u + v > 1.0 {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            let w = 1.0 - u - v;
            let lx = v0.pos[0] * w + v1.pos[0] * u + v2.pos[0] * v;
            let ly = v0.pos[1] * w + v1.pos[1] * u + v2.pos[1] * v;
            let lz = v0.pos[2] * w + v1.pos[2] * u + v2.pos[2] * v;
            if !(0.05..=31.95).contains(&lx) || !(0.05..=31.95).contains(&lz) {
                continue;
            }
            let gx = ((lx * (MASK_GRID_N as f32 / 32.0)).floor() as usize).min(MASK_GRID_N - 1);
            let gz = ((lz * (MASK_GRID_N as f32 / 32.0)).floor() as usize).min(MASK_GRID_N - 1);
            if water_mask[gz][gx] || blocked_mask[gz][gx] {
                continue;
            }
            let mut near_water = false;
            for dz in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = gx as i32 + dx;
                    let nz = gz as i32 + dz;
                    if nx >= 0
                        && nz >= 0
                        && (nx as usize) < MASK_GRID_N
                        && (nz as usize) < MASK_GRID_N
                        && water_mask[nz as usize][nx as usize]
                    {
                        near_water = true;
                    }
                }
            }

            if (tri.is_dune_sand || tri.is_coastal_heath_sand) && near_water {
                continue;
            }

            let origin_ecef =
                frame.local_to_ecef(DVec3::new(f64::from(lx), f64::from(ly), f64::from(lz)));
            let patch = organic_patch_density(origin_ecef);

            let shrub_site = !tri.is_crop
                && !tri.is_wheat
                && !tri.is_dune_sand
                && !tri.is_coastal_heath_sand
                && !tri.is_wetland
                && !near_water
                && (tri.is_dark_forest || tri.is_forest_edge || tri.up_dot < 0.90);
            let shrub_chance = if tri.is_forest_edge {
                (0.20 * 2.4_f32).min(0.60)
            } else if tri.is_dark_forest {
                0.20
            } else {
                0.11
            };
            let shrub_patch_gate = if tri.is_forest_edge { 0.30 } else { 0.42 };
            let kind: u8 = if tri.is_coastal_heath_sand {
                4 // Olive coastal heath scrub tuft (compact shrub on elevated barrier dunes >= 9 m)
            } else if tri.is_dune_sand {
                0 // Coastal marram dune grass (graceful slender blades, never freshwater cattails)
            } else if tri.is_wetland {
                // Lush sawgrass & reed prairies: 65% tall swaying golden-olive sawgrass/reeds
                // (`kind = 3`, with ~15% cattails in shader) + 35% dense emerald-olive marsh sedge (`kind = 0`).
                if hash01(s ^ 11) < 0.65 {
                    3 // Tall swaying sawgrass / reed
                } else {
                    0 // Dense emerald-olive marsh sedge
                }
            } else if near_water && !tri.is_wheat {
                // Freshwater lakes & rivers (>= 2.5 m) grow shoreline reeds (`kind = 3`);
                // ocean beach margins (< 2.5 m) stay clean coastal grass (`kind = 0`, zero cattails).
                let (_, _, origin_elev_m) = vearth_core::ellipsoid::ecef_to_geodetic(origin_ecef);
                if origin_elev_m >= 2.5 {
                    3 // ShorelineReed (freshwater bank)
                } else {
                    0 // Coastal grass (zero ocean-beach cattails)
                }
            } else if tri.is_wheat {
                2 // StandingWheat
            } else if shrub_site && patch > shrub_patch_gate && hash01(s ^ 9) < shrub_chance {
                4 // UnderstoryShrub (woody forest understory / low bracken bush)
            } else if tri.is_forest_edge || tri.up_dot < 0.90 || tri.is_dark_forest {
                1 // ShadeFern
            } else {
                0 // MeadowGrass
            };

            let keep_prob = if tri.is_coastal_heath_sand {
                if patch < 0.46 {
                    0.0
                } else {
                    0.28 + 0.44 * patch
                }
            } else if tri.is_dune_sand {
                if patch < 0.42 {
                    0.0
                } else {
                    0.34 + 0.36 * patch
                }
            } else if tri.is_wetland {
                // Lush continuous sawgrass & sedge across grassy hummocks (`patch > 0.24`),
                // leaving narrow open slough channels at `patch <= 0.24`.
                if patch <= 0.24 {
                    0.0
                } else {
                    let prairie = ((patch - 0.24) / 0.76).clamp(0.0, 1.0);
                    0.78 + 0.21 * prairie
                }
            } else {
                match kind {
                    4 => (0.78 + 0.22 * patch).min(1.0),
                    2 => 0.86 + 0.14 * patch, // lush uniform standing wheat crop
                    1 => {
                        let base = 0.62 + 0.36 * patch;
                        if tri.is_forest_edge {
                            (base * 1.6).min(0.98)
                        } else {
                            base
                        }
                    }
                    3 => 0.88,
                    _ => 0.72 + 0.26 * patch,
                }
            };
            if hash01(s ^ 7) > keep_prob {
                continue;
            }
            let up_ecef = origin_ecef.normalize();
            let raw_color = [
                c0[0] * w + c1[0] * u + c2[0] * v,
                c0[1] * w + c1[1] * u + c2[1] * v,
                c0[2] * w + c1[2] * u + c2[2] * v,
            ];
            // Soft natural olive-emerald leaf anchoring for woody understory shrubs;
            // sun-baked olive coastal heath scrub on calcareous dunes;
            // wind-swept olive-straw marram grass on coastal dune sand.
            let color_linear = if tri.is_coastal_heath_sand {
                [
                    raw_color[0] * 0.20 + 0.056 * 0.80,
                    raw_color[1] * 0.20 + 0.076 * 0.80,
                    raw_color[2] * 0.20 + 0.032 * 0.80,
                ]
            } else if tri.is_dune_sand {
                [
                    raw_color[0] * 0.45 + 0.115 * 0.55,
                    raw_color[1] * 0.45 + 0.145 * 0.55,
                    raw_color[2] * 0.45 + 0.055 * 0.55,
                ]
            } else if tri.is_wetland {
                let target = if kind == 3 {
                    [0.072_f32, 0.104, 0.030] // Golden-olive sawgrass base
                } else {
                    [0.044_f32, 0.082, 0.024] // Deep emerald-olive marsh sedge base
                };
                [
                    raw_color[0] * 0.45 + target[0] * 0.55,
                    raw_color[1] * 0.45 + target[1] * 0.55,
                    raw_color[2] * 0.45 + target[2] * 0.55,
                ]
            } else if kind == 4 {
                [
                    raw_color[0] * 0.56 + 0.044 * 0.44,
                    raw_color[1] * 0.56 + 0.078 * 0.44,
                    raw_color[2] * 0.56 + 0.026 * 0.44,
                ]
            } else {
                raw_color
            };
            let r1 = hash01(s ^ 3);
            let r2 = hash01(s ^ 4);
            let (height_m, width_m) = if tri.is_coastal_heath_sand {
                (0.36 + r1 * 0.36, 0.52 + r2 * 0.46) // compact olive coastal heath scrub
            } else if tri.is_dune_sand {
                (0.42 + r1 * 0.36, 0.024 + r2 * 0.015)
            } else if tri.is_wetland {
                match kind {
                    3 => (0.85 + r1 * 0.80, 0.030 + r2 * 0.018), // Tall swaying sawgrass / reeds (0.85..1.65 m)
                    _ => (0.45 + r1 * 0.40, 0.028 + r2 * 0.016), // Dense emerald-olive marsh sedge (0.45..0.85 m)
                }
            } else {
                match kind {
                    4 => (0.48 + r1 * 0.50, 0.58 + r2 * 0.50), // UnderstoryShrub (compact natural bush)
                    3 => (0.95 + r1 * 0.70, 0.030 + r2 * 0.016), // ShorelineReed
                    2 => (0.65 + r1 * 0.30, 0.026 + r2 * 0.014), // StandingWheat (0.65..0.95 m)
                    1 => (0.36 + r1 * 0.36, 0.030 + r2 * 0.016), // ShadeFern
                    _ => (0.30 + r1 * 0.32, 0.022 + r2 * 0.016), // MeadowGrass (slender tapered blades)
                }
            };
            tufts.push(GroundCoverTuft {
                origin_ecef,
                up_ecef: [up_ecef.x as f32, up_ecef.y as f32, up_ecef.z as f32],
                color_linear,
                height_m,
                width_m,
                yaw_rad: hash01(s ^ 5) * std::f32::consts::TAU,
                rnd: hash01(s ^ 6),
                kind,
            });
        }
    }

    // Pass 2B: sparsely scatter half-buried weathered alpine/shoreline boulders (`kind = 5`)
    // in organic clusters on rocky outcrops, steep talus margins, and shorelines.
    if !eligible_boulders.is_empty() && total_boulder_area > 1e-4 {
        let boulder_area_m2 = total_boulder_area * m2_per_local_unit;
        let max_cell_boulders = if cell.level == 15 { 40.0_f32 } else { 54.0_f32 };
        let target_boulders = (boulder_area_m2 * 0.022_f32).min(max_cell_boulders);
        let boulder_density = (target_boulders / total_boulder_area).min(0.065);
        for tri in eligible_boulders {
            let chunk = &packed.chunks[tri.chunk_idx];
            let get_vert = |idx: usize| -> SurfaceVertex {
                match &chunk.vertices {
                    TerrainVertices::Packed(verts) => verts[idx].to_full(),
                    TerrainVertices::Full(verts) => verts[idx],
                }
            };
            let v0 = get_vert(tri.i0);
            let v1 = get_vert(tri.i1);
            let v2 = get_vert(tri.i2);

            let tri_seed = hash_u64(
                cell_seed
                    ^ 0x424f_554c_4445_5253
                    ^ ((tri.chunk_idx as u64) << 20)
                    ^ ((tri.ti as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            );
            let talus_boost = if tri.is_talus_apron { 2.2_f32 } else { 1.0_f32 };
            let expected = tri.area_local * boulder_density * talus_boost;
            let count =
                expected.floor() as usize + usize::from(hash01(tri_seed) < expected.fract());
            if count == 0 {
                continue;
            }

            let c0 = [
                srgb_u8_to_linear(v0.rgba[0]),
                srgb_u8_to_linear(v0.rgba[1]),
                srgb_u8_to_linear(v0.rgba[2]),
            ];
            let c1 = [
                srgb_u8_to_linear(v1.rgba[0]),
                srgb_u8_to_linear(v1.rgba[1]),
                srgb_u8_to_linear(v1.rgba[2]),
            ];
            let c2 = [
                srgb_u8_to_linear(v2.rgba[0]),
                srgb_u8_to_linear(v2.rgba[1]),
                srgb_u8_to_linear(v2.rgba[2]),
            ];

            for k in 0..count {
                let s = hash_u64(tri_seed ^ (k as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb));
                let mut u = hash01(s ^ 1);
                let mut v = hash01(s ^ 2);
                if u + v > 1.0 {
                    u = 1.0 - u;
                    v = 1.0 - v;
                }
                let w = 1.0 - u - v;
                let lx = v0.pos[0] * w + v1.pos[0] * u + v2.pos[0] * v;
                let ly = v0.pos[1] * w + v1.pos[1] * u + v2.pos[1] * v;
                let lz = v0.pos[2] * w + v1.pos[2] * u + v2.pos[2] * v;
                if !(0.10..=31.90).contains(&lx) || !(0.10..=31.90).contains(&lz) {
                    continue;
                }
                let gx = ((lx * (MASK_GRID_N as f32 / 32.0)).floor() as usize).min(MASK_GRID_N - 1);
                let gz = ((lz * (MASK_GRID_N as f32 / 32.0)).floor() as usize).min(MASK_GRID_N - 1);
                if water_mask[gz][gx] || blocked_mask[gz][gx] {
                    continue;
                }
                let mut near_water = false;
                for dz in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = gx as i32 + dx;
                        let nz = gz as i32 + dz;
                        if nx >= 0
                            && nz >= 0
                            && (nx as usize) < MASK_GRID_N
                            && (nz as usize) < MASK_GRID_N
                            && water_mask[nz as usize][nx as usize]
                        {
                            near_water = true;
                        }
                    }
                }
                if !(tri.is_rock || tri.is_talus_slope || near_water) {
                    continue;
                }

                let origin_ecef =
                    frame.local_to_ecef(DVec3::new(f64::from(lx), f64::from(ly), f64::from(lz)));
                let cluster = boulder_cluster_density(origin_ecef);
                let cluster_gate = if tri.is_talus_apron { 0.40 } else { 0.50 };
                // Organic cluster gate keeps boulders in natural geological groupings.
                if cluster < cluster_gate {
                    continue;
                }
                let keep_prob = if tri.is_talus_apron {
                    (0.58 + 0.42 * cluster).min(0.98)
                } else if tri.is_rock {
                    0.46 + 0.48 * cluster
                } else if near_water {
                    0.40 + 0.50 * cluster
                } else {
                    0.30 + 0.45 * cluster
                };
                if hash01(s ^ 7) > keep_prob {
                    continue;
                }

                let up_ecef = origin_ecef.normalize();
                let terrain_lin = [
                    c0[0] * w + c1[0] * u + c2[0] * v,
                    c0[1] * w + c1[1] * u + c2[1] * v,
                    c0[2] * w + c1[2] * u + c2[2] * v,
                ];
                let tone = 0.86 + 0.28 * hash01(s ^ 8);
                // On rock faces match local geology directly; on grassy talus or
                // shorelines blend toward weathered granite/limestone neutral stone.
                let stone_base = if tri.is_rock {
                    terrain_lin
                } else {
                    let neutral_stone = [0.165_f32, 0.160, 0.148];
                    [
                        terrain_lin[0] * 0.28 + neutral_stone[0] * 0.72,
                        terrain_lin[1] * 0.28 + neutral_stone[1] * 0.72,
                        terrain_lin[2] * 0.28 + neutral_stone[2] * 0.72,
                    ]
                };
                let color_linear = [
                    (stone_base[0] * tone).clamp(0.02, 0.75),
                    (stone_base[1] * tone).clamp(0.02, 0.75),
                    (stone_base[2] * tone).clamp(0.02, 0.75),
                ];

                let r1 = hash01(s ^ 3);
                let r2 = hash01(s ^ 4);
                // Broader, lower-profile grounded boulder proportions so stones sit
                // naturally embedded into meadow and talus slopes.
                let height_m = 0.28 + r1.powf(1.60) * 0.82;
                let width_m = height_m * (1.65 + 0.85 * r2);

                tufts.push(GroundCoverTuft {
                    origin_ecef,
                    up_ecef: [up_ecef.x as f32, up_ecef.y as f32, up_ecef.z as f32],
                    color_linear,
                    height_m,
                    width_m,
                    yaw_rad: hash01(s ^ 5) * std::f32::consts::TAU,
                    rnd: hash01(s ^ 6),
                    kind: 5,
                });
            }
        }
    }
    tufts
}

pub fn ground_cover_distance_fade(distance_m: f64) -> f32 {
    let t = ((GROUND_COVER_OUTER_M - distance_m) / (GROUND_COVER_OUTER_M - GROUND_COVER_INNER_M))
        .clamp(0.0, 1.0) as f32;
    t * t * (3.0 - 2.0 * t)
}

const GROUND_COVER_CULL_WGSL: &str = r#"
struct CoverCullParams {
    cell_count: u32,
    total_candidates: u32,
    max_visible: u32,
    _pad0: u32,
    inner_m: f32,
    outer_m: f32,
    _pad1: f32,
    _pad2: f32,
    frustum_planes: array<vec4<f32>, 6>,
};

struct CompactGroundCover {
    local_pos_height: vec4<f32>,
    up_width: vec4<f32>,
    color_yaw: vec4<f32>,
    rnd_kind_pad: vec4<f32>,
};

struct ActiveGroundCoverCell {
    cell_center_rel_fade: vec4<f32>,
    range_and_flags: vec4<f32>,
    prefix_pad: vec4<u32>,
};

struct VisibleCoverRef {
    record_idx: u32,
    cell_idx: u32,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> params: CoverCullParams;
@group(0) @binding(1) var<storage, read> arena: array<CompactGroundCover>;
@group(0) @binding(2) var<storage, read> active_cells: array<ActiveGroundCoverCell>;
@group(0) @binding(3) var<storage, read_write> visible_refs: array<VisibleCoverRef>;
@group(0) @binding(4) var<storage, read_write> indirect: DrawIndirectArgs;

@compute @workgroup_size(64)
fn cs_cull_ground_cover(@builtin(global_invocation_id) gid_vec: vec3<u32>) {
    let gid = gid_vec.x;
    if (gid >= params.total_candidates || params.cell_count == 0u) {
        return;
    }

    var lo = 0u;
    var hi = params.cell_count;
    loop {
        if (lo + 1u >= hi) {
            break;
        }
        let mid = lo + ((hi - lo) >> 1u);
        if (active_cells[mid].prefix_pad.x <= gid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let cell_idx = lo;
    let cell = active_cells[cell_idx];
    let local_idx = gid - cell.prefix_pad.x;
    let record_count = bitcast<u32>(cell.range_and_flags.y);
    if (local_idx >= record_count) {
        return;
    }
    let cell_scale = clamp(abs(cell.cell_center_rel_fade.w), 0.0, 1.0);
    if (cell_scale <= 0.005) {
        return;
    }

    let arena_offset = bitcast<u32>(cell.range_and_flags.x);
    let record_idx = arena_offset + local_idx;
    let rec = arena[record_idx];

    let root_rel = cell.cell_center_rel_fade.xyz + rec.local_pos_height.xyz;
    let dist_sq = dot(root_rel, root_rel);
    if (dist_sq >= params.outer_m * params.outer_m) {
        return;
    }
    let dist = sqrt(dist_sq);
    let t = clamp((params.outer_m - dist) / max(params.outer_m - params.inner_m, 1e-3), 0.0, 1.0);
    let scale_fade = t * t * (3.0 - 2.0 * t);
    if (scale_fade <= 0.01 || scale_fade * cell_scale <= 0.005) {
        return;
    }

    if (cell.range_and_flags.z < 0.5) {
        let radius = max(rec.local_pos_height.w, 1.0);
        for (var p = 0u; p < 6u; p = p + 1u) {
            let plane = params.frustum_planes[p];
            if (dot(plane.xyz, root_rel) + plane.w + radius < 0.0) {
                return;
            }
        }
    }

    if (atomicLoad(&indirect.instance_count) >= params.max_visible) {
        return;
    }
    let out_idx = atomicAdd(&indirect.instance_count, 1u);
    if (out_idx < params.max_visible) {
        visible_refs[out_idx] = VisibleCoverRef(record_idx, cell_idx);
    }
}

@compute @workgroup_size(1)
fn cs_finalize_ground_cover() {
    atomicMin(&indirect.instance_count, params.max_visible);
}
"#;

struct RangeAllocator {
    capacity: u32,
    free_ranges: Vec<(u32, u32)>,
    live_count: u32,
}

impl RangeAllocator {
    fn new(capacity: u32) -> Self {
        let free_ranges = if capacity > 0 {
            vec![(0, capacity)]
        } else {
            Vec::new()
        };
        Self {
            capacity,
            free_ranges,
            live_count: 0,
        }
    }

    fn capacity(&self) -> u32 {
        self.capacity
    }

    fn high_water(&self) -> u32 {
        match self.free_ranges.last() {
            Some(&(off, len)) if off + len == self.capacity => off,
            _ => self.capacity,
        }
    }

    fn allocate(&mut self, count: u32) -> Option<u32> {
        if count == 0 {
            return None;
        }
        for idx in 0..self.free_ranges.len() {
            let (off, len) = self.free_ranges[idx];
            if len >= count {
                if len == count {
                    self.free_ranges.remove(idx);
                } else {
                    self.free_ranges[idx] = (off + count, len - count);
                }
                self.live_count += count;
                return Some(off);
            }
        }
        None
    }

    fn grow_to(&mut self, new_capacity: u32) {
        if new_capacity <= self.capacity {
            return;
        }
        let added = new_capacity - self.capacity;
        let old_cap = self.capacity;
        self.capacity = new_capacity;
        if let Some(last) = self.free_ranges.last_mut() {
            if last.0 + last.1 == old_cap {
                last.1 += added;
                return;
            }
        }
        self.free_ranges.push((old_cap, added));
    }

    fn free(&mut self, offset: u32, count: u32) {
        if count == 0 {
            return;
        }
        debug_assert!(offset + count <= self.capacity);
        self.live_count = self.live_count.saturating_sub(count);
        let pos = self.free_ranges.partition_point(|&(off, _)| off < offset);
        let merge_prev = pos > 0 && {
            let (prev_off, prev_len) = self.free_ranges[pos - 1];
            prev_off + prev_len == offset
        };
        let merge_next = pos < self.free_ranges.len() && {
            let (next_off, _) = self.free_ranges[pos];
            offset + count == next_off
        };
        match (merge_prev, merge_next) {
            (true, true) => {
                let (_, next_len) = self.free_ranges.remove(pos);
                self.free_ranges[pos - 1].1 += count + next_len;
            }
            (true, false) => {
                self.free_ranges[pos - 1].1 += count;
            }
            (false, true) => {
                self.free_ranges[pos].0 = offset;
                self.free_ranges[pos].1 += count;
            }
            (false, false) => {
                self.free_ranges.insert(pos, (offset, count));
            }
        }
    }
}

pub struct GroundCoverSystem {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    instance_buf: wgpu::Buffer,
    instance_capacity: usize,
    bg: wgpu::BindGroup,

    // Persistent GPU arena + compute culling + indirect draw path.
    hdr_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    indirect_bgl: wgpu::BindGroupLayout,
    indirect_pipeline: wgpu::RenderPipeline,
    indirect_bg: wgpu::BindGroup,
    cull_bgl: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    cull_bg: wgpu::BindGroup,
    cull_params_buf: wgpu::Buffer,
    arena_buf: wgpu::Buffer,
    arena_mirror: Vec<CompactGroundCoverGpu>,
    arena_allocator: RangeAllocator,
    active_cells_buf: wgpu::Buffer,
    active_cells_capacity: usize,
    active_cells_scratch: Vec<ActiveGroundCoverCellGpu>,
    visible_refs_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    last_cull_candidates: u32,
}

impl GroundCoverSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        globals_bgl: &wgpu::BindGroupLayout,
        sun_shadow_receiver_bgl: &wgpu::BindGroupLayout,
        hdr_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        multisample: wgpu::MultisampleState,
        shader_source: &str,
    ) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground-cover-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let indirect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground-cover-indirect-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let (pipeline, indirect_pipeline) = Self::create_render_pipelines(
            device,
            globals_bgl,
            &bgl,
            &indirect_bgl,
            sun_shadow_receiver_bgl,
            hdr_format,
            depth_format,
            multisample,
            shader_source,
        );

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground-cover-cull-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            CoverCullParamsGpu,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            DrawIndirectArgsGpu,
                        >() as u64),
                    },
                    count: None,
                },
            ],
        });
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ground-cover-cull"),
            source: wgpu::ShaderSource::Wgsl(GROUND_COVER_CULL_WGSL.into()),
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ground-cover-cull-layout"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ground-cover-cull"),
            layout: Some(&cull_layout),
            module: &cull_shader,
            entry_point: Some("cs_cull_ground_cover"),
            compilation_options: Default::default(),
            cache: None,
        });
        let finalize_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ground-cover-cull-finalize"),
            layout: Some(&cull_layout),
            module: &cull_shader,
            entry_point: Some("cs_finalize_ground_cover"),
            compilation_options: Default::default(),
            cache: None,
        });

        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ground-cover-instances"),
            size: (INITIAL_CAPACITY * std::mem::size_of::<GroundCoverInstanceGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground-cover-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: instance_buf.as_entire_binding(),
            }],
        });

        let cull_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ground-cover-cull-params"),
            contents: bytemuck::bytes_of(&CoverCullParamsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let arena_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ground-cover-arena"),
            size: (INITIAL_ARENA_CAPACITY as usize * std::mem::size_of::<CompactGroundCoverGpu>())
                as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let active_cells_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ground-cover-active-cells"),
            size: (INITIAL_ACTIVE_CELLS_CAPACITY * std::mem::size_of::<ActiveGroundCoverCellGpu>())
                as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_refs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ground-cover-visible-refs"),
            size: (MAX_GROUND_COVER_INSTANCES * std::mem::size_of::<VisibleCoverRefGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let init_args = DrawIndirectArgsGpu {
            vertex_count: VERTS_PER_TUFT,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        let indirect_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ground-cover-indirect-args"),
            contents: bytemuck::bytes_of(&init_args),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_bg = Self::build_indirect_bg(
            device,
            &indirect_bgl,
            &arena_buf,
            &active_cells_buf,
            &visible_refs_buf,
        );
        let cull_bg = Self::build_cull_bg(
            device,
            &cull_bgl,
            &cull_params_buf,
            &arena_buf,
            &active_cells_buf,
            &visible_refs_buf,
            &indirect_args_buf,
        );

        Self {
            bgl,
            pipeline,
            instance_buf,
            instance_capacity: INITIAL_CAPACITY,
            bg,
            hdr_format,
            depth_format,
            indirect_bgl,
            indirect_pipeline,
            indirect_bg,
            cull_bgl,
            cull_pipeline,
            finalize_pipeline,
            cull_bg,
            cull_params_buf,
            arena_buf,
            arena_mirror: vec![CompactGroundCoverGpu::default(); INITIAL_ARENA_CAPACITY as usize],
            arena_allocator: RangeAllocator::new(INITIAL_ARENA_CAPACITY),
            active_cells_buf,
            active_cells_capacity: INITIAL_ACTIVE_CELLS_CAPACITY,
            active_cells_scratch: Vec::with_capacity(INITIAL_ACTIVE_CELLS_CAPACITY),
            visible_refs_buf,
            indirect_args_buf,
            last_cull_candidates: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_render_pipelines(
        device: &wgpu::Device,
        globals_bgl: &wgpu::BindGroupLayout,
        bgl: &wgpu::BindGroupLayout,
        indirect_bgl: &wgpu::BindGroupLayout,
        sun_shadow_receiver_bgl: &wgpu::BindGroupLayout,
        hdr_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        multisample: wgpu::MultisampleState,
        shader_source: &str,
    ) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ground-cover"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });
        let make_pipeline = |label: &str, group1: &wgpu::BindGroupLayout, vs_entry: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[
                    Some(globals_bgl),
                    Some(group1),
                    Some(sun_shadow_receiver_bgl),
                ],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs_entry),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_ground_cover"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample,
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make_pipeline("ground-cover", bgl, "vs_ground_cover");
        let indirect_pipeline = make_pipeline(
            "ground-cover-indirect",
            indirect_bgl,
            "vs_ground_cover_indirect",
        );
        (pipeline, indirect_pipeline)
    }

    pub fn rebuild_pipeline_for_aa(
        &mut self,
        device: &wgpu::Device,
        globals_bgl: &wgpu::BindGroupLayout,
        sun_shadow_receiver_bgl: &wgpu::BindGroupLayout,
        multisample: wgpu::MultisampleState,
        shader_source: &str,
    ) {
        let (pipeline, indirect_pipeline) = Self::create_render_pipelines(
            device,
            globals_bgl,
            &self.bgl,
            &self.indirect_bgl,
            sun_shadow_receiver_bgl,
            self.hdr_format,
            self.depth_format,
            multisample,
            shader_source,
        );
        self.pipeline = pipeline;
        self.indirect_pipeline = indirect_pipeline;
    }

    fn build_indirect_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        arena_buf: &wgpu::Buffer,
        active_cells_buf: &wgpu::Buffer,
        visible_refs_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground-cover-indirect-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: arena_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: active_cells_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: visible_refs_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn build_cull_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        cull_params_buf: &wgpu::Buffer,
        arena_buf: &wgpu::Buffer,
        active_cells_buf: &wgpu::Buffer,
        visible_refs_buf: &wgpu::Buffer,
        indirect_args_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground-cover-cull-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cull_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: arena_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: active_cells_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: visible_refs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indirect_args_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn rebuild_arena_bgs(&mut self, device: &wgpu::Device) {
        self.indirect_bg = Self::build_indirect_bg(
            device,
            &self.indirect_bgl,
            &self.arena_buf,
            &self.active_cells_buf,
            &self.visible_refs_buf,
        );
        self.cull_bg = Self::build_cull_bg(
            device,
            &self.cull_bgl,
            &self.cull_params_buf,
            &self.arena_buf,
            &self.active_cells_buf,
            &self.visible_refs_buf,
            &self.indirect_args_buf,
        );
    }

    /// Uploads a cell's ground-cover tufts once into the persistent GPU arena.
    pub fn allocate_cell(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        records: &[CompactGroundCoverGpu],
    ) -> Option<GroundCoverArenaHandle> {
        let count = u32::try_from(records.len()).ok()?;
        if count == 0 {
            return None;
        }
        let offset = match self.arena_allocator.allocate(count) {
            Some(off) => off,
            None => {
                let min_needed = self.arena_allocator.capacity().saturating_add(count);
                let new_cap = min_needed
                    .checked_next_power_of_two()
                    .unwrap_or(MAX_ARENA_CAPACITY)
                    .max(self.arena_allocator.capacity().saturating_mul(2))
                    .min(MAX_ARENA_CAPACITY);
                if new_cap <= self.arena_allocator.capacity() {
                    return None;
                }
                let prev_high_water = self.arena_allocator.high_water() as usize;
                self.arena_allocator.grow_to(new_cap);
                let off = self.arena_allocator.allocate(count)?;
                self.arena_mirror
                    .resize(new_cap as usize, CompactGroundCoverGpu::default());
                self.arena_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ground-cover-arena"),
                    size: (new_cap as usize * std::mem::size_of::<CompactGroundCoverGpu>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if prev_high_water > 0 {
                    queue.write_buffer(
                        &self.arena_buf,
                        0,
                        bytemuck::cast_slice(&self.arena_mirror[..prev_high_water]),
                    );
                }
                self.rebuild_arena_bgs(device);
                off
            }
        };
        let start = offset as usize;
        let end = start + records.len();
        self.arena_mirror[start..end].copy_from_slice(records);
        queue.write_buffer(
            &self.arena_buf,
            (start * std::mem::size_of::<CompactGroundCoverGpu>()) as u64,
            bytemuck::cast_slice(records),
        );
        Some(GroundCoverArenaHandle { offset, count })
    }

    /// Returns a cell's arena range to the coalescing free list.
    pub fn free_cell(&mut self, handle: GroundCoverArenaHandle) {
        self.arena_allocator.free(handle.offset, handle.count);
    }

    pub fn arena_bytes(&self) -> u64 {
        (self.arena_allocator.capacity() as usize * std::mem::size_of::<CompactGroundCoverGpu>())
            as u64
    }

    /// Uploads only the active cell table and dispatches GPU frustum/distance culling.
    /// Returns `(total_candidates, upload_bytes)`.
    pub fn encode_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        active_cells: &[ActiveGroundCoverCellGpu],
        frustum_planes: [[f32; 4]; 6],
    ) -> (u32, u64) {
        self.active_cells_scratch.clear();
        let mut total_candidates = 0u32;
        for &cell in active_cells {
            let count = cell.range_and_flags[1].to_bits();
            if count == 0 {
                continue;
            }
            let Some(next_total) = total_candidates.checked_add(count) else {
                break;
            };
            let mut packed = cell;
            packed.prefix_pad[0] = total_candidates;
            self.active_cells_scratch.push(packed);
            total_candidates = next_total;
        }
        for cell in &mut self.active_cells_scratch {
            cell.prefix_pad[1] = total_candidates;
        }
        self.last_cull_candidates = total_candidates;

        let reset_args = DrawIndirectArgsGpu {
            vertex_count: VERTS_PER_TUFT,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        queue.write_buffer(&self.indirect_args_buf, 0, bytemuck::bytes_of(&reset_args));
        let mut upload_bytes = std::mem::size_of::<DrawIndirectArgsGpu>() as u64;

        if total_candidates == 0 || self.active_cells_scratch.is_empty() {
            return (0, upload_bytes);
        }

        if self.active_cells_scratch.len() > self.active_cells_capacity {
            let new_cap = self.active_cells_scratch.len().next_power_of_two();
            self.active_cells_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ground-cover-active-cells"),
                size: (new_cap * std::mem::size_of::<ActiveGroundCoverCellGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.active_cells_capacity = new_cap;
            self.rebuild_arena_bgs(device);
        }

        let cell_bytes = bytemuck::cast_slice(&self.active_cells_scratch);
        queue.write_buffer(&self.active_cells_buf, 0, cell_bytes);
        upload_bytes += cell_bytes.len() as u64;

        let cull_params = CoverCullParamsGpu {
            cell_count: self.active_cells_scratch.len() as u32,
            total_candidates,
            max_visible: MAX_GROUND_COVER_INSTANCES as u32,
            _pad0: 0,
            inner_m: GROUND_COVER_INNER_M as f32,
            outer_m: GROUND_COVER_OUTER_M as f32,
            _pad1: 0.0,
            _pad2: 0.0,
            frustum_planes,
        };
        queue.write_buffer(&self.cull_params_buf, 0, bytemuck::bytes_of(&cull_params));
        upload_bytes += std::mem::size_of::<CoverCullParamsGpu>() as u64;

        let workgroups = total_candidates.div_ceil(CULL_WORKGROUP_SIZE).min(65_535);
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ground-cover-cull"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.cull_pipeline);
            cp.set_bind_group(0, &self.cull_bg, &[]);
            cp.dispatch_workgroups(workgroups, 1, 1);
        }
        if total_candidates > MAX_GROUND_COVER_INSTANCES as u32 {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ground-cover-cull-finalize"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.finalize_pipeline);
            cp.set_bind_group(0, &self.cull_bg, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }

        (total_candidates, upload_bytes)
    }

    pub fn draw_indirect<'a>(
        &'a self,
        rp: &mut wgpu::RenderPass<'a>,
        globals_bg: &'a wgpu::BindGroup,
        sun_shadow_receiver_bg: &'a wgpu::BindGroup,
    ) {
        if self.last_cull_candidates == 0 {
            return;
        }
        rp.set_pipeline(&self.indirect_pipeline);
        rp.set_bind_group(0, globals_bg, &[]);
        rp.set_bind_group(1, &self.indirect_bg, &[]);
        rp.set_bind_group(2, sun_shadow_receiver_bg, &[]);
        rp.draw_indirect(&self.indirect_args_buf, 0);
    }

    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[GroundCoverInstanceGpu],
    ) {
        if instances.is_empty() {
            return;
        }
        if instances.len() > self.instance_capacity {
            let new_cap = instances
                .len()
                .next_power_of_two()
                .min(MAX_GROUND_COVER_INSTANCES);
            self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ground-cover-instances"),
                size: (new_cap * std::mem::size_of::<GroundCoverInstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_capacity = new_cap;
            self.bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ground-cover-bg"),
                layout: &self.bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.instance_buf.as_entire_binding(),
                }],
            });
        }
        let count = instances.len().min(self.instance_capacity);
        queue.write_buffer(
            &self.instance_buf,
            0,
            bytemuck::cast_slice(&instances[..count]),
        );
    }

    pub fn draw<'a>(
        &'a self,
        rp: &mut wgpu::RenderPass<'a>,
        globals_bg: &'a wgpu::BindGroup,
        sun_shadow_bg: &'a wgpu::BindGroup,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let n = count.min(self.instance_capacity as u32);
        rp.set_pipeline(&self.pipeline);
        rp.set_bind_group(0, globals_bg, &[]);
        rp.set_bind_group(1, &self.bg, &[]);
        rp.set_bind_group(2, sun_shadow_bg, &[]);
        rp.draw(0..VERTS_PER_TUFT, 0..n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ground_cover_wgsl_parses_and_validates() {
        let source = [
            include_str!("lookdev_uniform.wgsl"),
            include_str!("aerial_perspective.wgsl"),
            include_str!("cloud_shadow_common.wgsl"),
            include_str!("cloud_shadow_sample.wgsl"),
            include_str!("ground_cover.wgsl"),
        ]
        .join("\n");
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
            panic!(
                "ground_cover.wgsl parse error:\n{}",
                e.emit_to_string(&source)
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("ground_cover.wgsl validation failed");

        let cull_mod = naga::front::wgsl::parse_str(GROUND_COVER_CULL_WGSL).unwrap_or_else(|e| {
            panic!(
                "ground_cover cull wgsl parse error:\n{}",
                e.emit_to_string(GROUND_COVER_CULL_WGSL)
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&cull_mod)
        .expect("ground_cover cull wgsl validation failed");
    }

    #[test]
    fn gpu_driven_ground_cover_layouts_and_arena_allocator_invariants() {
        assert_eq!(std::mem::size_of::<CompactGroundCoverGpu>(), 64);
        assert_eq!(std::mem::size_of::<ActiveGroundCoverCellGpu>(), 48);
        assert_eq!(std::mem::size_of::<VisibleCoverRefGpu>(), 8);
        assert_eq!(std::mem::size_of::<CoverCullParamsGpu>(), 128);
        assert_eq!(std::mem::size_of::<DrawIndirectArgsGpu>(), 16);

        let mut alloc = RangeAllocator::new(16);
        assert_eq!(alloc.high_water(), 0);
        let a = alloc.allocate(4).unwrap();
        let b = alloc.allocate(6).unwrap();
        let c = alloc.allocate(6).unwrap();
        assert_eq!((a, b, c), (0, 4, 10));
        assert_eq!(alloc.high_water(), 16);
        assert_eq!(alloc.allocate(1), None);

        // Free middle then neighbors -> coalesces into full [0..16).
        alloc.free(b, 6);
        assert_eq!(alloc.free_ranges, vec![(4, 6)]);
        alloc.free(a, 4);
        assert_eq!(alloc.free_ranges, vec![(0, 10)]);
        alloc.free(c, 6);
        assert_eq!(alloc.free_ranges, vec![(0, 16)]);
        assert_eq!(alloc.high_water(), 0);

        // Grow extends trailing free range.
        let d = alloc.allocate(12).unwrap();
        assert_eq!(d, 0);
        assert_eq!(alloc.high_water(), 12);
        alloc.grow_to(32);
        assert_eq!(alloc.capacity(), 32);
        assert_eq!(alloc.free_ranges, vec![(12, 20)]);
        let e = alloc.allocate(20).unwrap();
        assert_eq!(e, 12);
        assert_eq!(alloc.high_water(), 32);
    }

    #[test]
    fn compute_ground_cover_bound_encloses_tufts_and_compact_pack_is_exact() {
        assert_eq!(compute_ground_cover_bound(&[]), None);
        let tufts = vec![
            GroundCoverTuft {
                origin_ecef: DVec3::new(1000.0, 2000.0, 3000.0),
                up_ecef: [0.0, 1.0, 0.0],
                color_linear: [0.1, 0.2, 0.05],
                height_m: 1.5,
                width_m: 0.04,
                yaw_rad: 1.2,
                rnd: 0.37,
                kind: 3,
            },
            GroundCoverTuft {
                origin_ecef: DVec3::new(1010.0, 2004.0, 2992.0),
                up_ecef: [0.0, 1.0, 0.0],
                color_linear: [0.2, 0.18, 0.15],
                height_m: 0.8,
                width_m: 1.6,
                yaw_rad: 2.5,
                rnd: 0.81,
                kind: 5,
            },
        ];
        let (center, radius) = compute_ground_cover_bound(&tufts).unwrap();
        for t in &tufts {
            assert!(
                t.origin_ecef.distance(center) + f64::from(t.height_m) <= f64::from(radius) + 1e-3
            );
        }
        let packed = pack_compact_ground_cover(&tufts, center);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].rnd_kind_pad[1], 3.0);
        assert_eq!(packed[1].rnd_kind_pad[1], 5.0);
        let recon = center
            + DVec3::new(
                f64::from(packed[0].local_pos_height[0]),
                f64::from(packed[0].local_pos_height[1]),
                f64::from(packed[0].local_pos_height[2]),
            );
        assert!(recon.distance(tufts[0].origin_ecef) < 1e-4);
    }

    #[test]
    fn distance_fade_is_smooth_and_bounded() {
        assert_eq!(ground_cover_distance_fade(0.0), 1.0);
        assert_eq!(ground_cover_distance_fade(GROUND_COVER_INNER_M), 1.0);
        let mid = ground_cover_distance_fade((GROUND_COVER_INNER_M + GROUND_COVER_OUTER_M) * 0.5);
        assert!((mid - 0.5).abs() < 1e-4, "mid fade {mid}");
        assert_eq!(ground_cover_distance_fade(GROUND_COVER_OUTER_M), 0.0);
        assert_eq!(
            ground_cover_distance_fade(GROUND_COVER_OUTER_M + 100.0),
            0.0
        );
    }

    fn synthetic_packed_cell(
        lat_deg: f64,
        lon_deg: f64,
        elev_m: f32,
        mat_id: u8,
        vertex_rgbas: [[u8; 4]; 3],
        normal: [f32; 3],
    ) -> PackedRenderCell {
        use vearth_core::cell::{CellId, ChunkAddr};
        use vearth_core::ellipsoid;
        use vearth_core::mesh::{MeshBuffers, encode_surface_normal};
        use vearth_gen::{SurfaceBatch, SurfaceCell};

        let dir = ellipsoid::geodetic_to_ecef(lat_deg.to_radians(), lon_deg.to_radians(), 0.0)
            .normalize();
        let cell = CellId::from_dir(dir, 17);
        let addr = ChunkAddr { cell, k: 0 };
        let frame = ChunkFrame::of(addr);
        let y_local = (f64::from(elev_m) / frame.grid_scale.y) as f32;
        let payload = 2 | (3 << 3) | (u32::from(mat_id) << 5);
        let face_ao = encode_surface_normal(payload, normal);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for z in 0..8 {
            for x in 0..8 {
                let bx = (x * 4) as f32;
                let bz = (z * 4) as f32;
                let base = vertices.len() as u32;
                vertices.push(SurfaceVertex {
                    pos: [bx, y_local, bz],
                    face_ao,
                    rgba: vertex_rgbas[0],
                });
                vertices.push(SurfaceVertex {
                    pos: [bx + 4.0, y_local, bz],
                    face_ao,
                    rgba: vertex_rgbas[1],
                });
                vertices.push(SurfaceVertex {
                    pos: [bx + 4.0, y_local, bz + 4.0],
                    face_ao,
                    rgba: vertex_rgbas[2],
                });
                indices.extend([base, base + 1, base + 2]);
            }
        }
        let surface = SurfaceCell {
            cell,
            batches: vec![SurfaceBatch {
                addr,
                mesh: MeshBuffers { vertices, indices },
                detail: None,
                shadow_omissions: Vec::new(),
            }],
            height_range: (elev_m - 1.0, elev_m + 1.0),
            terrain_relief_m: 0.0,
            terrain_step_m: 0.0,
            terrain_detail: None,
            terrain_collision: None,
            solid_collision: Default::default(),
            water: Vec::new(),
            road_guides: Vec::new(),
            night_lights: Vec::new(),
            tree_instances: Vec::new(),
            flora: Vec::new(),
            complete: true,
        };
        crate::prepared_render::pack_surface_cell(surface).unwrap()
    }

    #[test]
    fn sahara_desert_stays_strictly_zero_tufts_while_coastal_dune_ecotone_and_forest_edges_populate()
     {
        // 1. Erg Chebbi Sahara desert sand (`mat_id = 2`, both warm apricot and
        //    neutral palette SAND at high or low altitude): strictly 0 tufts!
        for (elev, rgba) in [
            (720.0_f32, [212, 162, 108, 255]),
            (720.0_f32, [197, 183, 146, 255]),
            (4.0_f32, [197, 183, 146, 255]),
            (4.0_f32, [148, 138, 102, 255]),
        ] {
            let sahara = synthetic_packed_cell(31.15, -3.98, elev, 2, [rgba; 3], [0.0, 1.0, 0.0]);
            let sahara_tufts = extract_cell_ground_cover(&sahara);
            assert!(
                sahara_tufts.is_empty(),
                "Erg Chebbi Sahara (elev={elev}, rgba={rgba:?}) must remain strictly 0 tufts, got {}",
                sahara_tufts.len()
            );
        }

        // 2. Bare beach sand & low foreshore sand (< 4.5 m) stay strictly clean (0 tufts),
        //    while elevated marram-tinted back-beach dunes (`elev >= 4.5 m`) admit sparse
        //    slender marram dune grass (`kind = 0`, zero freshwater `kind = 3` cattails).
        let bare_beach = synthetic_packed_cell(
            -16.50,
            -151.74,
            3.5,
            2,
            [[197, 183, 146, 255]; 3],
            [0.0, 1.0, 0.0],
        );
        assert!(
            extract_cell_ground_cover(&bare_beach).is_empty(),
            "bare un-ecotoned beach sand must stay free of dune grass"
        );
        let low_beach = synthetic_packed_cell(
            -16.50,
            -151.74,
            3.5,
            2,
            [[148, 142, 102, 255]; 3],
            [0.0, 1.0, 0.0],
        );
        assert!(
            extract_cell_ground_cover(&low_beach).is_empty(),
            "low foreshore beach sand below 4.5 m must stay strictly free of tufts"
        );
        let dune = synthetic_packed_cell(
            -16.50,
            -151.74,
            6.0,
            2,
            [[148, 142, 102, 255]; 3],
            [0.0, 1.0, 0.0],
        );
        let dune_tufts = extract_cell_ground_cover(&dune);
        assert!(
            !dune_tufts.is_empty() && dune_tufts.iter().all(|t| t.kind == 0),
            "back-beach dune-ecotone sand (>= 4.5 m) must admit sparse kind=0 marram grass (zero cattails): {}",
            dune_tufts.len()
        );

        // 3. Forest-edge transition triangles boost UnderstoryShrub (4) & ShadeFern (1).
        let meadow = synthetic_packed_cell(
            46.5,
            8.0,
            800.0,
            3,
            [[116, 136, 82, 255]; 3],
            [0.0, 1.0, 0.0],
        );
        let edge = synthetic_packed_cell(
            46.5,
            8.0,
            800.0,
            3,
            [[64, 82, 46, 255], [114, 132, 78, 255], [112, 130, 76, 255]],
            [0.0, 1.0, 0.0],
        );
        let meadow_tufts = extract_cell_ground_cover(&meadow);
        let edge_tufts = extract_cell_ground_cover(&edge);
        let edge_shrubs = edge_tufts.iter().filter(|t| t.kind == 4).count();
        let meadow_shrubs = meadow_tufts.iter().filter(|t| t.kind == 4).count();
        let edge_ferns = edge_tufts.iter().filter(|t| t.kind == 1).count();
        assert!(
            edge_shrubs > meadow_shrubs && edge_ferns > 0,
            "forest edge must boost shrubs ({edge_shrubs} vs {meadow_shrubs}) and ferns ({edge_ferns})"
        );

        // 4. Talus apron scree slope boosts AlpineBoulder (kind = 5).
        let slope_n = [0.65_f32, 0.76, 0.0];
        let grass_slope =
            synthetic_packed_cell(46.0, 7.7, 1800.0, 3, [[82, 128, 66, 255]; 3], slope_n);
        let talus_apron =
            synthetic_packed_cell(46.0, 7.7, 1800.0, 3, [[116, 112, 105, 255]; 3], slope_n);
        let grass_boulders = extract_cell_ground_cover(&grass_slope)
            .iter()
            .filter(|t| t.kind == 5)
            .count();
        let talus_boulders = extract_cell_ground_cover(&talus_apron)
            .iter()
            .filter(|t| t.kind == 5)
            .count();
        assert!(
            talus_boulders > grass_boulders,
            "talus apron must boost AlpineBoulder clusters: {talus_boulders} vs {grass_boulders}"
        );
    }

    #[test]
    fn fade_margin_and_organic_boulder_shrub_proportions_hold() {
        // CPU distance fade must provide a wide smooth transition band that
        // shrinks tufts smoothly to 0.0 at GROUND_COVER_OUTER_M before culling.
        assert!(
            GROUND_COVER_OUTER_M - GROUND_COVER_INNER_M >= 50.0,
            "fade band ({GROUND_COVER_INNER_M}..{GROUND_COVER_OUTER_M}) must be wide enough to avoid popping"
        );
        assert!(
            ground_cover_distance_fade(GROUND_COVER_OUTER_M - 15.0) > 0.05,
            "CPU fade 15 m inside outer radius must stay well above 0.01 culling floor"
        );

        let slope_n = [0.65_f32, 0.76, 0.0];
        let talus = synthetic_packed_cell(46.0, 7.7, 1800.0, 4, [[122, 118, 110, 255]; 3], slope_n);
        let boulders: Vec<_> = extract_cell_ground_cover(&talus)
            .into_iter()
            .filter(|t| t.kind == 5)
            .collect();
        assert!(!boulders.is_empty(), "rocky slope should emit boulders");
        for b in &boulders {
            let aspect = b.width_m / b.height_m.max(1e-3);
            assert!(
                (1.64..=2.51).contains(&aspect),
                "boulder diameter/height ratio {aspect} must be broad & grounded"
            );
        }

        let edge = synthetic_packed_cell(
            46.5,
            8.0,
            800.0,
            3,
            [[64, 82, 46, 255], [114, 132, 78, 255], [112, 130, 76, 255]],
            [0.0, 1.0, 0.0],
        );
        let shrubs: Vec<_> = extract_cell_ground_cover(&edge)
            .into_iter()
            .filter(|t| t.kind == 4)
            .collect();
        assert!(!shrubs.is_empty(), "forest edge should emit shrubs");
        for s in &shrubs {
            assert!(
                s.color_linear[1] > s.color_linear[0] && s.color_linear[1] > s.color_linear[2],
                "shrub base tint {:?} must stay olive-emerald green",
                s.color_linear
            );
            assert!(
                s.width_m <= 1.10,
                "shrub width {} should stay compact, not oversized",
                s.width_m
            );
        }
    }

    #[test]
    fn wetland_emits_tall_clumped_reeds_without_boulders_and_calcareous_dunes_emit_heath_scrub() {
        // 1. Wetland (`mat_id = 70`) must NEVER emit boulders (`kind == 5`),
        //    and must emit ~65% tall sawgrass/reeds (`kind == 3`, 0.85..1.65 m) +
        //    ~35% dense emerald-olive marsh sedge (`kind == 0`, 0.45..0.85 m)
        //    across grassy prairies (`patch > 0.24`), leaving narrow open sloughs.
        let marsh = synthetic_packed_cell(
            25.86,
            -80.78,
            1.5,
            70,
            [[68, 92, 54, 255]; 3],
            [0.0, 1.0, 0.0],
        );
        let marsh_tufts = extract_cell_ground_cover(&marsh);
        assert!(
            !marsh_tufts.is_empty(),
            "wetland prairies should emit sawgrass reeds and marsh sedge"
        );
        assert!(
            marsh_tufts.iter().all(|t| t.kind != 5),
            "wetland marshes must never spawn granite boulders"
        );
        let reeds: Vec<_> = marsh_tufts.iter().filter(|t| t.kind == 3).collect();
        let sedges: Vec<_> = marsh_tufts.iter().filter(|t| t.kind == 0).collect();
        assert!(!reeds.is_empty(), "wetland must emit tall sawgrass/reeds");
        assert!(!sedges.is_empty(), "wetland must emit dense marsh sedge");
        let reed_frac = reeds.len() as f32 / marsh_tufts.len() as f32;
        assert!(
            (0.52..=0.78).contains(&reed_frac),
            "wetland reed fraction {reed_frac:.2} should be ~0.65"
        );
        for r in &reeds {
            assert!(
                (0.85..=1.66).contains(&r.height_m),
                "wetland sawgrass/reed height {} must be in 0.85..1.65 m",
                r.height_m
            );
            assert!(
                organic_patch_density(r.origin_ecef) > 0.24,
                "wetland tufts must cover grassy prairies leaving narrow open sloughs"
            );
        }
        for s in &sedges {
            assert!(
                (0.45..=0.86).contains(&s.height_m),
                "wetland sedge height {} must be in 0.45..0.85 m",
                s.height_m
            );
            assert!(
                organic_patch_density(s.origin_ecef) > 0.24,
                "wetland sedge must stay outside narrow open sloughs"
            );
        }

        // 2. Active coastal beach sand (sub-biome 1 at 2.0 m or 8.0 m) stays strictly
        //    0 tufts, while elevated barrier dunes (`>= 9.0 m`, e.g. Hutt Lagoon at 12 m)
        //    emit sparse olive coastal heath scrub (`kind = 4`).
        let make_sub1_sand = |elev_m: f32| {
            let mut cell = synthetic_packed_cell(
                -28.15,
                114.24,
                elev_m,
                2,
                [[214, 206, 184, 255]; 3],
                [0.0, 1.0, 0.0],
            );
            for chunk in &mut cell.chunks {
                match &mut chunk.vertices {
                    TerrainVertices::Full(verts) => {
                        for v in verts {
                            v.face_ao = (v.face_ao & !(3 << 13)) | (1 << 13);
                        }
                    }
                    TerrainVertices::Packed(verts) => {
                        for pv in verts {
                            let mut full = pv.to_full();
                            full.face_ao = (full.face_ao & !(3 << 13)) | (1 << 13);
                            *pv = vearth_core::mesh::PackedSurfaceVertex::try_from_full(full)
                                .unwrap();
                        }
                    }
                }
            }
            cell
        };
        assert!(
            extract_cell_ground_cover(&make_sub1_sand(2.0)).is_empty(),
            "active coastal beach at 2 m must never grow heath scrub bushes"
        );
        assert!(
            extract_cell_ground_cover(&make_sub1_sand(8.0)).is_empty(),
            "coastal sand below 9 m must never grow barrier-dune heath scrub"
        );
        let hutt = make_sub1_sand(12.0);
        let heath_tufts = extract_cell_ground_cover(&hutt);
        assert!(
            !heath_tufts.is_empty() && heath_tufts.iter().all(|t| t.kind == 4),
            "elevated coastal barrier dunes (>= 9 m) must emit sparse kind=4 olive heath scrub: {}",
            heath_tufts.len()
        );
        for s in &heath_tufts {
            assert!(
                s.color_linear[1] > s.color_linear[0] && s.color_linear[1] > s.color_linear[2],
                "coastal heath scrub tint {:?} must stay olive green",
                s.color_linear
            );
        }
    }
}

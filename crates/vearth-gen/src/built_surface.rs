//! Shared bounds, mesh compaction and source preparation for continuous structures.

use crate::{ShadowOmission, SurfaceBatch};
use vearth_core::{
    cell::{CellId, ChunkAddr},
    chunk::CHUNK_DIM,
    frame::ChunkFrame,
    mesh::{MeshBuffers, SURFACE_NORMAL_FLAG, SurfaceVertex, TERRAIN_GEOMETRIC_NORMAL},
};

pub(crate) const BUILDING_BASE_BUDGET_BYTES: usize = 6 * 1024 * 1024;
pub(crate) const ROAD_BASE_BUDGET_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const BRIDGE_BASE_BUDGET_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const MAX_U16_BATCH_VERTICES: usize = 60_000;

#[inline]
pub(crate) const fn bridge_budget_bytes(level: u8) -> usize {
    match level {
        0..=12 => 384 * 1024,
        13..=14 => 768 * 1024,
        _ => BRIDGE_BASE_BUDGET_BYTES,
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) const fn building_budget_bytes(level: u8) -> usize {
    match level {
        0..=12 => 512 * 1024,
        13..=14 => 1536 * 1024,
        _ => BUILDING_BASE_BUDGET_BYTES,
    }
}

const PACKED_Y_MIN_Q: i64 = -8_192;
const PACKED_Y_MAX_Q: i64 = 8_191;
const CHUNK_DIM_Q: i64 = (CHUNK_DIM as i64) * 64;

/// Full-feature bounds, retained across cell clipping for consistent detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuiltDetailBounds {
    pub center: [f32; 3],
    pub radius_m: f32,
    pub min_screen_px: f32,
}

pub(crate) fn mesh_bytes(mesh: &MeshBuffers) -> usize {
    mesh.vertices.len() * std::mem::size_of::<vearth_core::mesh::SurfaceVertex>()
        + mesh.indices.len() * std::mem::size_of::<u32>()
}

/// Snaps a local grid coordinate to `1/64` grid unit when inside the signed
/// 14-bit `PackedSurfaceVertex` normal-mode range `[-128.0, 127.984375]`.
#[inline]
pub(crate) fn snap_packable_coord(value: f32) -> f32 {
    if value.is_finite() && (-128.0..=127.984_375).contains(&value) {
        let snapped = (value * 64.0).round() / 64.0;
        if snapped == 0.0 { 0.0 } else { snapped }
    } else {
        value
    }
}

/// Returns the effective vertex quantization threshold for `frame`.
/// Thin road/pavement ribbons (`max_step_m < 0.08`) keep their tight clearance
/// tolerance so they never snap coplanar with graded terrain. Solid 3D built
/// structures (`max_step_m >= 0.08`) at coarse L11..=L16 views tolerate the
/// cell's `1/64`-grid quantum so distant city/bridge/landmark meshes remain in
/// 12-byte `PackedSurfaceVertex`.
#[inline]
fn effective_max_step_m(frame: &ChunkFrame, max_step_m: f64) -> f64 {
    if max_step_m >= 0.08 {
        match frame.addr.cell.level {
            11..=14 => (frame.grid_scale.max_element() / 64.0).max(max_step_m) * 1.05,
            15 => max_step_m.max(0.18),
            16 => max_step_m.max(0.095),
            _ => max_step_m,
        }
    } else {
        max_step_m
    }
}

#[inline]
fn vertex_payload_packable(v: &SurfaceVertex) -> bool {
    if v.face_ao & SURFACE_NORMAL_FLAG != 0 {
        const ALLOWED_PAYLOAD: u32 = SURFACE_NORMAL_FLAG | (0x3fff << 16) | 0x7fff;
        v.face_ao & !ALLOWED_PAYLOAD == 0 && v.rgba[3] == TERRAIN_GEOMETRIC_NORMAL
    } else {
        v.face_ao & !0x7fff == 0
    }
}

#[inline]
fn vertex_xz_and_payload_packable(v: &SurfaceVertex) -> bool {
    vertex_payload_packable(v)
        && v.pos[0].is_finite()
        && v.pos[2].is_finite()
        && (-128.0..=127.984_375).contains(&v.pos[0])
        && (-128.0..=127.984_375).contains(&v.pos[2])
}

/// Quantizes a vertical coordinate to integer `1/64`-grid units in the batch's
/// original `k` frame before any `dk * CHUNK_DIM` shift. Because `dk * CHUNK_DIM`
/// is an exact multiple of `1/64`, quantizing before shifting guarantees that
/// shared vertices placed in adjacent vertical bands decode to bit-identical
/// world heights with zero cracks.
#[inline]
fn quantize_y_q64(value: f32) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let scaled = (f64::from(value) * 64.0).round();
    if !scaled.is_finite() || scaled.abs() > 1.0e11 {
        return None;
    }
    Some(scaled as i64)
}

/// Computes the inclusive `[dk_min, dk_max]` range of integer `k` shifts that
/// place `[q_lo, q_hi]` (in `1/64`-grid units) inside the signed 14-bit
/// `PackedSurfaceVertex` range `[-8192, 8191]`.
#[inline]
fn dk_range_for_q(base_k: i32, q_lo: i64, q_hi: i64) -> Option<(i32, i32)> {
    if q_lo > q_hi {
        return None;
    }
    let dk_min_i64 = (q_hi - PACKED_Y_MAX_Q + (CHUNK_DIM_Q - 1)).div_euclid(CHUNK_DIM_Q);
    let dk_max_i64 = (q_lo - PACKED_Y_MIN_Q).div_euclid(CHUNK_DIM_Q);
    if dk_min_i64 > dk_max_i64 {
        return None;
    }
    let max_k = i32::MAX / CHUNK_DIM as i32;
    let min_k = i32::MIN / CHUNK_DIM as i32;
    let safe_dk_min = i64::from(min_k.saturating_sub(base_k).max(min_k));
    let safe_dk_max = i64::from(max_k.saturating_sub(base_k).min(max_k));
    let lo = dk_min_i64.max(safe_dk_min);
    let hi = dk_max_i64.min(safe_dk_max);
    if lo > hi {
        return None;
    }
    Some((lo as i32, hi as i32))
}

#[inline]
fn choose_centered_dk(dk_min: i32, dk_max: i32) -> i32 {
    if dk_min <= 0 && 0 <= dk_max {
        0
    } else {
        dk_min + (dk_max - dk_min) / 2
    }
}

fn rebase_and_snap_batch(batch: &mut SurfaceBatch, dk: i32) {
    if dk != 0 {
        let shift_y = (dk * CHUNK_DIM as i32) as f32;
        batch.addr.k += dk;
        if let Some(detail) = &mut batch.detail {
            detail.center[1] -= shift_y;
        }
    }
    let shift_q = i64::from(dk) * CHUNK_DIM_Q;
    for v in &mut batch.mesh.vertices {
        v.pos[0] = snap_packable_coord(v.pos[0]);
        let q = quantize_y_q64(v.pos[1]).expect("packable y must be finite");
        let shifted_q = q - shift_q;
        debug_assert!((PACKED_Y_MIN_Q..=PACKED_Y_MAX_Q).contains(&shifted_q));
        let y = shifted_q as f32 / 64.0;
        v.pos[1] = if y == 0.0 { 0.0 } else { y };
        v.pos[2] = snap_packable_coord(v.pos[2]);
    }
}

/// Quantizes all vertex positions of `mesh` to `1/64` grid units so it packs
/// cleanly into 12-byte `PackedSurfaceVertex`, provided the grid quantum is
/// below the effective `max_step_m` and every vertex lies within the packable range.
pub(crate) fn snap_mesh_for_packing(frame: &ChunkFrame, mesh: &mut MeshBuffers, max_step_m: f64) {
    let limit_m = effective_max_step_m(frame, max_step_m);
    if mesh.vertices.is_empty() || frame.grid_scale.max_element() / 64.0 >= limit_m {
        return;
    }
    let all_packable = mesh.vertices.iter().all(|v| {
        vertex_payload_packable(v)
            && v.pos
                .iter()
                .all(|&c| c.is_finite() && (-128.0..=127.984_375).contains(&c))
    });
    if !all_packable {
        return;
    }
    for v in &mut mesh.vertices {
        for c in &mut v.pos {
            *c = snap_packable_coord(*c);
        }
    }
}

/// Attempts to pack `batch` into a single `k`-rebased band. Returns `Ok(batch)`
/// when packed or when packing does not apply (empty, mismatched cell, or step
/// above tolerance), and `Err(batch)` when per-triangle vertical band splitting
/// should be attempted.
fn try_pack_single_band(
    cell: CellId,
    mut batch: SurfaceBatch,
    max_step_m: f64,
) -> Result<SurfaceBatch, SurfaceBatch> {
    if batch.mesh.vertices.is_empty() || batch.addr.cell != cell {
        return Ok(batch);
    }
    let frame = ChunkFrame::of(batch.addr);
    let limit_m = effective_max_step_m(&frame, max_step_m);
    if frame.grid_scale.max_element() / 64.0 >= limit_m {
        return Ok(batch);
    }
    let mut q_lo = i64::MAX;
    let mut q_hi = i64::MIN;
    for v in &batch.mesh.vertices {
        if !vertex_xz_and_payload_packable(v) {
            return Err(batch);
        }
        let Some(q) = quantize_y_q64(v.pos[1]) else {
            return Err(batch);
        };
        q_lo = q_lo.min(q);
        q_hi = q_hi.max(q);
    }
    let Some((dk_min, dk_max)) = dk_range_for_q(batch.addr.k, q_lo, q_hi) else {
        return Err(batch);
    };
    let dk = choose_centered_dk(dk_min, dk_max);
    rebase_and_snap_batch(&mut batch, dk);
    Ok(batch)
}

/// Rebases a built `SurfaceBatch` vertically onto a chunk `k` layer whose local
/// coordinates fit inside the 14-bit `PackedSurfaceVertex` range `[-128.0, 127.984375]`
/// and quantizes vertices to `1/64` grid units when the grid quantum is below
/// the effective `max_step_m`. Preserves exact world ECEF placement (including
/// `detail.center`) across all elevations.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pack_built_batch(cell: CellId, batch: SurfaceBatch, max_step_m: f64) -> SurfaceBatch {
    try_pack_single_band(cell, batch, max_step_m).unwrap_or_else(|b| b)
}

fn clip_shadow_omissions(
    omissions: &[ShadowOmission],
    start: usize,
    end: usize,
) -> Vec<ShadowOmission> {
    if omissions.is_empty() || start >= end {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &span in omissions {
        let s0 = span.first_index as usize;
        let s1 = s0 + span.index_count as usize;
        if s1 <= start {
            continue;
        }
        if s0 >= end {
            break;
        }
        let c0 = s0.max(start);
        let c1 = s1.min(end);
        if c1 > c0 {
            out.push(ShadowOmission {
                first_index: (c0 - start) as u32,
                index_count: (c1 - c0) as u32,
                max_deviation_m: span.max_deviation_m,
            });
        }
    }
    out
}

fn push_u16_batches(batch: SurfaceBatch, out: &mut Vec<SurfaceBatch>) {
    if batch.mesh.indices.is_empty() {
        return;
    }
    if batch.mesh.vertices.len() <= MAX_U16_BATCH_VERTICES {
        out.push(batch);
        return;
    }

    let mut cur_vertices = Vec::with_capacity(MAX_U16_BATCH_VERTICES);
    let mut cur_indices = Vec::new();
    let mut remap: rustc_hash::FxHashMap<u32, u32> = rustc_hash::FxHashMap::default();
    let mut batch_index_start = 0usize;

    for (tri_idx, tri) in batch.mesh.indices.chunks_exact(3).enumerate() {
        let index_offset = tri_idx * 3;
        let mut new_verts = 0usize;
        for (k, &vi) in tri.iter().enumerate() {
            if !remap.contains_key(&vi) && !tri[..k].contains(&vi) {
                new_verts += 1;
            }
        }
        if !cur_indices.is_empty() && cur_vertices.len() + new_verts > MAX_U16_BATCH_VERTICES {
            out.push(SurfaceBatch {
                addr: batch.addr,
                mesh: MeshBuffers {
                    vertices: std::mem::take(&mut cur_vertices),
                    indices: std::mem::take(&mut cur_indices),
                },
                detail: batch.detail,
                shadow_omissions: clip_shadow_omissions(
                    &batch.shadow_omissions,
                    batch_index_start,
                    index_offset,
                ),
            });
            remap.clear();
            batch_index_start = index_offset;
        }
        for &vi in tri {
            let mapped = *remap.entry(vi).or_insert_with(|| {
                let id = cur_vertices.len() as u32;
                cur_vertices.push(batch.mesh.vertices[vi as usize]);
                id
            });
            cur_indices.push(mapped);
        }
    }
    if !cur_indices.is_empty() {
        out.push(SurfaceBatch {
            addr: batch.addr,
            mesh: MeshBuffers {
                vertices: cur_vertices,
                indices: cur_indices,
            },
            detail: batch.detail,
            shadow_omissions: clip_shadow_omissions(
                &batch.shadow_omissions,
                batch_index_start,
                batch.mesh.indices.len(),
            ),
        });
    }
}

struct BandBuilder {
    vertices: Vec<SurfaceVertex>,
    indices: Vec<u32>,
    remap: rustc_hash::FxHashMap<u32, u32>,
    shadow_omissions: Vec<ShadowOmission>,
}

impl BandBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            remap: rustc_hash::FxHashMap::default(),
            shadow_omissions: Vec::new(),
        }
    }

    fn push_triangle(
        &mut self,
        src_vertices: &[SurfaceVertex],
        tri: &[u32],
        omission_dev_m: Option<f32>,
    ) {
        let dst_first = self.indices.len() as u32;
        for &vi in tri {
            let mapped = *self.remap.entry(vi).or_insert_with(|| {
                let id = self.vertices.len() as u32;
                self.vertices.push(src_vertices[vi as usize]);
                id
            });
            self.indices.push(mapped);
        }
        if let Some(max_deviation_m) = omission_dev_m {
            if let Some(last) = self.shadow_omissions.last_mut()
                && last.first_index + last.index_count == dst_first
                && last.max_deviation_m.to_bits() == max_deviation_m.to_bits()
            {
                last.index_count += 3;
            } else {
                self.shadow_omissions.push(ShadowOmission {
                    first_index: dst_first,
                    index_count: 3,
                    max_deviation_m,
                });
            }
        }
    }
}

/// Partitions a batch whose vertical span exceeds one signed 14-bit packed band
/// (or contains isolated unpackable triangles) into the minimum number of
/// `k`-rebased packed bands plus an unpacked fallback sub-batch for any single
/// mega-tall or out-of-range triangle, preserving `detail` and `shadow_omissions`.
fn split_vertical_bands_and_pack(batch: SurfaceBatch, out: &mut Vec<SurfaceBatch>) {
    let tri_count = batch.mesh.indices.len() / 3;
    let mut tri_dk_ranges: Vec<Option<(i32, i32)>> = Vec::with_capacity(tri_count);
    let mut unique_ranges: rustc_hash::FxHashSet<(i32, i32)> = rustc_hash::FxHashSet::default();

    for tri in batch.mesh.indices.chunks_exact(3) {
        let mut packable = true;
        let mut q_lo = i64::MAX;
        let mut q_hi = i64::MIN;
        for &vi in tri {
            let v = &batch.mesh.vertices[vi as usize];
            if !vertex_xz_and_payload_packable(v) {
                packable = false;
                break;
            }
            let Some(q) = quantize_y_q64(v.pos[1]) else {
                packable = false;
                break;
            };
            q_lo = q_lo.min(q);
            q_hi = q_hi.max(q);
        }
        let range = if packable {
            dk_range_for_q(batch.addr.k, q_lo, q_hi)
        } else {
            None
        };
        if let Some(r) = range {
            unique_ranges.insert(r);
        }
        tri_dk_ranges.push(range);
    }

    if unique_ranges.is_empty() {
        push_u16_batches(batch, out);
        return;
    }

    // Optimal greedy interval hitting set: sorting by `dk_max` ascending and
    // picking `dk_max` whenever the previous `dk` misses guarantees the minimum
    // possible number of vertical bands and keeps `chosen_dks` strictly sorted.
    let mut intervals: Vec<(i32, i32)> = unique_ranges.into_iter().collect();
    intervals.sort_unstable_by_key(|&(lo, hi)| (hi, lo));
    let mut chosen_dks: Vec<i32> = Vec::new();
    for (lo, hi) in intervals {
        if chosen_dks.last().is_some_and(|&dk| dk >= lo && dk <= hi) {
            continue;
        }
        chosen_dks.push(hi);
    }

    let mut bands: Vec<BandBuilder> = (0..chosen_dks.len()).map(|_| BandBuilder::new()).collect();
    let mut fallback = BandBuilder::new();
    let mut omit_cursor = 0usize;

    for (tri_idx, (tri, range)) in batch
        .mesh
        .indices
        .chunks_exact(3)
        .zip(tri_dk_ranges)
        .enumerate()
    {
        let index_offset = tri_idx * 3;
        while omit_cursor < batch.shadow_omissions.len() {
            let span = batch.shadow_omissions[omit_cursor];
            if index_offset >= (span.first_index + span.index_count) as usize {
                omit_cursor += 1;
            } else {
                break;
            }
        }
        let omission_dev_m = batch.shadow_omissions.get(omit_cursor).and_then(|span| {
            (index_offset >= span.first_index as usize).then_some(span.max_deviation_m)
        });
        if let Some((dk_min, dk_max)) = range {
            let band_idx = chosen_dks.partition_point(|&dk| dk < dk_min);
            debug_assert!(band_idx < chosen_dks.len() && chosen_dks[band_idx] <= dk_max);
            bands[band_idx].push_triangle(&batch.mesh.vertices, tri, omission_dev_m);
        } else {
            fallback.push_triangle(&batch.mesh.vertices, tri, omission_dev_m);
        }
    }

    for (dk, band) in chosen_dks.into_iter().zip(bands) {
        if band.indices.is_empty() {
            continue;
        }
        let mut sub = SurfaceBatch {
            addr: batch.addr,
            mesh: MeshBuffers {
                vertices: band.vertices,
                indices: band.indices,
            },
            detail: batch.detail,
            shadow_omissions: band.shadow_omissions,
        };
        rebase_and_snap_batch(&mut sub, dk);
        push_u16_batches(sub, out);
    }

    if !fallback.indices.is_empty() {
        let sub = SurfaceBatch {
            addr: batch.addr,
            mesh: MeshBuffers {
                vertices: fallback.vertices,
                indices: fallback.indices,
            },
            detail: batch.detail,
            shadow_omissions: fallback.shadow_omissions,
        };
        push_u16_batches(sub, out);
    }
}

/// Compacts a built `SurfaceBatch`, partitions tall batches into `k`-rebased
/// vertical bands when their vertical span exceeds one signed 14-bit packed
/// range, splits meshes exceeding `MAX_U16_BATCH_VERTICES` into `u16`-indexable
/// sub-batches (preserving `shadow_omissions` and `detail`), and packs each
/// sub-batch to 12-byte `PackedSurfaceVertex`.
pub(crate) fn split_and_pack_built_batch(
    cell: CellId,
    mut batch: SurfaceBatch,
    max_step_m: f64,
    out: &mut Vec<SurfaceBatch>,
) {
    if batch.mesh.indices.is_empty() {
        return;
    }
    if batch.mesh.vertices.len() >= 256 {
        compact_mesh(&mut batch.mesh);
    }
    match try_pack_single_band(cell, batch, max_step_m) {
        Ok(packed_or_skipped) => push_u16_batches(packed_or_skipped, out),
        Err(tall_or_mixed) => split_vertical_bands_and_pack(tall_or_mixed, out),
    }
}

/// Cell-local 2D AABB spatial grid stored in flat CSR arrays (no per-bucket
/// heap allocations). Preserves exact AABB containment semantics, including
/// oversized and non-finite bounds placed into `overflow`.
pub(crate) struct SpatialAabbGrid<const G: usize> {
    bounds: Vec<[f64; 4]>,
    origin_x: f64,
    origin_y: f64,
    inv_cell_x: f64,
    inv_cell_y: f64,
    offsets: Vec<u32>,
    entries: Vec<u32>,
    overflow: Vec<u32>,
}

impl<const G: usize> SpatialAabbGrid<G> {
    pub(crate) fn new(bounds: Vec<[f64; 4]>) -> Self {
        const FLAT_THRESHOLD: usize = 8;
        let mut overflow = Vec::new();
        let mut finite_count = 0usize;
        let mut gx0 = f64::INFINITY;
        let mut gy0 = f64::INFINITY;
        let mut gx1 = f64::NEG_INFINITY;
        let mut gy1 = f64::NEG_INFINITY;
        for &b in &bounds {
            if b[0] <= b[2] && b[1] <= b[3] && b.iter().all(|v| v.is_finite()) {
                finite_count += 1;
                let cx = 0.5 * (b[0] + b[2]);
                let cy = 0.5 * (b[1] + b[3]);
                gx0 = gx0.min(cx);
                gy0 = gy0.min(cy);
                gx1 = gx1.max(cx);
                gy1 = gy1.max(cy);
            }
        }
        let dx = gx1 - gx0;
        let dy = gy1 - gy0;
        if finite_count <= FLAT_THRESHOLD
            || !dx.is_finite()
            || !dy.is_finite()
            || (dx <= 1e-6 && dy <= 1e-6)
        {
            for (idx, &b) in bounds.iter().enumerate() {
                if b[0] <= b[2] && b[1] <= b[3] {
                    overflow.push(idx as u32);
                }
            }
            return Self {
                bounds,
                origin_x: 0.0,
                origin_y: 0.0,
                inv_cell_x: 0.0,
                inv_cell_y: 0.0,
                offsets: Vec::new(),
                entries: Vec::new(),
                overflow,
            };
        }

        let inv_cell_x = if dx > 1e-6 { G as f64 / dx } else { 0.0 };
        let inv_cell_y = if dy > 1e-6 { G as f64 / dy } else { 0.0 };
        let max_c = (G - 1) as isize;
        let max_span_cells = ((G * G) / 4).max(4);
        let cell_range = |b: [f64; 4]| -> (usize, usize, usize, usize) {
            let x0 = (((b[0] - gx0) * inv_cell_x).floor() as isize).clamp(0, max_c) as usize;
            let x1 = (((b[2] - gx0) * inv_cell_x).floor() as isize).clamp(0, max_c) as usize;
            let y0 = (((b[1] - gy0) * inv_cell_y).floor() as isize).clamp(0, max_c) as usize;
            let y1 = (((b[3] - gy0) * inv_cell_y).floor() as isize).clamp(0, max_c) as usize;
            (x0, x1, y0, y1)
        };

        let mut counts = vec![0u32; G * G];
        let mut grid_items: Vec<(u32, usize, usize, usize, usize)> =
            Vec::with_capacity(finite_count);
        for (idx, &b) in bounds.iter().enumerate() {
            if !(b[0] <= b[2] && b[1] <= b[3]) {
                continue;
            }
            if !b.iter().all(|v| v.is_finite()) {
                overflow.push(idx as u32);
                continue;
            }
            let (x0, x1, y0, y1) = cell_range(b);
            if (x1 - x0 + 1) * (y1 - y0 + 1) > max_span_cells {
                overflow.push(idx as u32);
                continue;
            }
            for cy in y0..=y1 {
                let row = cy * G;
                for cx in x0..=x1 {
                    counts[row + cx] += 1;
                }
            }
            grid_items.push((idx as u32, x0, x1, y0, y1));
        }

        let mut offsets = vec![0u32; G * G + 1];
        let mut sum = 0u32;
        for cell in 0..(G * G) {
            offsets[cell] = sum;
            sum += counts[cell];
        }
        offsets[G * G] = sum;

        let mut cursor = offsets[..G * G].to_vec();
        let mut entries = vec![0u32; sum as usize];
        for (idx, x0, x1, y0, y1) in grid_items {
            for cy in y0..=y1 {
                let row = cy * G;
                for cx in x0..=x1 {
                    let cell = row + cx;
                    entries[cursor[cell] as usize] = idx;
                    cursor[cell] += 1;
                }
            }
        }

        Self {
            bounds,
            origin_x: gx0,
            origin_y: gy0,
            inv_cell_x,
            inv_cell_y,
            offsets,
            entries,
            overflow,
        }
    }

    #[inline]
    pub(crate) fn for_each_within(
        &self,
        px: f64,
        py: f64,
        pad: f64,
        mut visit: impl FnMut(usize) -> bool,
    ) {
        if !px.is_finite() || !py.is_finite() || !pad.is_finite() {
            return;
        }
        for &idx in &self.overflow {
            let b = self.bounds[idx as usize];
            if px >= b[0] - pad
                && px <= b[2] + pad
                && py >= b[1] - pad
                && py <= b[3] + pad
                && !visit(idx as usize)
            {
                return;
            }
        }
        if self.offsets.is_empty() {
            return;
        }
        let max_c = (G - 1) as isize;
        let cx0 = (((px - pad - self.origin_x) * self.inv_cell_x).floor() as isize).clamp(0, max_c)
            as usize;
        let cx1 = (((px + pad - self.origin_x) * self.inv_cell_x).floor() as isize).clamp(0, max_c)
            as usize;
        let cy0 = (((py - pad - self.origin_y) * self.inv_cell_y).floor() as isize).clamp(0, max_c)
            as usize;
        let cy1 = (((py + pad - self.origin_y) * self.inv_cell_y).floor() as isize).clamp(0, max_c)
            as usize;
        for cy in cy0..=cy1 {
            let row = cy * G;
            for cx in cx0..=cx1 {
                let cell = row + cx;
                let start = self.offsets[cell] as usize;
                let end = self.offsets[cell + 1] as usize;
                for &idx in &self.entries[start..end] {
                    let b = self.bounds[idx as usize];
                    if px >= b[0] - pad
                        && px <= b[2] + pad
                        && py >= b[1] - pad
                        && py <= b[3] + pad
                        && !visit(idx as usize)
                    {
                        return;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn any_within(
        &self,
        px: f64,
        py: f64,
        pad: f64,
        mut pred: impl FnMut(usize) -> bool,
    ) -> bool {
        let mut hit = false;
        self.for_each_within(px, py, pad, |idx| {
            if pred(idx) {
                hit = true;
                false
            } else {
                true
            }
        });
        hit
    }
}

/// Merge only bit-identical vertices, retaining hard edges and material seams.
/// Triangle order and every indexed vertex value remain unchanged. Indices
/// must already have been validated against the source vertex buffer.
pub(crate) fn compact_mesh(mesh: &mut MeshBuffers) {
    let mut vertices = Vec::new();
    let mut unique = rustc_hash::FxHashMap::default();
    for index in &mut mesh.indices {
        let vertex = mesh.vertices[*index as usize];
        let key = (vertex.pos.map(f32::to_bits), vertex.face_ao, vertex.rgba);
        *index = *unique.entry(key).or_insert_with(|| {
            let index = vertices.len() as u32;
            vertices.push(vertex);
            index
        });
    }
    mesh.vertices = vertices;
}

/// Share identical vertex records while retaining every source value, including
/// unreferenced records that contribute to conservative bounds or calibration.
/// Indices must have been validated; primitive order is unchanged.
pub fn compact_mesh_preserving_vertices(mesh: &mut MeshBuffers) {
    let source = std::mem::take(&mut mesh.vertices);
    let mut remap = Vec::with_capacity(source.len());
    let mut unique = rustc_hash::FxHashMap::default();
    for vertex in source {
        let key = (vertex.pos.map(f32::to_bits), vertex.face_ao, vertex.rgba);
        remap.push(*unique.entry(key).or_insert_with(|| {
            let index = mesh.vertices.len() as u32;
            mesh.vertices.push(vertex);
            index
        }));
    }
    for index in &mut mesh.indices {
        *index = remap[*index as usize];
    }
}

pub fn hash_detail(
    hasher: &mut vearth_core::contracts::SemanticHasher,
    detail: Option<BuiltDetailBounds>,
) {
    hasher.bool(detail.is_some());
    if let Some(detail) = detail {
        for value in detail.center {
            hasher.f32(value);
        }
        hasher.f32(detail.radius_m);
        hasher.f32(detail.min_screen_px);
    }
}

/// Fixed-detail caps covering every building, bridge, and inland-water datum
/// read the cell can make. Building and water datums are covered per feature
/// (see `DatumCover`), so a coarse cell prepares full-detail tiles only near
/// what samples them.
pub fn geometry_source_footprints(
    cell: vearth_core::cell::CellId,
    pack: &vearth_data::vectors::FeaturePack,
) -> Vec<crate::SourceFootprint> {
    let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
    let mut cover = crate::DatumCover::new(
        &frame,
        crate::datum_pitch_m(frame.column_latlon(0.5, 0.5).0),
    );
    crate::building_surface::add_datum_cover(&frame, pack, &mut cover);
    crate::water_surface::add_datum_cover(&frame, pack, &mut cover);
    let mut footprints = cover.footprints();
    footprints.extend(crate::bridges::source_footprint(&frame, pack));
    footprints
}

pub fn roof_source_footprint(
    cell: vearth_core::cell::CellId,
    pack: &vearth_data::vectors::FeaturePack,
) -> Option<crate::SourceFootprint> {
    crate::building_surface::roof_source_footprint(&ChunkFrame::of(ChunkAddr { cell, k: 0 }), pack)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::mesh::SurfaceVertex;
    #[test]
    fn vertex_compaction_retains_exact_triangles_and_hard_edges() {
        let mut mesh = MeshBuffers {
            vertices: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
                .map(|pos| SurfaceVertex {
                    pos,
                    face_ao: 42,
                    rgba: [128; 4],
                })
                .to_vec(),
            indices: vec![0, 1, 2],
        };
        let original = mesh.clone();
        let mut hard = mesh.vertices[0];
        hard.face_ao ^= 1;
        mesh.vertices.extend(original.vertices.clone());
        mesh.vertices.push(hard);
        mesh.indices.extend([3, 4, 5, 6, 1, 2]);
        let triangles: Vec<_> = mesh
            .indices
            .iter()
            .map(|&i| mesh.vertices[i as usize])
            .collect();
        compact_mesh(&mut mesh);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(
            triangles,
            mesh.indices
                .iter()
                .map(|&i| mesh.vertices[i as usize])
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn spatial_aabb_grid_matches_linear_scan_across_edge_cases() {
        let mut boxes = Vec::new();
        for i in 0..64 {
            let x = ((i * 37) % 200) as f64 - 100.0;
            let y = ((i * 53) % 200) as f64 - 100.0;
            boxes.push([x, y, x + (i % 7) as f64 + 1.0, y + (i % 5) as f64 + 1.0]);
        }
        // Giant polygon spanning the entire grid (goes to overflow).
        boxes.push([-5000.0, -5000.0, 5000.0, 5000.0]);
        // Empty box (skipped).
        boxes.push([
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ]);
        // Far outlier clamped to grid boundary.
        boxes.push([800.0, -400.0, 810.0, -390.0]);

        let grid = SpatialAabbGrid::<16>::new(boxes.clone());
        for (px, py, pad) in [
            (0.0, 0.0, 3.0),
            (-99.5, 42.25, 10.0),
            (805.0, -395.0, 2.0),
            (812.0, -395.0, 2.0),
            (-10_000.0, 0.0, 1.0),
        ] {
            let mut expected: Vec<usize> = boxes
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    px >= b[0] - pad && px <= b[2] + pad && py >= b[1] - pad && py <= b[3] + pad
                })
                .map(|(i, _)| i)
                .collect();
            let mut actual = Vec::new();
            grid.for_each_within(px, py, pad, |i| {
                actual.push(i);
                true
            });
            actual.sort_unstable();
            actual.dedup();
            expected.sort_unstable();
            assert_eq!(actual, expected, "mismatch at ({px}, {py}, pad={pad})");
        }
    }

    #[test]
    fn pack_built_batch_rebases_high_elevation_preserving_ecef_and_detail_center() {
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 19,
            i: 1 << 18,
            j: 1 << 18,
        };
        let frame0 = ChunkFrame::of(ChunkAddr { cell, k: 0 });
        // Simulate Kyoto hillside / Chamonix chalet at local_y ~ 420 (> 127.984).
        let orig_positions = [
            [4.123, 412.55, 8.234],
            [12.77, 428.31, 8.234],
            [4.123, 428.31, 16.45],
        ];
        let orig_detail_center = [8.0, 420.5, 12.0];
        let batch = SurfaceBatch {
            addr: ChunkAddr { cell, k: 0 },
            mesh: MeshBuffers {
                vertices: orig_positions
                    .map(|pos| SurfaceVertex {
                        pos,
                        face_ao: vearth_core::mesh::encode_surface_normal(
                            2 | (3 << 3) | (11 << 5),
                            [0.0, 1.0, 0.0],
                        ),
                        rgba: [180, 170, 160, TERRAIN_GEOMETRIC_NORMAL],
                    })
                    .to_vec(),
                indices: vec![0, 1, 2],
            },
            detail: Some(BuiltDetailBounds {
                center: orig_detail_center,
                radius_m: 12.0,
                min_screen_px: 48.0,
            }),
            shadow_omissions: Vec::new(),
        };
        let packed = pack_built_batch(cell, batch, 0.05);
        assert_ne!(packed.addr.k, 0);
        assert!(
            vearth_core::mesh::pack_surface_vertices(&packed.mesh.vertices).is_some(),
            "rebased built batch must pack cleanly into 12-byte PackedSurfaceVertex"
        );
        let frame_k = ChunkFrame::of(packed.addr);
        let step_m = frame0.grid_scale.max_element() / 64.0;
        for (orig, shifted) in orig_positions.iter().zip(&packed.mesh.vertices) {
            let p0 = frame0.local_to_ecef(glam::DVec3::from_array(orig.map(f64::from)));
            let pk = frame_k.local_to_ecef(glam::DVec3::from_array(shifted.pos.map(f64::from)));
            assert!(
                p0.distance(pk) <= step_m * 1.8,
                "rebased vertex shifted too far: {} m (step={step_m})",
                p0.distance(pk)
            );
        }
        let d0 = frame0.local_to_ecef(glam::DVec3::from_array(orig_detail_center.map(f64::from)));
        let dk = frame_k.local_to_ecef(glam::DVec3::from_array(
            packed.detail.unwrap().center.map(f64::from),
        ));
        assert!(
            d0.distance(dk) < 1e-4,
            "detail center ECEF drifted by {} m",
            d0.distance(dk)
        );
    }

    #[test]
    fn split_and_pack_keeps_dense_batches_u16_with_valid_shadow_omissions() {
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 18,
            i: 1 << 17,
            j: 1 << 17,
        };
        // 25_000 unique triangles = 75_000 unique vertices (> 60_000).
        let tris = 25_000usize;
        let mut vertices = Vec::with_capacity(tris * 3);
        let mut indices = Vec::with_capacity(tris * 3);
        let face_ao =
            vearth_core::mesh::encode_surface_normal(2 | (3 << 3) | (11 << 5), [0.0, 1.0, 0.0]);
        for t in 0..tris {
            let x = (t % 256) as f32 * 0.1;
            let z = (t / 256) as f32 * 0.1;
            let base = vertices.len() as u32;
            vertices.push(SurfaceVertex {
                pos: [x, 10.0, z],
                face_ao,
                rgba: [200, 190, 180, 255],
            });
            vertices.push(SurfaceVertex {
                pos: [x + 0.05, 10.0, z],
                face_ao,
                rgba: [200, 190, 180, 255],
            });
            vertices.push(SurfaceVertex {
                pos: [x, 10.0 + (t as f32) * 1e-4, z + 0.05],
                face_ao,
                rgba: [200, 190, 180, 255],
            });
            indices.extend([base, base + 1, base + 2]);
        }
        let batch = SurfaceBatch {
            addr: ChunkAddr { cell, k: 0 },
            mesh: MeshBuffers { vertices, indices },
            detail: None,
            shadow_omissions: vec![
                ShadowOmission {
                    first_index: 30,
                    index_count: 90,
                    max_deviation_m: 0.25,
                },
                ShadowOmission {
                    first_index: 59_994,
                    index_count: 18,
                    max_deviation_m: 0.5,
                },
            ],
        };
        let mut out = Vec::new();
        split_and_pack_built_batch(cell, batch, 0.05, &mut out);
        assert!(
            out.len() >= 2,
            "dense batch must split into u16 sub-batches"
        );
        let mut total_indices = 0usize;
        let mut total_omitted = 0usize;
        for sub in &out {
            assert!(sub.mesh.vertices.len() <= MAX_U16_BATCH_VERTICES);
            assert!(sub.validate_shadow_omissions());
            assert!(vearth_core::mesh::pack_surface_vertices(&sub.mesh.vertices).is_some());
            total_indices += sub.mesh.indices.len();
            total_omitted += sub
                .shadow_omissions
                .iter()
                .map(|s| s.index_count as usize)
                .sum::<usize>();
        }
        assert_eq!(total_indices, tris * 3);
        assert_eq!(total_omitted, 108);
    }

    #[test]
    fn skyscraper_450m_at_l19_packs_into_vertical_bands_without_cracks_or_offset() {
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 19,
            i: 1 << 18,
            j: 1 << 18,
        };
        let frame0 = ChunkFrame::of(ChunkAddr { cell, k: 0 });
        let sy = frame0.grid_scale.y;
        // 450 m tall skyscraper (~750 grid units at L19, well beyond the 256-unit 14-bit span),
        // built from 112 stories of 4 m each sharing horizontal seam edges between floors.
        let stories = 113usize;
        let story_h = (4.0 / sy) as f32;
        let face_ao =
            vearth_core::mesh::encode_surface_normal(0 | (3 << 3) | (11 << 5), [1.0, 0.0, 0.0]);
        let mut vertices = Vec::with_capacity((stories + 1) * 2);
        let mut indices = Vec::with_capacity(stories * 6);
        let base_y = 2.13_f32;
        for s in 0..=stories {
            // Deliberately include half-step tie values (x.0 + 0.5/64) to verify
            // crack-free quantization across adjacent k-bands.
            let y = base_y + s as f32 * story_h + if s % 7 == 0 { 0.5 / 64.0 } else { 0.0 };
            vertices.push(SurfaceVertex {
                pos: [6.125, y, 10.25],
                face_ao,
                rgba: [185, 195, 205, TERRAIN_GEOMETRIC_NORMAL],
            });
            vertices.push(SurfaceVertex {
                pos: [18.75, y, 10.25],
                face_ao,
                rgba: [185, 195, 205, TERRAIN_GEOMETRIC_NORMAL],
            });
        }
        for s in 0..stories {
            let b = (s * 2) as u32;
            indices.extend([b, b + 1, b + 3, b, b + 3, b + 2]);
        }
        let total_height_m = (stories as f64) * 4.0;
        assert!(total_height_m >= 450.0);

        let orig_vertices = vertices.clone();
        let orig_indices = indices.clone();
        let orig_detail_center = [12.0, base_y + (stories as f32 * 0.5) * story_h, 10.25];
        let batch = SurfaceBatch {
            addr: ChunkAddr { cell, k: 0 },
            mesh: MeshBuffers { vertices, indices },
            detail: Some(BuiltDetailBounds {
                center: orig_detail_center,
                radius_m: 230.0,
                min_screen_px: 12.0,
            }),
            shadow_omissions: vec![
                ShadowOmission {
                    first_index: 6,
                    index_count: 18,
                    max_deviation_m: 0.15,
                },
                ShadowOmission {
                    first_index: (stories as u32 / 2) * 6,
                    index_count: 24,
                    max_deviation_m: 0.30,
                },
            ],
        };

        let mut out = Vec::new();
        split_and_pack_built_batch(cell, batch, 0.085, &mut out);
        assert!(
            out.len() >= 3 && out.len() <= 5,
            "expected compact vertical band count for 450 m L19 tower, got {}",
            out.len()
        );

        let step_m = frame0.grid_scale.max_element() / 64.0;
        let mut total_indices = 0usize;
        let mut total_omitted = 0usize;
        let mut band_world_y_by_orig_key: std::collections::HashMap<(u32, u32), Vec<f64>> =
            std::collections::HashMap::new();

        for sub in &out {
            assert!(
                vearth_core::mesh::pack_surface_vertices(&sub.mesh.vertices).is_some(),
                "every skyscraper vertical band must pack into 12-byte PackedSurfaceVertex (k={})",
                sub.addr.k
            );
            assert!(sub.validate_shadow_omissions());
            let frame_k = ChunkFrame::of(sub.addr);
            let d0 =
                frame0.local_to_ecef(glam::DVec3::from_array(orig_detail_center.map(f64::from)));
            let dk = frame_k.local_to_ecef(glam::DVec3::from_array(
                sub.detail.unwrap().center.map(f64::from),
            ));
            assert!(
                d0.distance(dk) < 1e-4,
                "band detail center ECEF drifted by {} m",
                d0.distance(dk)
            );
            for v in &sub.mesh.vertices {
                let world_y_grid = f64::from(v.pos[1]) + f64::from(sub.addr.k * CHUNK_DIM as i32);
                band_world_y_by_orig_key
                    .entry((
                        v.pos[0].to_bits(),
                        (world_y_grid * 64.0).round() as i64 as u32,
                    ))
                    .or_default()
                    .push(world_y_grid);
            }
            total_indices += sub.mesh.indices.len();
            total_omitted += sub
                .shadow_omissions
                .iter()
                .map(|s| s.index_count as usize)
                .sum::<usize>();
        }
        assert_eq!(total_indices, orig_indices.len());
        assert_eq!(total_omitted, 42);

        // Verify every packed vertex decodes to its exact original ECEF position
        // within one 1/64-grid quantization step, and shared boundary vertices across
        // bands agree to bit-identical world heights (zero cracks).
        let orig_ecef: Vec<glam::DVec3> = orig_vertices
            .iter()
            .map(|v| frame0.local_to_ecef(glam::DVec3::from_array(v.pos.map(f64::from))))
            .collect();
        for sub in &out {
            let frame_k = ChunkFrame::of(sub.addr);
            let packed = vearth_core::mesh::pack_surface_vertices(&sub.mesh.vertices).unwrap();
            for pv in packed {
                let decoded = pv.to_full();
                let pk = frame_k.local_to_ecef(glam::DVec3::from_array(decoded.pos.map(f64::from)));
                let min_dist = orig_ecef
                    .iter()
                    .map(|&p0| p0.distance(pk))
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    min_dist <= step_m * 1.1,
                    "packed skyscraper vertex drifted {min_dist} m (step={step_m})"
                );
            }
        }
        for ys in band_world_y_by_orig_key.values() {
            let first = ys[0];
            for &y in ys {
                assert_eq!(
                    y, first,
                    "shared vertex across vertical bands must have bit-identical world y"
                );
            }
        }
    }

    #[test]
    fn mega_tall_triangle_falls_back_without_spilling_rest_of_skyscraper() {
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 19,
            i: 1 << 18,
            j: 1 << 18,
        };
        let face_ao =
            vearth_core::mesh::encode_surface_normal(0 | (3 << 3) | (11 << 5), [1.0, 0.0, 0.0]);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        // 20 normal triangles spanning 0..600 grid units.
        for i in 0..20 {
            let y0 = (i * 30) as f32;
            let y1 = y0 + 25.0;
            let base = vertices.len() as u32;
            vertices.push(SurfaceVertex {
                pos: [4.0, y0, 4.0],
                face_ao,
                rgba: [200, 200, 200, TERRAIN_GEOMETRIC_NORMAL],
            });
            vertices.push(SurfaceVertex {
                pos: [12.0, y0, 4.0],
                face_ao,
                rgba: [200, 200, 200, TERRAIN_GEOMETRIC_NORMAL],
            });
            vertices.push(SurfaceVertex {
                pos: [4.0, y1, 4.0],
                face_ao,
                rgba: [200, 200, 200, TERRAIN_GEOMETRIC_NORMAL],
            });
            indices.extend([base, base + 1, base + 2]);
        }
        // 1 mega-tall triangle spanning 0..500 grid units (> 256 grid units).
        let mega_base = vertices.len() as u32;
        vertices.push(SurfaceVertex {
            pos: [20.0, 0.0, 4.0],
            face_ao,
            rgba: [200, 200, 200, TERRAIN_GEOMETRIC_NORMAL],
        });
        vertices.push(SurfaceVertex {
            pos: [24.0, 0.0, 4.0],
            face_ao,
            rgba: [200, 200, 200, TERRAIN_GEOMETRIC_NORMAL],
        });
        vertices.push(SurfaceVertex {
            pos: [20.0, 500.0, 4.0],
            face_ao,
            rgba: [200, 200, 200, TERRAIN_GEOMETRIC_NORMAL],
        });
        indices.extend([mega_base, mega_base + 1, mega_base + 2]);

        let batch = SurfaceBatch {
            addr: ChunkAddr { cell, k: 0 },
            mesh: MeshBuffers { vertices, indices },
            detail: None,
            shadow_omissions: Vec::new(),
        };
        let mut out = Vec::new();
        split_and_pack_built_batch(cell, batch, 0.085, &mut out);

        let mut packed_tris = 0usize;
        let mut unpacked_tris = 0usize;
        for sub in &out {
            let tris = sub.mesh.indices.len() / 3;
            if vearth_core::mesh::pack_surface_vertices(&sub.mesh.vertices).is_some() {
                packed_tris += tris;
            } else {
                unpacked_tris += tris;
            }
        }
        assert_eq!(packed_tris, 20);
        assert_eq!(unpacked_tris, 1);
    }

    #[test]
    fn coarse_l15_l16_buildings_pack_while_thin_road_ribbons_stay_unpacked() {
        let face_ao =
            vearth_core::mesh::encode_surface_normal(2 | (3 << 3) | (11 << 5), [0.0, 1.0, 0.0]);
        for level in [11u8, 12, 13, 14, 15, 16] {
            let cell = CellId {
                face: vearth_core::cubesphere::Face(0),
                level,
                i: 1 << (level - 1),
                j: 1 << (level - 1),
            };
            let make_batch = || SurfaceBatch {
                addr: ChunkAddr { cell, k: 0 },
                mesh: MeshBuffers {
                    vertices: vec![
                        SurfaceVertex {
                            pos: [1.111, 2.222, 3.333],
                            face_ao,
                            rgba: [190, 180, 170, TERRAIN_GEOMETRIC_NORMAL],
                        },
                        SurfaceVertex {
                            pos: [5.555, 2.222, 3.333],
                            face_ao,
                            rgba: [190, 180, 170, TERRAIN_GEOMETRIC_NORMAL],
                        },
                        SurfaceVertex {
                            pos: [1.111, 6.666, 7.777],
                            face_ao,
                            rgba: [190, 180, 170, TERRAIN_GEOMETRIC_NORMAL],
                        },
                    ],
                    indices: vec![0, 1, 2],
                },
                detail: None,
                shadow_omissions: Vec::new(),
            };
            let mut building_out = Vec::new();
            split_and_pack_built_batch(cell, make_batch(), 0.085, &mut building_out);
            assert_eq!(building_out.len(), 1);
            assert!(
                vearth_core::mesh::pack_surface_vertices(&building_out[0].mesh.vertices).is_some(),
                "L{level} buildings must pack into 12-byte PackedSurfaceVertex"
            );

            let mut road_out = Vec::new();
            split_and_pack_built_batch(cell, make_batch(), 0.045, &mut road_out);
            assert_eq!(road_out.len(), 1);
            assert!(
                vearth_core::mesh::pack_surface_vertices(&road_out[0].mesh.vertices).is_none(),
                "L{level} thin road ribbons must preserve full float clearance"
            );
        }
        assert_eq!(bridge_budget_bytes(11), 384 * 1024);
        assert_eq!(bridge_budget_bytes(12), 384 * 1024);
        assert_eq!(bridge_budget_bytes(13), 768 * 1024);
        assert_eq!(bridge_budget_bytes(14), 768 * 1024);
        assert_eq!(bridge_budget_bytes(15), BRIDGE_BASE_BUDGET_BYTES);
        assert_eq!(building_budget_bytes(11), 512 * 1024);
        assert_eq!(building_budget_bytes(14), 1536 * 1024);
        assert_eq!(building_budget_bytes(15), BUILDING_BASE_BUDGET_BYTES);
    }
}

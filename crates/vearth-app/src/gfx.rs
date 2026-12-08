//! wgpu renderer: pipeline setup, per-chunk GPU residency, frame encoding.
//!
//! Chunk model matrices are f64 in ECEF. Each frame rebases them against the
//! camera position in f64 before conversion to f32, preserving precision in
//! nearby vertex math.
//! Depth is reversed-Z with an infinite far plane.
//!
//! `Renderer` is presentation-agnostic (also used by the headless screenshot
//! mode); `Gfx` adds the window surface.

use crate::prepared_render::{
    MAX_RENDER_INDEX_RANGES, PackedRenderCell, PreparedRenderCell, RenderIndexRange,
    TerrainIndexFormat, TerrainIndices, TerrainVertexFormat, TerrainVertices,
};
use crate::rollout::{FinalPipelinePolicy, GpuCapabilities, TerrainSubmission};
use crate::settings::ShadowPreference;
use crate::sky::SkyVisibility;
use crate::solar::{Lighting, greenwich_sidereal_time};
use crate::streaming::ResidentId;
use crate::telemetry::MaterialIndexCounts;
use crate::weather::WeatherRenderState;
use glam::{DMat3, DMat4, DVec3, DVec4, Mat4};
use hw_skymodel::rgb::{SkyParams, SkyState};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;
use vearth_core::cell::{CellId, ChunkAddr};
use vearth_core::frame::ChunkFrame;
use vearth_core::mesh::{PackedSurfaceVertex, SurfaceVertex};
use vearth_data::climate::ClimateAtlas;
use vearth_gen::flora::{
    CROP_CLOSE_END_M, CROP_COARSE_END_M, CROP_DISTANT_END_M, CROP_MIDDLE_END_M, FloraCell,
    flora_row_gpu_data,
};
#[cfg(test)]
use vearth_gen::flora::{crop_row_cell_phases, crop_row_spacing_m};
use vearth_gen::tier0::{NEAR_TREE_VOXEL_M, TreeInstance, near_tree_color_scale};
use vearth_gen::vegetation::TreeProfileId;
use vearth_platform::time::Instant;
use wgpu::util::DeviceExt;

/// Sole render resolution of the engine (1080p).
pub const ENGINE_RENDER_WIDTH: u32 = 1920;
pub const ENGINE_RENDER_HEIGHT: u32 = 1080;

mod shadow_receiver {
    use super::{SUN_SHADOW_RESOLUTION, SunShadowCascade};
    use glam::{DMat4, DVec2, DVec3};

    const GUARD_FRACTION: f64 = 0.04;

    #[derive(Clone, Copy, Debug, Default)]
    struct Plane {
        inward: DVec3,
        offset: f64,
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) struct ReceiverSupport {
        origin: DVec3,
        planes: [Plane; 5],
        len: usize,
    }

    fn receiver_points(
        camera: DVec3,
        view_rot: DMat4,
        fov_y: f64,
        aspect: f64,
        far_m: f64,
    ) -> Option<[DVec3; 5]> {
        if !camera.is_finite()
            || !view_rot.is_finite()
            || !fov_y.is_finite()
            || !(0.0..std::f64::consts::PI).contains(&fov_y)
            || !aspect.is_finite()
            || aspect <= 0.0
            || !far_m.is_finite()
            || far_m <= 0.0
        {
            return None;
        }
        let camera_to_world = view_rot.inverse();
        let h = far_m * (fov_y * 0.5).tan();
        // Cascade selection uses radial distance. A cone truncated at camera
        // depth far_m contains that radial domain, including corner pixels near
        // the near/far blend. The inner radial exclusion is deliberately ignored.
        let points = [
            DVec3::ZERO,
            DVec3::new(-h * aspect, -h, -far_m),
            DVec3::new(h * aspect, -h, -far_m),
            DVec3::new(-h * aspect, h, -far_m),
            DVec3::new(h * aspect, h, -far_m),
        ]
        .map(|point| camera + camera_to_world.transform_vector3(point));
        points
            .iter()
            .all(|point| point.is_finite())
            .then_some(points)
    }

    fn filter_margin(cascade: &SunShadowCascade, points: &[DVec3; 5]) -> f64 {
        let magnitude = points
            .iter()
            .map(|point| (*point - cascade.center_ecef).abs().element_sum())
            .fold(cascade.radius_m, f64::max);
        // Two texels cover the square 2x2 comparison-filter footprint in every
        // hull-plane direction. Reserve f32 model/projection rounding separately.
        4.0 * cascade.radius_m / f64::from(SUN_SHADOW_RESOLUTION)
            + magnitude * f64::from(f32::EPSILON) * 16.0
            + 1.0e-6
    }

    impl ReceiverSupport {
        pub(super) fn build(
            cascade: &SunShadowCascade,
            camera: DVec3,
            view_rot: DMat4,
            fov_y: f64,
            aspect: f64,
        ) -> Option<Self> {
            Self::with_guard(cascade, camera, view_rot, fov_y, aspect, GUARD_FRACTION)
        }

        fn with_guard(
            cascade: &SunShadowCascade,
            camera: DVec3,
            view_rot: DMat4,
            fov_y: f64,
            aspect: f64,
            guard_fraction: f64,
        ) -> Option<Self> {
            let points = receiver_points(camera, view_rot, fov_y, aspect, cascade.split_far_m)?;
            if !cascade.center_ecef.is_finite()
                || !cascade.right.is_finite()
                || !cascade.up.is_finite()
                || !cascade.radius_m.is_finite()
                || cascade.radius_m <= 0.0
            {
                return None;
            }
            let mut projected = points.map(|point| {
                let relative = point - cascade.center_ecef;
                DVec2::new(cascade.right.dot(relative), cascade.up.dot(relative))
            });
            projected.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
            let mut hull = [DVec2::ZERO; 10];
            let mut len = 0;
            for point in projected {
                while len >= 2
                    && (hull[len - 1] - hull[len - 2]).perp_dot(point - hull[len - 1]) <= 0.0
                {
                    len -= 1;
                }
                hull[len] = point;
                len += 1;
            }
            let lower = len;
            for &point in projected[..4].iter().rev() {
                while len > lower
                    && (hull[len - 1] - hull[len - 2]).perp_dot(point - hull[len - 1]) <= 0.0
                {
                    len -= 1;
                }
                hull[len] = point;
                len += 1;
            }
            len = len.checked_sub(1)?;
            if !(3..=5).contains(&len) {
                return None;
            }
            let margin = filter_margin(cascade, &points) + cascade.radius_m * guard_fraction;
            let mut support = Self {
                origin: cascade.center_ecef,
                planes: [Plane::default(); 5],
                len,
            };
            for i in 0..len {
                let edge = hull[(i + 1) % len] - hull[i];
                let length = edge.length();
                if !length.is_finite() || length <= 1.0e-9 {
                    return None;
                }
                let inward = DVec2::new(-edge.y, edge.x) / length;
                support.planes[i] = Plane {
                    inward: cascade.right * inward.x + cascade.up * inward.y,
                    offset: -inward.dot(hull[i]) + margin,
                };
            }
            Some(support)
        }

        pub(super) fn intersects(
            &self,
            center: DVec3,
            mut bound_support: impl FnMut(DVec3) -> f64,
        ) -> bool {
            self.planes[..self.len].iter().all(|plane| {
                plane.inward.dot(center - self.origin) + plane.offset + bound_support(plane.inward)
                    >= 0.0
            })
        }

        pub(super) fn covers(
            &self,
            rendered: &SunShadowCascade,
            camera: DVec3,
            view_rot: DMat4,
            fov_y: f64,
            aspect: f64,
        ) -> bool {
            let Some(points) =
                receiver_points(camera, view_rot, fov_y, aspect, rendered.split_far_m)
            else {
                return false;
            };
            let margin = filter_margin(rendered, &points);
            self.planes[..self.len].iter().all(|plane| {
                points
                    .iter()
                    .all(|point| plane.inward.dot(*point - self.origin) + plane.offset >= margin)
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn cascade() -> SunShadowCascade {
            SunShadowCascade {
                light_view_proj: DMat4::IDENTITY,
                center_ecef: DVec3::ZERO,
                right: DVec3::X,
                up: DVec3::Y,
                forward: DVec3::Z,
                radius_m: 20.0,
                depth_extent_m: 1000.0,
                split_far_m: 10.0,
            }
        }

        #[test]
        fn receiver_extrusion_retains_upstream_offscreen_casters_and_rejects_side_geometry() {
            let c = SunShadowCascade {
                right: DVec3::Z,
                up: DVec3::Y,
                forward: -DVec3::X,
                ..cascade()
            };
            let support =
                ReceiverSupport::build(&c, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0).unwrap();
            // The sun is along +X. These casters are outside the camera cone but
            // share light XY with the visible receiver at (0, 0, -5).
            assert!(support.intersects(DVec3::new(500.0, 0.0, -5.0), |_| 0.0));
            assert!(support.intersects(DVec3::new(900.0, 0.0, -5.0), |_| 0.0));
            assert!(!support.intersects(DVec3::new(500.0, 0.0, -20.0), |_| 0.0));
            assert!(support.intersects(DVec3::new(500.0, 0.0, -20.0), |_| 10.0));
        }

        #[test]
        fn receiver_filter_margin_retains_neighboring_pcf_texels() {
            let c = cascade();
            let support =
                ReceiverSupport::with_guard(&c, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0, 0.0)
                    .unwrap();
            let points =
                receiver_points(DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0, c.split_far_m).unwrap();
            let edge = c.split_far_m * 0.5_f64.tan();
            let margin = filter_margin(&c, &points);
            assert!(support.intersects(DVec3::new(edge + margin * 0.99, 0.0, -100.0), |_| 0.0));
            assert!(!support.intersects(DVec3::new(edge + margin + 0.001, 0.0, -100.0), |_| 0.0));
        }

        #[test]
        fn escaped_receiver_support_overrides_ineligible_cadence_slot() {
            let c = cascade();
            let support =
                ReceiverSupport::build(&c, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0).unwrap();
            let rendered = [Some(c); 2];
            let supports = [Some(support); 2];
            let scheduled =
                super::super::select_sun_shadow_updates(&rendered, &[c; 2], 0, true, 1, false);
            assert_eq!(scheduled, 0);
            let escaped = super::super::sun_shadow_receiver_refresh_mask(
                &rendered,
                &supports,
                DVec3::X * 2.0,
                DMat4::IDENTITY,
                1.0,
                1.0,
            );
            assert_eq!(scheduled | escaped, 3);
            let covered = super::super::sun_shadow_receiver_refresh_mask(
                &rendered,
                &supports,
                DVec3::ZERO,
                DMat4::IDENTITY,
                1.0,
                1.0,
            );
            assert_eq!(scheduled | covered, 0);
            assert_eq!(
                super::super::sun_shadow_receiver_refresh_mask(
                    &rendered,
                    &[None; 2],
                    DVec3::X * 2.0,
                    DMat4::IDENTITY,
                    1.0,
                    1.0,
                ),
                0
            );
        }

        #[test]
        fn receiver_support_reuses_subsets_and_forces_refresh_after_turn_or_translation() {
            let c = cascade();
            let support =
                ReceiverSupport::build(&c, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0).unwrap();
            assert!(support.covers(&c, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0));
            assert!(support.covers(&c, DVec3::ZERO, DMat4::IDENTITY, 0.6, 1.0));
            assert!(support.covers(&c, DVec3::X * 0.2, DMat4::IDENTITY, 1.0, 1.0));
            assert!(!support.covers(&c, DVec3::X * 2.0, DMat4::IDENTITY, 1.0, 1.0));
            assert!(!support.covers(
                &c,
                DVec3::ZERO,
                DMat4::from_rotation_y(std::f64::consts::FRAC_PI_2),
                1.0,
                1.0
            ));
        }
    }
}

use shadow_receiver::ReceiverSupport;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Ordinary terrain/player draws need only their model, normal frame and fade.
const TERRAIN_U_SIZE: u64 = 128;
/// Rare mixed chunks add one alternate calibration-landmark model.
const LANDMARK_U_SIZE: u64 = 192;
/// Night-light cells add four spatial fade rows to the ordinary transform.
const LIGHT_U_SIZE: u64 = 192;
/// Tree instances retain their exact model and normal frame, while omitting
/// terrain/light-only fields from `ChunkU`.
const TREE_U_SIZE: u64 = 128;
const FLORA_INSTANCE_SIZE: u64 = 192;
const FLORA_GROUND_OFFSET_BITS: usize = 13;
const FLORA_GROUND_OFFSET_MASK: u32 = (1 << FLORA_GROUND_OFFSET_BITS) - 1;
const MAX_DRAWS: usize = 16 * 1024;
// Contiguous surviving ranges coalesce. Alternating visible/hidden ranges
// maximize commands, at ceil(range_count / 2); an unpartitioned parent uses one.
const MAX_COMMANDS_PER_PARENT: usize = MAX_RENDER_INDEX_RANGES.div_ceil(2);
const MAX_WORLD_COMMANDS: usize = MAX_DRAWS * MAX_COMMANDS_PER_PARENT;
const MAX_LIGHT_DRAWS: usize = MAX_DRAWS;
const MAX_TREE_DRAWS: usize = 8192;
const SUN_SHADOW_CASCADES: usize = 2;
const SUN_SHADOW_RESOLUTION: u32 = 1536;
const SUN_SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Keep the light-space snapping origin regional. A rotating directional-light
/// basis applied to absolute ECEF coordinates would otherwise turn the Earth's
/// radius into metres of snap-phase motion per rendered frame at 1x time.
/// A cached map cannot represent motion below a fraction of one shadow texel.
/// Refresh after a quarter-texel projected change so the existing 2x2 PCF
/// footprint advances in bounded sub-filter steps rather than frame cadence.
const SUN_SHADOW_PROJECTION_UPDATE_TEXELS: f64 = 0.25;
/// Representable depth-change cadence hysteresis for shadow-cascade refresh.
const SUN_SHADOW_DEPTH_UPDATE_UNITS: f64 = 0.5;
const SUN_SHADOW_DEPTH_LEVELS: f64 = u16::MAX as f64;
const SUN_SHADOW_TEXEL_BYTES: u64 = 4;
const SUN_SHADOW_WORKING_SET_BYTES: u64 = SUN_SHADOW_RESOLUTION as u64
    * SUN_SHADOW_RESOLUTION as u64
    * SUN_SHADOW_CASCADES as u64
    * SUN_SHADOW_TEXEL_BYTES;
const MAX_SHADOW_CHUNKS: usize = MAX_DRAWS;
const MAX_SHADOW_MODELS: usize = MAX_SHADOW_CHUNKS + 1;
const MAX_SHADOW_COMMANDS: usize =
    MAX_SHADOW_CHUNKS * SUN_SHADOW_CASCADES * MAX_COMMANDS_PER_PARENT;
/// Flora submission limits. The upload buffer is exactly this byte budget, so
/// record or instance-count growth cannot silently exceed it.
pub const MAX_FLORA_DRAWS: usize = 12;
pub const MAX_FLORA_GLYPHS: u32 = 100_000;
pub const MAX_FLORA_TRIANGLES: u64 = 1_500_000;
pub const MAX_FLORA_UPLOAD_BYTES: usize = 128 * 1024;
const MAX_FLORA_INSTANCES: usize = MAX_FLORA_UPLOAD_BYTES / FLORA_INSTANCE_SIZE as usize;
const FLORA_VERTICES_PER_BOX: u32 = 24;
const FLORA_INDICES_PER_BOX: u32 = 36;
// Overview canopy patches must align with every descriptor ground plane.
const CROP_DISTANT_GRID_EDGE: u32 = vearth_gen::flora::FLORA_GROUND_EDGE as u32 - 1;
/// The densest close flora draw emits 512 procedural candidates per cell.
/// Both static index-buffer regions use the same capacity, allowing LODs to
/// move between single and compound glyphs without changing buffer layout.
const MAX_FLORA_CANDIDATES_PER_INSTANCE: u32 = 512;
const FLORA_SINGLE_INDEX_COUNT: u32 = MAX_FLORA_CANDIDATES_PER_INSTANCE * FLORA_INDICES_PER_BOX;
const FLORA_COMPOUND_INDEX_OFFSET: u32 = FLORA_SINGLE_INDEX_COUNT;
const FLORA_COMPOUND_INDEX_COUNT: u32 = FLORA_SINGLE_INDEX_COUNT * 2;
/// For tiny stands, preserving strict front-to-back order costs less than
/// constructing instance batches and avoids a possible small-scene regression.
const TREE_INSTANCE_BATCH_THRESHOLD: usize = 16;
/// Coarse front-to-back bands retain most early-Z benefit while allowing all
/// instances of one species in a band to share a draw call.
const TREE_DISTANCE_BIN_M: f64 = 40.0;
const ARENA_VERTEX_PAGE_BYTES: u64 = 16 * 1024 * 1024;
const ARENA_INDEX_PAGE_BYTES: u64 = 8 * 1024 * 1024;
const LIGHT_ARENA_PAGE_BYTES: u64 = 4 * 1024 * 1024;
/// Streaming admits at most 4 MiB per frame. One quarter of that total keeps
/// the belt's reusable chunks large enough for normal mesh writes without
/// retaining a whole frame's peak allocation in every chunk.
const STAGING_BELT_CHUNK_BYTES: u64 = 1024 * 1024;
/// Fine tree meshes fade in as the farthest tree in a cell moves through this
/// band. A cell-wide blend is required because its fallback trees are baked
/// into one terrain mesh and cannot be hidden independently.
const NEAR_TREE_FADE_INNER_M: f64 = 280.0;
const NEAR_TREE_FADE_OUTER_M: f64 = 360.0;
/// 8-view GPU tree impostors replace chunk-baked LOD 2 tree blobs from the
/// 3D near-tree transition band all the way out across distant mountainsides.
const IMPOSTOR_TREE_INNER_M: f64 = 3_800.0;
const IMPOSTOR_TREE_OUTER_M: f64 = 4_600.0;
const IMPOSTOR_MIN_SCREEN_PX: f64 = 2.0;
const AURORA_SEGMENTS: u32 = 2048;
const AURORA_CURTAINS: u32 = 20;
const GPU_TIMING_PAIR_COUNT: usize = 17;
const GPU_QUERY_COUNT: u32 = (GPU_TIMING_PAIR_COUNT * 2) as u32;
const GPU_QUERY_BYTES: u64 = GPU_QUERY_COUNT as u64 * wgpu::QUERY_SIZE as u64;
const GPU_TIMING_RING_SIZE: usize = 3;
const ATMO_LUT_WIDTH: u32 = 256;
const ATMO_LUT_HEIGHT: u32 = 64;
/// Tiled 64³ RGBA8 shape volume, with filtered mips for distant cloud columns.
const CLOUD_SHAPE_SIZE: u32 = 64;
const CLOUD_SHAPE_MIP_LEVELS: u32 = CLOUD_SHAPE_SIZE.ilog2() + 1;
/// `queue.write_texture` rows are padded to the portable copy alignment even
/// though lower quality volume sizes may have shorter useful rows.
const CLOUD_SHAPE_BYTES_PER_ROW: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
const CLOUD_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const CLOUD_META_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const CLOUD_HISTORY_BUFFERS: u64 = 2;
const CLOUD_INTERLEAVE_SIZE: u32 = 4;
/// The application clock is deliberately allowed to run at 600x. A normal
/// frame can therefore advance weather by ten simulated seconds, and a frame
/// at the application's 100 ms delta cap advances it by sixty. Treat those as
/// continuous evolution; explicit time jumps such as the UI's +/-1 hour
/// controls still invalidate history.
const CLOUD_HISTORY_MAX_WEATHER_STEP_SECONDS: f32 = 90.0;
const PRECIPITATION_INSTANCES: u32 = 6_144;
const CLOUD_COLOR_BYTES_PER_PIXEL: u64 = 8;
const CLOUD_META_BYTES_PER_PIXEL: u64 = 8;
const COLOR_GRADE_LUT_SIZE: u32 = 32;
/// Static screenshots warm each pixel through eight history updates. At one
/// 4×4 update phase per presented frame, eight complete cycles require 128
/// frames.
pub const CLOUD_HISTORY_WARMUP_FRAMES: usize = 128;

const TIMING_IDLE: u8 = 0;
const TIMING_PENDING: u8 = 1;
const TIMING_READY: u8 = 2;
const TIMING_FAILED: u8 = 3;

const SHADOW_PAIR: usize = 0;
const SHADOW_BEGIN_QUERY: u32 = (SHADOW_PAIR * 2) as u32;
const SHADOW_END_QUERY: u32 = SHADOW_BEGIN_QUERY + 1;
const PLANAR_REFL_PAIR: usize = 1;
const PLANAR_REFL_BEGIN_QUERY: u32 = (PLANAR_REFL_PAIR * 2) as u32;
const PLANAR_REFL_END_QUERY: u32 = PLANAR_REFL_BEGIN_QUERY + 1;
const WORLD_PAIR: usize = 2;
const WORLD_BEGIN_QUERY: u32 = (WORLD_PAIR * 2) as u32;
const WORLD_END_QUERY: u32 = WORLD_BEGIN_QUERY + 1;
const ATMOSPHERE_PAIR: usize = 3;
const ATMOSPHERE_BEGIN_QUERY: u32 = (ATMOSPHERE_PAIR * 2) as u32;
const ATMOSPHERE_END_QUERY: u32 = ATMOSPHERE_BEGIN_QUERY + 1;
const GTAO_PAIR: usize = 4;
const GTAO_BEGIN_QUERY: u32 = (GTAO_PAIR * 2) as u32;
const GTAO_END_QUERY: u32 = GTAO_BEGIN_QUERY + 1;
const WATER_PREP_PAIR: usize = 5;
const WATER_PREP_BEGIN_QUERY: u32 = (WATER_PREP_PAIR * 2) as u32;
const WATER_PREP_END_QUERY: u32 = WATER_PREP_BEGIN_QUERY + 1;
const CLOUD_MARCH_PAIR: usize = 6;
const CLOUD_MARCH_BEGIN_QUERY: u32 = (CLOUD_MARCH_PAIR * 2) as u32;
const CLOUD_MARCH_END_QUERY: u32 = CLOUD_MARCH_BEGIN_QUERY + 1;
const WATER_PAIR: usize = 7;
const WATER_BEGIN_QUERY: u32 = (WATER_PAIR * 2) as u32;
const WATER_END_QUERY: u32 = WATER_BEGIN_QUERY + 1;
const WATERFALL_PAIR: usize = 8;
const WATERFALL_BEGIN_QUERY: u32 = (WATERFALL_PAIR * 2) as u32;
const WATERFALL_END_QUERY: u32 = WATERFALL_BEGIN_QUERY + 1;
const CLOUD_COMPOSITE_PAIR: usize = 9;
const CLOUD_COMPOSITE_BEGIN_QUERY: u32 = (CLOUD_COMPOSITE_PAIR * 2) as u32;
const CLOUD_COMPOSITE_END_QUERY: u32 = CLOUD_COMPOSITE_BEGIN_QUERY + 1;
const PRECIPITATION_PAIR: usize = 10;
const PRECIPITATION_BEGIN_QUERY: u32 = (PRECIPITATION_PAIR * 2) as u32;
const PRECIPITATION_END_QUERY: u32 = PRECIPITATION_BEGIN_QUERY + 1;
const VOLUMETRIC_PAIR: usize = 11;
const VOLUMETRIC_BEGIN_QUERY: u32 = (VOLUMETRIC_PAIR * 2) as u32;
const VOLUMETRIC_END_QUERY: u32 = VOLUMETRIC_BEGIN_QUERY + 1;
const TAA_PAIR: usize = 12;
const TAA_BEGIN_QUERY: u32 = (TAA_PAIR * 2) as u32;
const TAA_END_QUERY: u32 = TAA_BEGIN_QUERY + 1;
const BLOOM_PAIR: usize = 13;
const BLOOM_BEGIN_QUERY: u32 = (BLOOM_PAIR * 2) as u32;
const BLOOM_END_QUERY: u32 = BLOOM_BEGIN_QUERY + 1;
const TONEMAP_PAIR: usize = 14;
const TONEMAP_BEGIN_QUERY: u32 = (TONEMAP_PAIR * 2) as u32;
const TONEMAP_END_QUERY: u32 = TONEMAP_BEGIN_QUERY + 1;
const SKY_ENV_PAIR: usize = 15;
const SKY_ENV_BEGIN_QUERY: u32 = (SKY_ENV_PAIR * 2) as u32;
const SKY_ENV_END_QUERY: u32 = SKY_ENV_BEGIN_QUERY + 1;
const DEPTH_RESOLVE_PAIR: usize = 16;
const DEPTH_RESOLVE_BEGIN_QUERY: u32 = (DEPTH_RESOLVE_PAIR * 2) as u32;
const DEPTH_RESOLVE_END_QUERY: u32 = DEPTH_RESOLVE_BEGIN_QUERY + 1;

/// Compact clear-sky lookup prepared once at startup. This is intentionally
/// smooth and bounded: solar discs, halos and twilight colours are not encoded
/// as screen-space shapes.
fn build_atmosphere_lut() -> Vec<u8> {
    let mut pixels = vec![0u8; (ATMO_LUT_WIDTH * ATMO_LUT_HEIGHT * 4) as usize];
    for y in 0..ATMO_LUT_HEIGHT {
        let optical = (y as f32 + 0.5) / ATMO_LUT_HEIGHT as f32;
        for x in 0..ATMO_LUT_WIDTH {
            let sun = (x as f32 + 0.5) / ATMO_LUT_WIDTH as f32;
            let transmittance = (-optical * (1.4 + 2.4 * (1.0 - sun))).exp();
            let scatter = 1.0 - (-optical * 3.2).exp();
            let warm = scatter * (1.0 - sun).powf(1.6);
            let multiple = scatter * (0.18 + 0.34 * optical) * (0.35 + 0.65 * sun);
            let base = ((y * ATMO_LUT_WIDTH + x) * 4) as usize;
            for (channel, value) in [transmittance, scatter, warm, multiple]
                .into_iter()
                .enumerate()
            {
                pixels[base + channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    pixels
}

fn cloud_noise_hash(mut value: u32) -> f32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    (value & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

fn cloud_lattice_hash(x: i32, y: i32, z: i32, salt: u32) -> f32 {
    let value = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ salt.wrapping_mul(0x9e37_79b9);
    cloud_noise_hash(value)
}

fn cloud_wrap_cell(value: i32, cells: i32) -> i32 {
    value.rem_euclid(cells)
}

fn cloud_value_noise_tiled(point: [f32; 3], cells: i32) -> f32 {
    let scaled = [
        point[0] * cells as f32,
        point[1] * cells as f32,
        point[2] * cells as f32,
    ];
    let base = [
        scaled[0].floor() as i32,
        scaled[1].floor() as i32,
        scaled[2].floor() as i32,
    ];
    let local = [
        scaled[0] - base[0] as f32,
        scaled[1] - base[1] as f32,
        scaled[2] - base[2] as f32,
    ];
    let blend = local.map(|value| value * value * (3.0 - 2.0 * value));
    let sample = |dx: i32, dy: i32, dz: i32| {
        cloud_lattice_hash(
            cloud_wrap_cell(base[0] + dx, cells),
            cloud_wrap_cell(base[1] + dy, cells),
            cloud_wrap_cell(base[2] + dz, cells),
            0,
        )
    };
    let lerp = |a: f32, b: f32, amount: f32| a + (b - a) * amount;
    let z0 = lerp(
        lerp(sample(0, 0, 0), sample(1, 0, 0), blend[0]),
        lerp(sample(0, 1, 0), sample(1, 1, 0), blend[0]),
        blend[1],
    );
    let z1 = lerp(
        lerp(sample(0, 0, 1), sample(1, 0, 1), blend[0]),
        lerp(sample(0, 1, 1), sample(1, 1, 1), blend[0]),
        blend[1],
    );
    lerp(z0, z1, blend[2])
}

#[cfg(test)]
fn cloud_worley_f1_tiled(point: [f32; 3], cells: i32) -> f32 {
    let scaled = [
        point[0] * cells as f32,
        point[1] * cells as f32,
        point[2] * cells as f32,
    ];
    let base = [
        scaled[0].floor() as i32,
        scaled[1].floor() as i32,
        scaled[2].floor() as i32,
    ];
    let local = [
        scaled[0] - base[0] as f32,
        scaled[1] - base[1] as f32,
        scaled[2] - base[2] as f32,
    ];
    let mut nearest_squared = f32::INFINITY;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let cell = [
                    cloud_wrap_cell(base[0] + dx, cells),
                    cloud_wrap_cell(base[1] + dy, cells),
                    cloud_wrap_cell(base[2] + dz, cells),
                ];
                let feature = [
                    dx as f32 + cloud_lattice_hash(cell[0], cell[1], cell[2], 1),
                    dy as f32 + cloud_lattice_hash(cell[0], cell[1], cell[2], 2),
                    dz as f32 + cloud_lattice_hash(cell[0], cell[1], cell[2], 3),
                ];
                let delta = [
                    feature[0] - local[0],
                    feature[1] - local[1],
                    feature[2] - local[2],
                ];
                nearest_squared = nearest_squared
                    .min(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
            }
        }
    }
    nearest_squared.sqrt().clamp(0.0, 1.0)
}

struct CloudWorleyLattice {
    cells: usize,
    features: Vec<[f32; 3]>,
}

impl CloudWorleyLattice {
    fn new(cells: usize) -> Self {
        // The halo keeps periodic addressing outside the per-voxel search.
        // Feature offsets stay cell-local to preserve f32 rounding exactly.
        let side = cells + 2;
        let mut features = Vec::with_capacity(side.pow(3));
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let [x, y, z] =
                        [x, y, z].map(|axis| cloud_wrap_cell(axis as i32 - 1, cells as i32));
                    features.push([1, 2, 3].map(|salt| cloud_lattice_hash(x, y, z, salt)));
                }
            }
        }
        Self { cells, features }
    }

    fn sample(&self, point: [f32; 3]) -> f32 {
        let scaled = point.map(|axis| axis * self.cells as f32);
        let base = scaled.map(|axis| axis.floor() as usize);
        let local = std::array::from_fn::<_, 3, _>(|axis| scaled[axis] - base[axis] as f32);
        let side = self.cells + 2;
        let mut nearest_squared = f32::INFINITY;
        for z in 0..3 {
            for y in 0..3 {
                let start = ((base[2] + z) * side + base[1] + y) * side + base[0];
                for (x, feature) in self.features[start..start + 3].iter().enumerate() {
                    let delta = [
                        (x as i32 - 1) as f32 + feature[0] - local[0],
                        (y as i32 - 1) as f32 + feature[1] - local[1],
                        (z as i32 - 1) as f32 + feature[2] - local[2],
                    ];
                    nearest_squared = nearest_squared
                        .min(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
                }
            }
        }
        nearest_squared.sqrt().clamp(0.0, 1.0)
    }
}

/// Deterministic, licence-independent approximation of the common
/// Perlin/Worley cloud volume layout. At the body tiling, R is the broad
/// hybrid mass and G the inverse-Worley billow field that sets cell crowns.
/// B is a smooth value-noise field the shaders read from a coarse mip at a
/// much broader tiling to cluster cells. A is an inverse-Worley fbm sampled
/// at a much finer edge-detail tiling, so its octaves use lattices unrelated
/// to the body's. Every octave wraps, so trilinear
/// sampling cannot expose a seam as wind advects the volume.
fn build_cloud_shape_volume() -> Vec<u8> {
    let lattices = [4, 8, 16].map(CloudWorleyLattice::new);
    let detail_lattices = [5, 10, 20].map(CloudWorleyLattice::new);
    let slice_stride = (CLOUD_SHAPE_BYTES_PER_ROW * CLOUD_SHAPE_SIZE) as usize;
    let mut pixels = vec![0u8; slice_stride * CLOUD_SHAPE_SIZE as usize];
    for z in 0..CLOUD_SHAPE_SIZE {
        for y in 0..CLOUD_SHAPE_SIZE {
            for x in 0..CLOUD_SHAPE_SIZE {
                let point = [
                    (x as f32 + 0.5) / CLOUD_SHAPE_SIZE as f32,
                    (y as f32 + 0.5) / CLOUD_SHAPE_SIZE as f32,
                    (z as f32 + 0.5) / CLOUD_SHAPE_SIZE as f32,
                ];
                let value_fbm = cloud_value_noise_tiled(point, 4) * 0.625
                    + cloud_value_noise_tiled(point, 8) * 0.25
                    + cloud_value_noise_tiled(point, 16) * 0.125;
                let worley4 = 1.0 - lattices[0].sample(point);
                let worley8 = 1.0 - lattices[1].sample(point);
                let worley16 = 1.0 - lattices[2].sample(point);
                let broad_worley = worley4 * 0.625 + worley8 * 0.25 + worley16 * 0.125;
                let detail = detail_lattices
                    .iter()
                    .zip([0.625, 0.25, 0.125])
                    .map(|(lattice, weight)| (1.0 - lattice.sample(point)) * weight)
                    .sum::<f32>();
                let cluster = cloud_value_noise_tiled(point, 4) * 0.65
                    + cloud_value_noise_tiled(point, 8) * 0.35;
                let channels = [
                    smoothstep_f32(0.18, 0.86, value_fbm * 0.68 + broad_worley * 0.32),
                    broad_worley.clamp(0.0, 1.0),
                    cluster,
                    detail.clamp(0.0, 1.0),
                ];
                let offset = z as usize * slice_stride
                    + y as usize * CLOUD_SHAPE_BYTES_PER_ROW as usize
                    + x as usize * 4;
                for (channel, value) in channels.into_iter().enumerate() {
                    pixels[offset + channel] = (value * 255.0).round() as u8;
                }
            }
        }
    }
    pixels
}

fn cloud_shape_mip_chain(base: Vec<u8>) -> Vec<Vec<u8>> {
    assert_eq!(
        base.len(),
        (CLOUD_SHAPE_BYTES_PER_ROW * CLOUD_SHAPE_SIZE.pow(2)) as usize
    );
    let row = CLOUD_SHAPE_BYTES_PER_ROW as usize;
    let mut levels = vec![base];
    for level in 1..CLOUD_SHAPE_MIP_LEVELS {
        let side = (CLOUD_SHAPE_SIZE >> level) as usize;
        let previous_side = side * 2;
        let previous = levels.last().unwrap();
        let mut pixels = vec![0; row * side * side];
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    for channel in 0..4 {
                        let mut sum = 0_u16;
                        for dz in 0..2 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let index = ((z * 2 + dz) * previous_side + y * 2 + dy) * row
                                        + (x * 2 + dx) * 4
                                        + channel;
                                    sum += u16::from(previous[index]);
                                }
                            }
                        }
                        pixels[(z * side + y) * row + x * 4 + channel] = ((sum + 4) / 8) as u8;
                    }
                }
            }
        }
        levels.push(pixels);
    }
    levels
}

/// A deliberately restrained creative grade. It cools deep atmospheric
/// shadows and gives bright daylight a small warm-density response without
/// encoding exposure, tone mapping or the separate saturation treatment.
fn build_color_grade_lut() -> Vec<u8> {
    let side = COLOR_GRADE_LUT_SIZE;
    let mut pixels = vec![0u8; (side * side * side * 4) as usize];
    for blue in 0..side {
        for green in 0..side {
            for red in 0..side {
                let color = [
                    red as f32 / (side - 1) as f32,
                    green as f32 / (side - 1) as f32,
                    blue as f32 / (side - 1) as f32,
                ];
                let luminance = color[0] * 0.2126 + color[1] * 0.7152 + color[2] * 0.0722;
                let shadows = 1.0 - smoothstep_f32(0.08, 0.62, luminance);
                let highlights = smoothstep_f32(0.30, 0.94, luminance);
                let graded = [
                    color[0] * (1.0 + 0.026 * highlights - 0.006 * shadows) + 0.003 * highlights,
                    color[1] * (1.0 + 0.004 * shadows + 0.003 * highlights),
                    color[2] * (1.0 + 0.020 * shadows - 0.027 * highlights) + 0.002 * shadows,
                ];
                let offset = (((blue * side + green) * side + red) * 4) as usize;
                for channel in 0..3 {
                    pixels[offset + channel] =
                        (graded[channel].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                pixels[offset + 3] = 255;
            }
        }
    }
    pixels
}

/// Hosek-Wilkie's fitted all-sky state: 27 distribution coefficients followed
/// by the RGB radiance scales. Four-by-four packing matches WGSL uniform rules.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyModelUniform {
    values: [[f32; 4]; 8],
}

struct SkyLighting {
    uniform: SkyModelUniform,
    daylight_ambient: [f32; 3],
    horizon_radiance: [[f32; 4]; 3],
}

fn sky_model_lighting(
    solar_sine: f32,
    aerosol_optical_depth: f32,
    humidity: f32,
    snow_cover: f32,
) -> SkyLighting {
    let finite = |value: f32, fallback| if value.is_finite() { value } else { fallback };
    let elevation = finite(solar_sine, 0.5).clamp(0.0, 1.0).asin();
    let humidity_growth = 1.0 + 0.35 * smoothstep_f32(0.72, 0.98, finite(humidity, 0.5));
    // AOD is the observed 550-nm vertical optical depth. Converting it to the
    // model's Linke-style turbidity keeps clean maritime air near T=2 while
    // allowing polluted continental air to approach T=6-8.
    let turbidity = (1.0 + finite(aerosol_optical_depth, 0.08).max(0.0) * 9.0 * humidity_growth)
        .clamp(1.0, 10.0);
    let snow = finite(snow_cover, 0.0).clamp(0.0, 1.0);
    let albedo = [0.12 + 0.63 * snow, 0.13 + 0.65 * snow, 0.15 + 0.67 * snow];
    let state = SkyState::new(&SkyParams {
        elevation,
        turbidity,
        albedo,
    })
    .expect("clamped Hosek-Wilkie sky parameters are valid");
    let (parameters, radiances) = state.raw();
    let mut packed = [0.0; 32];
    packed[..27].copy_from_slice(&parameters);
    packed[27..30].copy_from_slice(&radiances);
    SkyLighting {
        uniform: SkyModelUniform {
            values: bytemuck::cast(packed),
        },
        daylight_ambient: calibrated_sky_ambient(sky_diffuse_average(&state, elevation)),
        horizon_radiance: sky_horizon_radiance(&state, elevation),
    }
}

// E / pi for an unobstructed upward Lambertian receiver. Eight Gauss-Legendre
// nodes in cos(theta) and twelve azimuths integrate the cosine-weighted dome;
// directions and weights are immutable, so each frame only evaluates 96 rays.
fn sky_diffuse_average(state: &SkyState, elevation: f32) -> [f32; 3] {
    use hw_skymodel::rgb::Channel;
    static SAMPLES: std::sync::OnceLock<[[f32; 4]; 96]> = std::sync::OnceLock::new();
    let samples = SAMPLES.get_or_init(|| {
        let nodes = [
            (-0.960_289_84_f32, 0.101_228_535_f32),
            (-0.796_666_5, 0.222_381_04),
            (-0.525_532_4, 0.313_706_64),
            (-0.183_434_64, 0.362_683_77),
            (0.183_434_64, 0.362_683_77),
            (0.525_532_4, 0.313_706_64),
            (0.796_666_5, 0.222_381_04),
            (0.960_289_84, 0.101_228_535),
        ];
        std::array::from_fn(|index| {
            let (node, weight) = nodes[index / 12];
            let cosine = (node + 1.0) * 0.5;
            let azimuth = (index % 12) as f32 + 0.5;
            let horizontal =
                (1.0 - cosine * cosine).sqrt() * (azimuth * std::f32::consts::TAU / 12.0).cos();
            [cosine.acos(), cosine, horizontal, weight * cosine / 12.0]
        })
    });
    let (sun_height, sun_horizontal) = elevation.sin_cos();
    let mut average = [0.0; 3];
    for &[theta, cosine, horizontal, weight] in samples {
        let gamma = (cosine * sun_height + horizontal * sun_horizontal)
            .clamp(-1.0, 1.0)
            .acos();
        for (value, channel) in average.iter_mut().zip([Channel::R, Channel::G, Channel::B]) {
            *value += state.radiance(theta, gamma, channel).max(0.0) * weight;
        }
    }
    average
}

fn sky_horizon_radiance(state: &SkyState, elevation: f32) -> [[f32; 4]; 3] {
    use hw_skymodel::rgb::Channel;
    let view_elevation = 3.0_f32.to_radians();
    [1.0_f32, 0.0, -1.0].map(|azimuth_cosine| {
        let gamma = (view_elevation.sin() * elevation.sin()
            + view_elevation.cos() * elevation.cos() * azimuth_cosine)
            .clamp(-1.0, 1.0)
            .acos();
        let theta = std::f32::consts::FRAC_PI_2 - view_elevation;
        let rgb = [Channel::R, Channel::G, Channel::B]
            .map(|channel| state.radiance(theta, gamma, channel).max(0.0) * 0.035);
        [rgb[0], rgb[1], rgb[2], 0.0]
    })
}

// Keep this CPU counterpart aligned with sky_palette.wgsl. Only the three
// horizon samples need grading; diffuse ambient and terrain shader cost stay
// independent of this presentation adjustment.
pub(crate) fn sunset_sky_grade_cpu(
    radiance: [f32; 3],
    view_sine: f32,
    solar_sine: f32,
    cosine_gamma: f32,
    observer_height: f32,
    aerosol_optical_depth: f32,
    humidity: f32,
) -> [f32; 3] {
    let twilight = smoothstep_f32(
        (-6.0_f32).to_radians().sin(),
        (-1.0_f32).to_radians().sin(),
        solar_sine,
    ) * (1.0
        - smoothstep_f32(
            3.0_f32.to_radians().sin(),
            14.0_f32.to_radians().sin(),
            solar_sine,
        ));
    let low_sky = 1.0
        - smoothstep_f32(
            1.5_f32.to_radians().sin(),
            22.0_f32.to_radians().sin(),
            view_sine.max(0.0),
        );
    let sunward = smoothstep_f32(-0.15, 0.95, cosine_gamma);
    let surface = 1.0 - smoothstep_f32(8000.0, 24000.0, observer_height.max(0.0));
    let weather = 0.50
        + 0.30 * smoothstep_f32(0.025, 0.20, aerosol_optical_depth)
        + 0.20 * smoothstep_f32(0.45, 0.90, humidity);
    let amount = twilight * low_sky * sunward * surface * weather;
    let away = smoothstep_f32(-0.35, 0.85, -cosine_gamma) * low_sky * twilight * surface;
    let mut graded: [f32; 3] = std::array::from_fn(|channel| {
        let warm = 1.0 + ([1.28, 0.88, 0.72][channel] - 1.0) * amount;
        let cool = 1.0 + ([0.86, 0.90, 1.28][channel] - 1.0) * (away * 0.78);
        radiance[channel] * warm * cool
    });
    let band = low_sky * twilight * surface;
    let luma = graded[0] * 0.2126 + graded[1] * 0.7152 + graded[2] * 0.0722;
    let yellow_chroma = ((graded[0].min(graded[1]) - graded[2]) / luma.max(0.001)).clamp(0.0, 1.0);
    let mix_t = band * (0.32 + 0.54 * yellow_chroma).clamp(0.0, 0.84);
    for channel in 0..3 {
        let twilight_tint =
            [0.78, 0.88, 1.26][channel] * (1.0 - sunward) + [1.24, 0.88, 0.72][channel] * sunward;
        let balanced = luma * twilight_tint;
        graded[channel] = graded[channel] * (1.0 - mix_t) + balanced * mix_t;
    }
    let green_excess = (graded[1] - 0.5 * (graded[0] + graded[2])).max(0.0);
    graded[1] -= green_excess * (0.72 * band);
    graded
}

fn calibrated_sky_ambient(average: [f32; 3]) -> [f32; 3] {
    // Match fitted_clear_sky's linear radiance scale, then compress diffuse
    // energy into the renderer's daylight range. A shared gain and luminance
    // blend retain sky hue without allowing blue fill to repaint materials.
    let scene = average.map(|value| value * 0.035);
    let luminance = scene[0] * 0.2126 + scene[1] * 0.7152 + scene[2] * 0.0722;
    let gain = 0.32 / (0.09 + luminance);
    let ambient = scene.map(|channel| (luminance * 0.35 + channel * 0.65) * gain);
    let peak = ambient.into_iter().fold(0.40_f32, f32::max);
    // One common gain bounds extreme skies without changing their hue.
    ambient.map(|channel| channel * (0.40 / peak))
}

fn smoothstep_f32(edge0: f32, edge1: f32, value: f32) -> f32 {
    let x = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [f32; 16],
    /// xyz = Earth-to-Sun direction; w = 1 for the shared shader ABI.
    sun_dir: [f32; 4],
    moon_dir: [f32; 4],
    ambient: [f32; 4],
    inv_view_proj: [f32; 16],
    /// xyz = planet center camera-relative, w = local ground radius.
    planet_center: [f32; 4],
    /// xy = render size in pixels, z = tan(vertical FOV / 2).
    viewport: [f32; 4],
    /// x/y = cos/sin GMST, z = UTC modulo 4096 s, w = local upward emission.
    sky: [f32; 4],
    /// Eight north-clockwise distant-city light-dome samples.
    horizon_glow_0: [f32; 4],
    horizon_glow_1: [f32; 4],
    weather0: [f32; 4],
    weather1: [f32; 4],
    wind: [f32; 4],
    surface: [f32; 4],
    weather2: [f32; 4],
    weather3: [f32; 4],
    weather4: [f32; 4],
    weather5: [f32; 4],
    weather6: [f32; 4],
    wind_low: [f32; 4],
    wind_mid: [f32; 4],
    wind_upper: [f32; 4],
    /// Previous projection in the previous frame's camera-relative space.
    prev_view_proj: [f32; 16],
    /// xyz translates current camera-relative positions into the preceding
    /// camera-relative frame; w is the elapsed simulation time in seconds.
    camera_to_prev: [f32; 4],
    /// x = history valid, y = jitter phase, z = previous lightning flash,
    /// w = simulation seconds since the latest UTC hour mark.
    temporal: [f32; 4],
    /// xyz = camera ECEF modulo 8192 m, preserving physical texture phase;
    /// w = visible cloud volumes enabled, also used by the reflection cache.
    material_origin: [f32; 4],
    /// Linear horizon radiance toward, beside, and away from the local Sun.
    aerial_sunward: [f32; 4],
    aerial_side: [f32; 4],
    aerial_away: [f32; 4],
    /// xyz = wrapped ECEF cloud advection in metres; w = cloud history
    /// sample cap for the current rate of appearance change.
    cloud_drift: [f32; 4],
}

/// Unified CPU-evaluated Look-Dev atmosphere, sky, aerial perspective, cloud,
/// hemisphere lighting, and post-grade payload (15 `vec4<f32>` = 240 bytes),
/// bound at `@group(0) @binding(7)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LookDevUniform {
    pub sun_color_intensity: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub sky_mid: [f32; 4],
    pub sky_horizon_sun: [f32; 4],
    pub sky_horizon_away: [f32; 4],
    pub sky_glow: [f32; 4],
    pub fog_sun: [f32; 4],
    pub fog_away: [f32; 4],
    pub hemi_sky: [f32; 4],
    pub hemi_ground: [f32; 4],
    pub bounce_color: [f32; 4],
    pub cloud_lit: [f32; 4],
    pub cloud_shade: [f32; 4],
    pub grade_lift: [f32; 4],
    pub grade_gain: [f32; 4],
}

#[inline]
fn lookdev_srgb_ch(byte: u8) -> f32 {
    let s = f32::from(byte) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lookdev_hex(hex: u32) -> [f32; 3] {
    [
        lookdev_srgb_ch(((hex >> 16) & 0xff) as u8),
        lookdev_srgb_ch(((hex >> 8) & 0xff) as u8),
        lookdev_srgb_ch((hex & 0xff) as u8),
    ]
}

#[inline]
fn lookdev_lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn lookdev_scale3(c: [f32; 3], s: f32) -> [f32; 3] {
    [c[0] * s, c[1] * s, c[2] * s]
}

#[inline]
fn lookdev_mul3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

#[inline]
fn lookdev_max3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

#[derive(Clone, Copy)]
struct LookDevKeyframe {
    elev_deg: f32,
    sun_hex: u32,
    sun_intensity: f32,
    sun_visible: f32,
    sky_zenith_hex: u32,
    exposure: f32,
    sky_mid_hex: u32,
    glow_strength: f32,
    sky_horizon_sun_hex: u32,
    stars_strength: f32,
    sky_horizon_away_hex: u32,
    sky_glow_hex: u32,
    fog_sun_hex: u32,
    fog_density: f32,
    fog_away_hex: u32,
    valley_mist_density: f32,
    hemi_sky_hex: u32,
    hemi_scale: f32,
    valley_mist_scale_h_m: f32,
    hemi_ground_hex: u32,
    ground_fill_ao: f32,
    cloud_silver_strength: f32,
    cloud_lit_hex: u32,
    bloom_strength: f32,
    cloud_shade_hex: u32,
    contrast: f32,
}

const LOOKDEV_KEYFRAMES: [LookDevKeyframe; 6] = [
    // 0: Night (-14 deg)
    LookDevKeyframe {
        elev_deg: -14.0,
        sun_hex: 0x2a3e68,
        sun_intensity: 0.0,
        sun_visible: 0.0,
        sky_zenith_hex: 0x050a18,
        exposure: 1.45,
        sky_mid_hex: 0x0a152c,
        glow_strength: 0.0,
        sky_horizon_sun_hex: 0x13213c,
        stars_strength: 1.0,
        sky_horizon_away_hex: 0x0d182e,
        sky_glow_hex: 0x1a2846,
        fog_sun_hex: 0x0c1528,
        fog_density: 2.2e-5,
        fog_away_hex: 0x091122,
        valley_mist_density: 0.00018,
        hemi_sky_hex: 0x1a2b4a,
        hemi_scale: 0.38,
        valley_mist_scale_h_m: 95.0,
        hemi_ground_hex: 0x0e1420,
        ground_fill_ao: 0.85,
        cloud_silver_strength: 0.0,
        cloud_lit_hex: 0x263452,
        bloom_strength: 0.26,
        cloud_shade_hex: 0x141d30,
        contrast: 1.04,
    },
    // 1: Blue Hour (-3.5 deg)
    LookDevKeyframe {
        elev_deg: -3.5,
        sun_hex: 0xff5a2c,
        sun_intensity: 0.28,
        sun_visible: 0.10,
        sky_zenith_hex: 0x12224c,
        exposure: 1.28,
        sky_mid_hex: 0x384476,
        glow_strength: 0.62,
        sky_horizon_sun_hex: 0xf05c38,
        stars_strength: 0.32,
        sky_horizon_away_hex: 0x5a5078,
        sky_glow_hex: 0xff5834,
        fog_sun_hex: 0xc45848,
        fog_density: 2.6e-5,
        fog_away_hex: 0x4a466b,
        valley_mist_density: 0.00032,
        hemi_sky_hex: 0x4e5c8e,
        hemi_scale: 0.44,
        valley_mist_scale_h_m: 105.0,
        hemi_ground_hex: 0x2a2c38,
        ground_fill_ao: 0.82,
        cloud_silver_strength: 0.48,
        cloud_lit_hex: 0xff6642,
        bloom_strength: 0.26,
        cloud_shade_hex: 0x3a4366,
        contrast: 1.07,
    },
    // 2: Sunset (1.8 deg)
    LookDevKeyframe {
        elev_deg: 1.8,
        sun_hex: 0xff6c2c,
        sun_intensity: 1.38,
        sun_visible: 0.82,
        sky_zenith_hex: 0x1f4280,
        exposure: 1.10,
        sky_mid_hex: 0x66749e,
        glow_strength: 1.05,
        sky_horizon_sun_hex: 0xff7a3c,
        stars_strength: 0.0,
        sky_horizon_away_hex: 0x9e7e9c,
        sky_glow_hex: 0xff6a32,
        fog_sun_hex: 0xf07e4c,
        fog_density: 2.8e-5,
        fog_away_hex: 0x847496,
        valley_mist_density: 0.00042,
        hemi_sky_hex: 0x7c8db8,
        hemi_scale: 0.40,
        valley_mist_scale_h_m: 115.0,
        hemi_ground_hex: 0x5a4438,
        ground_fill_ao: 0.80,
        cloud_silver_strength: 0.95,
        cloud_lit_hex: 0xff7c48,
        bloom_strength: 0.28,
        cloud_shade_hex: 0x4e567c,
        contrast: 1.09,
    },
    // 3: Golden Hour (8.5 deg)
    LookDevKeyframe {
        elev_deg: 8.5,
        sun_hex: 0xffa652,
        sun_intensity: 2.02,
        sun_visible: 1.0,
        sky_zenith_hex: 0x28589c,
        exposure: 0.98,
        sky_mid_hex: 0x7c98be,
        glow_strength: 0.82,
        sky_horizon_sun_hex: 0xffb66c,
        stars_strength: 0.0,
        sky_horizon_away_hex: 0xbbaec8,
        sky_glow_hex: 0xffa450,
        fog_sun_hex: 0xeca86e,
        fog_density: 2.1e-5,
        fog_away_hex: 0x94a2be,
        valley_mist_density: 0.00038,
        hemi_sky_hex: 0x84a8d4,
        hemi_scale: 0.38,
        valley_mist_scale_h_m: 105.0,
        hemi_ground_hex: 0x6e5a46,
        ground_fill_ao: 0.80,
        cloud_silver_strength: 0.82,
        cloud_lit_hex: 0xffc888,
        bloom_strength: 0.25,
        cloud_shade_hex: 0x6b789c,
        contrast: 1.08,
    },
    // 4: Crisp Morning / Afternoon (22 deg)
    LookDevKeyframe {
        elev_deg: 22.0,
        sun_hex: 0xffe8c4,
        sun_intensity: 2.48,
        sun_visible: 1.0,
        sky_zenith_hex: 0x1b52aa,
        exposure: 0.95,
        sky_mid_hex: 0x3b82d4,
        glow_strength: 0.42,
        sky_horizon_sun_hex: 0xd4d2c8,
        stars_strength: 0.0,
        sky_horizon_away_hex: 0x82b4e4,
        sky_glow_hex: 0xffdca8,
        fog_sun_hex: 0xb4c2d0,
        fog_density: 1.15e-5,
        fog_away_hex: 0x6a9ad0,
        valley_mist_density: 0.00014,
        hemi_sky_hex: 0x609ae4,
        hemi_scale: 0.34,
        valley_mist_scale_h_m: 90.0,
        hemi_ground_hex: 0x4c545a,
        ground_fill_ao: 0.78,
        cloud_silver_strength: 0.64,
        cloud_lit_hex: 0xfff8ee,
        bloom_strength: 0.22,
        cloud_shade_hex: 0x7e9ec8,
        contrast: 1.10,
    },
    // 5: High Noon (55 deg)
    LookDevKeyframe {
        elev_deg: 55.0,
        sun_hex: 0xfff9f0,
        sun_intensity: 2.60,
        sun_visible: 1.0,
        sky_zenith_hex: 0x164ca6,
        exposure: 0.93,
        sky_mid_hex: 0x2c78d6,
        glow_strength: 0.28,
        sky_horizon_sun_hex: 0xa8ccf0,
        stars_strength: 0.0,
        sky_horizon_away_hex: 0x78b2e8,
        sky_glow_hex: 0xfff4dc,
        fog_sun_hex: 0x9ec2e4,
        fog_density: 0.95e-5,
        fog_away_hex: 0x6296d2,
        valley_mist_density: 0.00009,
        hemi_sky_hex: 0x5492e6,
        hemi_scale: 0.35,
        valley_mist_scale_h_m: 80.0,
        hemi_ground_hex: 0x48525c,
        ground_fill_ao: 0.78,
        cloud_silver_strength: 0.52,
        cloud_lit_hex: 0xffffff,
        bloom_strength: 0.21,
        cloud_shade_hex: 0x82a4d0,
        contrast: 1.11,
    },
];

pub(crate) fn evaluate_lookdev(
    solar_elevation_deg: f32,
    overcast: f32,
    humidity: f32,
    dust: f32,
    snow_cover: f32,
    visibility_m: f32,
    dark_quality: f32,
) -> LookDevUniform {
    let elev = solar_elevation_deg.clamp(-90.0, 90.0);
    let oc = overcast.clamp(0.0, 1.0);
    let hum = humidity.clamp(0.0, 1.0);
    let dust_c = dust.clamp(0.0, 1.0);
    let snow = snow_cover.clamp(0.0, 1.0);
    let vis = visibility_m.clamp(120.0, 250_000.0);
    let dark_q = dark_quality.clamp(0.0, 1.0);

    // Locate bracketing solar elevation keyframes and smoothstep-interpolate.
    let (a, b, t) = if elev <= LOOKDEV_KEYFRAMES[0].elev_deg {
        (LOOKDEV_KEYFRAMES[0], LOOKDEV_KEYFRAMES[0], 0.0)
    } else if elev >= LOOKDEV_KEYFRAMES[LOOKDEV_KEYFRAMES.len() - 1].elev_deg {
        let last = LOOKDEV_KEYFRAMES[LOOKDEV_KEYFRAMES.len() - 1];
        (last, last, 0.0)
    } else {
        let mut idx = 0;
        while idx + 2 < LOOKDEV_KEYFRAMES.len() && elev > LOOKDEV_KEYFRAMES[idx + 1].elev_deg {
            idx += 1;
        }
        let ka = LOOKDEV_KEYFRAMES[idx];
        let kb = LOOKDEV_KEYFRAMES[idx + 1];
        let lin = ((elev - ka.elev_deg) / (kb.elev_deg - ka.elev_deg).max(1e-4)).clamp(0.0, 1.0);
        let smooth = lin * lin * (3.0 - 2.0 * lin);
        (ka, kb, smooth)
    };
    let lerp = |x: f32, y: f32| x + (y - x) * t;

    let sun_rgb_base = lookdev_lerp3(
        lookdev_scale3(lookdev_hex(a.sun_hex), a.sun_intensity),
        lookdev_scale3(lookdev_hex(b.sun_hex), b.sun_intensity),
        t,
    );
    let sun_visible = lerp(a.sun_visible, b.sun_visible);
    let mut sky_zenith = lookdev_lerp3(
        lookdev_hex(a.sky_zenith_hex),
        lookdev_hex(b.sky_zenith_hex),
        t,
    );
    let mut sky_mid = lookdev_lerp3(lookdev_hex(a.sky_mid_hex), lookdev_hex(b.sky_mid_hex), t);
    let mut sky_horizon_sun = lookdev_lerp3(
        lookdev_hex(a.sky_horizon_sun_hex),
        lookdev_hex(b.sky_horizon_sun_hex),
        t,
    );
    let mut sky_horizon_away = lookdev_lerp3(
        lookdev_hex(a.sky_horizon_away_hex),
        lookdev_hex(b.sky_horizon_away_hex),
        t,
    );
    let mut sky_glow = lookdev_lerp3(lookdev_hex(a.sky_glow_hex), lookdev_hex(b.sky_glow_hex), t);
    let mut fog_sun = lookdev_lerp3(lookdev_hex(a.fog_sun_hex), lookdev_hex(b.fog_sun_hex), t);
    let mut fog_away = lookdev_lerp3(lookdev_hex(a.fog_away_hex), lookdev_hex(b.fog_away_hex), t);
    let hemi_scale = lerp(a.hemi_scale, b.hemi_scale);
    let mut hemi_sky = lookdev_scale3(
        lookdev_lerp3(lookdev_hex(a.hemi_sky_hex), lookdev_hex(b.hemi_sky_hex), t),
        hemi_scale,
    );
    let mut hemi_ground = lookdev_scale3(
        lookdev_lerp3(
            lookdev_hex(a.hemi_ground_hex),
            lookdev_hex(b.hemi_ground_hex),
            t,
        ),
        hemi_scale * 0.65,
    );
    let mut cloud_lit = lookdev_lerp3(
        lookdev_hex(a.cloud_lit_hex),
        lookdev_hex(b.cloud_lit_hex),
        t,
    );
    let mut cloud_shade = lookdev_lerp3(
        lookdev_hex(a.cloud_shade_hex),
        lookdev_hex(b.cloud_shade_hex),
        t,
    );

    let mut glow_strength = lerp(a.glow_strength, b.glow_strength);
    let stars_strength = lerp(a.stars_strength, b.stars_strength) * (1.0 - oc * 0.85);
    let mut fog_density = lerp(a.fog_density, b.fog_density);
    let mut valley_mist_density = lerp(a.valley_mist_density, b.valley_mist_density);
    let valley_mist_scale_h_m =
        lerp(a.valley_mist_scale_h_m, b.valley_mist_scale_h_m).clamp(65.0, 135.0);
    let ground_fill_ao = lerp(a.ground_fill_ao, b.ground_fill_ao);
    let cloud_silver_strength =
        lerp(a.cloud_silver_strength, b.cloud_silver_strength) * (1.0 - oc * 0.72);
    let bloom_strength = lerp(a.bloom_strength, b.bloom_strength);
    let contrast = lerp(a.contrast, b.contrast);

    // Night adaptation adds at most +0.28 at pristine dark sites while keeping
    // daylight/golden/sunset exposure completely free of any haze crush.
    let night_w = 1.0 - smoothstep_f32(-10.0, 2.0, elev);
    let mut exposure = lerp(a.exposure, b.exposure) + 0.28 * dark_q * night_w;
    // Cap snow exposure dip at -7% so alpine snowfields keep highlight nuance
    // without crushing shadowed forests.
    exposure *= 1.0 - 0.07 * snow;

    // Climate modulation: overcast vs arid/desert vs humid fjord/alpine basins.
    let day_energy = smoothstep_f32(-6.0, 10.0, elev);
    let arid =
        (smoothstep_f32(0.46, 0.16, hum) + dust_c * 0.55).clamp(0.0, 1.0) * (1.0 - oc * 0.75);

    // Direct sun: overcast softens to 0.36x (never 0.18x mud!).
    let sun_color = lookdev_scale3(sun_rgb_base, 1.0 + (0.36 - 1.0) * oc);
    let bounce_rgb = lookdev_scale3(sun_color, 0.055 * sun_visible);

    // Overcast lifts cool sky fill (+25%) and shifts dome/haze toward luminous
    // Nordic silver-blue while guaranteeing cloud undersides stay luminous.
    hemi_sky = lookdev_scale3(hemi_sky, 1.0 + 0.25 * oc);
    hemi_ground = lookdev_scale3(hemi_ground, 1.0 + 0.12 * oc);
    let oc_lum = 0.08 + 0.92 * day_energy;
    let oc_zenith = lookdev_scale3(lookdev_hex(0x7890aa), oc_lum);
    let oc_mid = lookdev_scale3(lookdev_hex(0x8aa2ba), oc_lum);
    let oc_horiz = lookdev_scale3(lookdev_hex(0x9ab0c4), oc_lum);
    let oc_blend = oc * 0.78;
    sky_zenith = lookdev_lerp3(sky_zenith, oc_zenith, oc_blend);
    sky_mid = lookdev_lerp3(sky_mid, oc_mid, oc_blend);
    sky_horizon_sun = lookdev_lerp3(sky_horizon_sun, oc_horiz, oc_blend);
    sky_horizon_away = lookdev_lerp3(sky_horizon_away, oc_horiz, oc_blend);
    fog_sun = lookdev_lerp3(fog_sun, oc_horiz, oc_blend);
    fog_away = lookdev_lerp3(fog_away, oc_horiz, oc_blend);
    sky_glow = lookdev_lerp3(sky_glow, oc_horiz, oc_blend);
    glow_strength *= 1.0 - oc * 0.82;
    let min_cloud_shade = lookdev_scale3(lookdev_hex(0x6c788e), oc_lum);
    cloud_shade = lookdev_lerp3(
        cloud_shade,
        lookdev_max3(cloud_shade, min_cloud_shade),
        oc * 0.85,
    );
    cloud_lit = lookdev_lerp3(
        cloud_lit,
        lookdev_scale3(lookdev_hex(0xd4dde8), oc_lum),
        oc * 0.55,
    );

    // Arid / desert climates: crisp deep cobalt zenith, warm sandstone apricot
    // sunward haze, warm sandstone ground bounce hemisphere, minimal valley mist (0.00008).
    // Humid alpine/fjord basins: rich valley mist up to 0.00075.
    let arid_day = arid * day_energy;
    sky_zenith = lookdev_lerp3(
        sky_zenith,
        lookdev_mul3(sky_zenith, [0.84, 0.94, 1.12]),
        arid_day * 0.55,
    );
    let sandstone_fog = lookdev_scale3(lookdev_hex(0xf0c89a), day_energy);
    fog_sun = lookdev_lerp3(fog_sun, sandstone_fog, arid_day * 0.38);
    let sandstone_ground = lookdev_scale3(lookdev_hex(0x9a6d48), hemi_scale * (1.0 + 0.12 * oc));
    hemi_ground = lookdev_lerp3(hemi_ground, sandstone_ground, arid_day * 0.65);

    // Humid basins build mist strongly above ~70% RH only when meteorological
    // visibility supports fog/mist; crisp high-visibility air (e.g. 60–80 km
    // clear winter days at 85% RH) stays transparent instead of saturating to
    // dense valley fog.
    let humid_basin = smoothstep_f32(0.68, 0.95, hum);
    let humidity_mist_scale = 0.42 + 0.40 * hum + 2.35 * humid_basin;
    let vis_mist_gate = 1.0 - smoothstep_f32(18_000.0, 60_000.0, vis) * 0.78;
    let vis_mist_cap = ((3.912 / vis) * 2.8).clamp(0.00012, 0.00075);
    valley_mist_density = (valley_mist_density * humidity_mist_scale * vis_mist_gate)
        .min(vis_mist_cap)
        .clamp(0.00008, 0.00075);
    valley_mist_density = valley_mist_density + (0.00008 - valley_mist_density) * arid;

    let vis_extra = (3.912 / vis - 1.6e-5).max(0.0);
    fog_density = (fog_density * (0.72 + 0.48 * hum) + vis_extra * 0.08).clamp(0.85e-5, 4.0e-5);
    let clear_day = smoothstep_f32(10.0, 26.0, elev) * (1.0 - oc * 0.72);
    let sunset_glow = smoothstep_f32(-6.5, -1.5, elev)
        * (1.0 - smoothstep_f32(9.0, 20.0, elev))
        * (1.0 - oc * 0.65);
    let grade_sat = 1.04 + 0.08 * (clear_day + sunset_glow).clamp(0.0, 1.0);
    let base_grade_lift = lookdev_lerp3([0.002, 0.006, 0.014], [0.001, 0.004, 0.012], clear_day);
    let grade_lift = lookdev_lerp3(base_grade_lift, [0.0035, 0.0022, 0.0012], arid_day);
    let grade_gain = lookdev_lerp3([1.018, 1.000, 0.972], [1.006, 1.001, 0.994], clear_day);

    LookDevUniform {
        sun_color_intensity: [sun_color[0], sun_color[1], sun_color[2], sun_visible],
        sky_zenith: [sky_zenith[0], sky_zenith[1], sky_zenith[2], exposure],
        sky_mid: [sky_mid[0], sky_mid[1], sky_mid[2], glow_strength],
        sky_horizon_sun: [
            sky_horizon_sun[0],
            sky_horizon_sun[1],
            sky_horizon_sun[2],
            stars_strength,
        ],
        sky_horizon_away: [
            sky_horizon_away[0],
            sky_horizon_away[1],
            sky_horizon_away[2],
            oc,
        ],
        sky_glow: [
            sky_glow[0],
            sky_glow[1],
            sky_glow[2],
            elev.to_radians().sin(),
        ],
        fog_sun: [fog_sun[0], fog_sun[1], fog_sun[2], fog_density],
        fog_away: [fog_away[0], fog_away[1], fog_away[2], valley_mist_density],
        hemi_sky: [hemi_sky[0], hemi_sky[1], hemi_sky[2], valley_mist_scale_h_m],
        hemi_ground: [
            hemi_ground[0],
            hemi_ground[1],
            hemi_ground[2],
            ground_fill_ao,
        ],
        bounce_color: [
            bounce_rgb[0],
            bounce_rgb[1],
            bounce_rgb[2],
            cloud_silver_strength,
        ],
        cloud_lit: [cloud_lit[0], cloud_lit[1], cloud_lit[2], bloom_strength],
        cloud_shade: [cloud_shade[0], cloud_shade[1], cloud_shade[2], contrast],
        grade_lift: [grade_lift[0], grade_lift[1], grade_lift[2], grade_sat],
        grade_gain: [grade_gain[0], grade_gain[1], grade_gain[2], 1.0],
    }
}

/// Applies urban-smog and desert-dust/haboob optical modulation onto an
/// evaluated `LookDevUniform`. Clean air (`aerosol <= 0.14`) returns untouched
/// so baseline keyframes and unit tests remain bit-identical.
pub(crate) fn apply_lookdev_aerosol(
    ld: &mut LookDevUniform,
    aerosol: f32,
    dust_fraction: f32,
    humidity: f32,
    solar_elevation_deg: f32,
) {
    let aod = aerosol.clamp(0.0, 1.0);
    if aod <= 0.14 {
        return;
    }
    let dust_f = dust_fraction.clamp(0.0, 1.0);
    let hum = humidity.clamp(0.0, 1.0);
    let day = smoothstep_f32(-6.0, 12.0, solar_elevation_deg);
    if day <= 0.001 {
        return;
    }
    let smog = smoothstep_f32(0.14, 0.55, aod * (1.0 - dust_f * 0.72));
    let dust = smoothstep_f32(0.10, 0.50, aod * dust_f * (1.0 - hum * 0.60));
    let load = (smog + dust).clamp(0.0, 1.0) * day;
    if load <= 0.001 {
        return;
    }
    let dust_share = dust / (smog + dust).max(1e-4);

    let zenith_target = lookdev_lerp3(
        lookdev_scale3(lookdev_hex(0x6e7884), day),
        lookdev_scale3(lookdev_hex(0x9a7852), day),
        dust_share,
    );
    let mid_target = lookdev_lerp3(
        lookdev_scale3(lookdev_hex(0x9e8b74), day),
        lookdev_scale3(lookdev_hex(0xc48b52), day),
        dust_share,
    );
    let horizon_sun_target = lookdev_lerp3(
        lookdev_scale3(lookdev_hex(0xdca062), day),
        lookdev_scale3(lookdev_hex(0xe89448), day),
        dust_share,
    );
    let horizon_away_target = lookdev_lerp3(
        lookdev_scale3(lookdev_hex(0xa89278), day),
        lookdev_scale3(lookdev_hex(0xc2844c), day),
        dust_share,
    );
    let glow_target = lookdev_lerp3(
        lookdev_scale3(lookdev_hex(0xf0aa58), day),
        lookdev_scale3(lookdev_hex(0xff9c44), day),
        dust_share,
    );

    let z_blend = load * (0.28 + 0.24 * dust_share);
    let m_blend = load * (0.34 + 0.26 * dust_share);
    let h_blend = load * (0.42 + 0.28 * dust_share);
    let blend_rgb = |slot: &mut [f32; 4], target: [f32; 3], w: f32| {
        let out = lookdev_lerp3([slot[0], slot[1], slot[2]], target, w);
        slot[0] = out[0];
        slot[1] = out[1];
        slot[2] = out[2];
    };
    blend_rgb(&mut ld.sky_zenith, zenith_target, z_blend);
    blend_rgb(&mut ld.sky_mid, mid_target, m_blend);
    blend_rgb(&mut ld.sky_horizon_sun, horizon_sun_target, h_blend);
    blend_rgb(&mut ld.sky_horizon_away, horizon_away_target, h_blend);
    blend_rgb(&mut ld.sky_glow, glow_target, h_blend * 0.85);

    let sun_tint = lookdev_lerp3([1.0, 0.84, 0.64], [1.0, 0.74, 0.44], dust_share);
    let sun_atten = 1.0 - load * (0.24 + 0.18 * dust_share);
    for ch in 0..3 {
        ld.sun_color_intensity[ch] *= (1.0 + (sun_tint[ch] - 1.0) * load * 0.65) * sun_atten;
    }
    ld.sky_mid[3] = (ld.sky_mid[3] + load * (0.32 + 0.24 * dust_share)).min(1.65);
}

/// Independently switchable renderer presentation choices. Neither changes
/// chunk generation, surface geometry, collision, weather evolution or scene depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostProcessSettings {
    pub color_grading: bool,
    pub filmic_saturation: bool,
}

impl Default for PostProcessSettings {
    fn default() -> Self {
        Self {
            color_grading: true,
            filmic_saturation: true,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostProcessUniform {
    flags: [u32; 4],
}

impl PostProcessUniform {
    fn new(settings: PostProcessSettings) -> Self {
        Self {
            flags: [
                u32::from(settings.color_grading),
                u32::from(settings.filmic_saturation),
                0,
                0,
            ],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TerrainU {
    model: [f32; 16],
    bx: [f32; 4],
    by: [f32; 4],
    bz: [f32; 4],
    /// x = signed LOD dither alpha; y = near-tree blend. Ordinary world
    /// records use z for the signed Y cofactor magnitude and w for model pitch.
    fade: [f32; 4],
}

impl TerrainU {
    fn with_world_normal_parameters(mut self, parameters: [f32; 4]) -> Self {
        self.bx[3] = parameters[0];
        self.bz[3] = parameters[2];
        self.fade[2] = parameters[1];
        self.fade[3] = parameters[3];
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LandmarkU {
    model: [f32; 16],
    bx: [f32; 4],
    by: [f32; 4],
    bz: [f32; 4],
    fade: [f32; 4],
    /// Calibration-tagged voxel units -> camera-relative ECEF.
    landmark_model: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LightU {
    model: [f32; 16],
    bx: [f32; 4],
    by: [f32; 4],
    bz: [f32; 4],
    fade: [f32; 4],
    /// Effective additive weights for the cell's 4x4 night-light buckets.
    light_fade: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TreeU {
    model: [f32; 16],
    /// xyz = basis normal; w = signed geometric-LOD dither alpha.
    bx: [f32; 4],
    by: [f32; 4],
    bz: [f32; 4],
    /// x = signed terrain-LOD dither alpha; y = near-tree blend; z =
    /// per-instance linear colour scale; w = object-mesh voxel pitch.
    fade: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowModelU {
    model: [f32; 16],
    landmark_model: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowPassU {
    light_view_proj: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SunShadowU {
    light_view_proj_0: [f32; 16],
    light_view_proj_1: [f32; 16],
    splits: [f32; 4],
    tuning: [f32; 4],
    /// `[texel0_m, texel1_m, inv_depth0, inv_depth1]` for per-cascade
    /// normal-offset and depth-precision shadow bias.
    normal_bias: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
struct SunShadowCascade {
    light_view_proj: DMat4,
    center_ecef: DVec3,
    right: DVec3,
    up: DVec3,
    forward: DVec3,
    radius_m: f64,
    depth_extent_m: f64,
    split_far_m: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SunShadowProjectionChange {
    xy_texels: f64,
    depth_units: f64,
}

fn sun_shadow_policy_enabled(
    configured: bool,
    shadows: ShadowPreference,
    solar_sine: f64,
    camera_altitude_m: f64,
    cloud_optical_depth: f32,
) -> bool {
    configured
        && shadows != ShadowPreference::Off
        && solar_sine.is_finite()
        && solar_sine > 0.015
        && camera_altitude_m.is_finite()
        && camera_altitude_m < 20_000.0
        && cloud_optical_depth.is_finite()
        && cloud_optical_depth < 8.0
}

fn sun_shadow_matrix(
    center_camera_relative: DVec3,
    right: DVec3,
    up: DVec3,
    forward: DVec3,
    radius_m: f64,
    depth_extent_m: f64,
) -> DMat4 {
    let inverse_radius = radius_m.recip();
    let inverse_depth = (depth_extent_m * 2.0).recip();
    DMat4::from_cols(
        DVec4::new(
            right.x * inverse_radius,
            up.x * inverse_radius,
            forward.x * inverse_depth,
            0.0,
        ),
        DVec4::new(
            right.y * inverse_radius,
            up.y * inverse_radius,
            forward.y * inverse_depth,
            0.0,
        ),
        DVec4::new(
            right.z * inverse_radius,
            up.z * inverse_radius,
            forward.z * inverse_depth,
            0.0,
        ),
        DVec4::new(
            -right.dot(center_camera_relative) * inverse_radius,
            -up.dot(center_camera_relative) * inverse_radius,
            0.5 - forward.dot(center_camera_relative) * inverse_depth,
            1.0,
        ),
    )
}

fn snap_sun_shadow_center(
    raw_center_ecef: DVec3,
    snap_anchor_ecef: DVec3,
    right: DVec3,
    up: DVec3,
    texel_m: f64,
) -> DVec3 {
    let relative = raw_center_ecef - snap_anchor_ecef;
    let right_offset = (right.dot(relative) / texel_m).round() * texel_m;
    let up_offset = (up.dot(relative) / texel_m).round() * texel_m;
    raw_center_ecef
        + right * (right_offset - right.dot(relative))
        + up * (up_offset - up.dot(relative))
}

fn build_sun_shadow_cascades(
    cam_pos: DVec3,
    view_rot: DMat4,
    fov_y: f64,
    aspect: f64,
    sun_dir: DVec3,
    camera_altitude_m: f64,
    snap_anchors_ecef: [DVec3; SUN_SHADOW_CASCADES],
) -> Option<[SunShadowCascade; SUN_SHADOW_CASCADES]> {
    if !sun_dir.is_finite()
        || sun_dir.length_squared() < 0.99
        || !fov_y.is_finite()
        || !aspect.is_finite()
        || aspect <= 0.0
    {
        return None;
    }
    let sun_dir = sun_dir.normalize();
    let forward = -sun_dir;
    let helper = if forward.dot(DVec3::Y).abs() < 0.92 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let right = helper.cross(forward).normalize();
    let up = forward.cross(right).normalize();
    let altitude = camera_altitude_m.max(0.0);
    // Concentrate the first map on visible object-scale contact shadows;
    // the second map reaches across broad valleys for long mountain ridges.
    let near_end = (600.0 + altitude * 0.2).clamp(600.0, 1_800.0);
    // Scale far cascade smoothly with altitude so low-altitude urban views
    // avoid rasterizing an 18 km city footprint into the far shadow map while
    // high mountain / alpine views keep long valley ridges shadowed.
    let far_end = (5_500.0 + altitude * 8.0).clamp(5_500.0, 32_000.0);
    let slices = [(0.05, near_end), (near_end * 0.82, far_end)];
    let tan_half_fov = (fov_y * 0.5).tan();
    let camera_to_world = view_rot.inverse();

    let build = |(slice_near, slice_far): (f64, f64), snap_anchor_ecef: DVec3| {
        let mut corners = [DVec3::ZERO; 8];
        let mut index = 0;
        for distance in [slice_near, slice_far] {
            let half_height = distance * tan_half_fov;
            let half_width = half_height * aspect;
            for y in [-half_height, half_height] {
                for x in [-half_width, half_width] {
                    corners[index] = camera_to_world.transform_vector3(DVec3::new(x, y, -distance));
                    index += 1;
                }
            }
        }
        let center_camera_relative = corners.iter().copied().sum::<DVec3>() / 8.0;
        let raw_radius = corners
            .iter()
            .map(|corner| corner.distance(center_camera_relative))
            .fold(0.0_f64, f64::max);
        // Fixed eight-metre radius buckets avoid a slowly breathing projection
        // when FOV math or high-rate camera input changes by sub-pixel amounts.
        let radius_m = (raw_radius / 8.0).ceil().max(1.0) * 8.0;
        let texel_m = radius_m * 2.0 / f64::from(SUN_SHADOW_RESOLUTION);
        let center_ecef = snap_sun_shadow_center(
            cam_pos + center_camera_relative,
            snap_anchor_ecef,
            right,
            up,
            texel_m,
        );
        let center_camera_relative = center_ecef - cam_pos;
        // Include a long upstream/downstream interval for low-Sun casters.
        // XY projection remains the tight receiver bound, so this does not
        // admit unrelated terrain beside the view slice.
        let depth_extent_m = radius_m + (slice_far * 2.0).max(10_000.0);
        SunShadowCascade {
            light_view_proj: sun_shadow_matrix(
                center_camera_relative,
                right,
                up,
                forward,
                radius_m,
                depth_extent_m,
            ),
            center_ecef,
            right,
            up,
            forward,
            radius_m,
            depth_extent_m,
            split_far_m: slice_far,
        }
    };
    Some(std::array::from_fn(|index| {
        build(slices[index], snap_anchors_ecef[index])
    }))
}

fn sun_shadow_projection_coordinates(cascade: &SunShadowCascade, point_ecef: DVec3) -> DVec3 {
    let relative = point_ecef - cascade.center_ecef;
    DVec3::new(
        (cascade.right.dot(relative) / (2.0 * cascade.radius_m) + 0.5)
            * f64::from(SUN_SHADOW_RESOLUTION),
        (cascade.up.dot(relative) / (2.0 * cascade.radius_m) + 0.5)
            * f64::from(SUN_SHADOW_RESOLUTION),
        (cascade.forward.dot(relative) / (2.0 * cascade.depth_extent_m) + 0.5)
            * SUN_SHADOW_DEPTH_LEVELS,
    )
}

/// Exact maximum affine projection change over the desired cascade box. The
/// extrema of each old-vs-new coordinate component occur at one of its eight
/// corners, so this captures translation, rotation and scale without a
/// time-scale-specific or camera-speed-specific heuristic.
fn sun_shadow_projection_change(
    rendered: &SunShadowCascade,
    desired: &SunShadowCascade,
) -> SunShadowProjectionChange {
    let mut change = SunShadowProjectionChange::default();
    for x in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for z in [-1.0, 1.0] {
                let point = desired.center_ecef
                    + desired.right * (x * desired.radius_m)
                    + desired.up * (y * desired.radius_m)
                    + desired.forward * (z * desired.depth_extent_m);
                let before = sun_shadow_projection_coordinates(rendered, point);
                let after = sun_shadow_projection_coordinates(desired, point);
                let delta = (after - before).abs();
                change.xy_texels = change.xy_texels.max(delta.x.max(delta.y));
                change.depth_units = change.depth_units.max(delta.z);
            }
        }
    }
    change
}

fn sun_shadow_projection_requires_refresh(
    rendered: &SunShadowCascade,
    desired: &SunShadowCascade,
) -> bool {
    let change = sun_shadow_projection_change(rendered, desired);
    change.xy_texels >= SUN_SHADOW_PROJECTION_UPDATE_TEXELS
        || change.depth_units >= SUN_SHADOW_DEPTH_UPDATE_UNITS
}

#[cfg(test)]
fn sun_shadow_cascade_mask(
    cascades: &[SunShadowCascade; SUN_SHADOW_CASCADES],
    center_ecef: DVec3,
    radius_m: f64,
) -> u8 {
    sun_shadow_cascade_mask_for_updates(cascades, center_ecef, radius_m, 0b11)
}

fn sun_shadow_cascade_mask_for_updates(
    cascades: &[SunShadowCascade; SUN_SHADOW_CASCADES],
    center_ecef: DVec3,
    radius_m: f64,
    eligible_mask: u8,
) -> u8 {
    let mut mask = 0u8;
    for (index, cascade) in cascades.iter().enumerate() {
        if eligible_mask & (1 << index) == 0 {
            continue;
        }
        let relative = center_ecef - cascade.center_ecef;
        let light_depth = cascade.forward.dot(relative);
        let inside = cascade.right.dot(relative).abs() <= cascade.radius_m + radius_m
            && cascade.up.dot(relative).abs() <= cascade.radius_m + radius_m
            // Upstream casters may project into the receiver slice. Geometry
            // downstream of its farthest receiver cannot and is discarded.
            && light_depth >= -cascade.depth_extent_m - radius_m
            && light_depth <= cascade.radius_m + radius_m;
        if inside {
            mask |= 1 << index;
        }
    }
    mask
}

fn sun_shadow_forced_refresh_mask(
    rendered: &[Option<SunShadowCascade>; SUN_SHADOW_CASCADES],
    desired: &[SunShadowCascade; SUN_SHADOW_CASCADES],
) -> u8 {
    let mut mask = 0u8;
    for index in 0..SUN_SHADOW_CASCADES {
        let needs = match rendered[index] {
            None => true,
            Some(rendered) => {
                rendered.center_ecef.distance(desired[index].center_ecef)
                    > desired[index].radius_m * 0.15
                    || rendered.forward.dot(desired[index].forward) < 0.999_96
                    || (rendered.radius_m - desired[index].radius_m).abs()
                        > desired[index].radius_m * 0.10
            }
        };
        if needs {
            mask |= 1 << index;
        }
    }
    mask
}

#[cfg(test)]
fn sun_shadow_requires_full_refresh(
    rendered: &[Option<SunShadowCascade>; SUN_SHADOW_CASCADES],
    desired: &[SunShadowCascade; SUN_SHADOW_CASCADES],
) -> bool {
    sun_shadow_forced_refresh_mask(rendered, desired) != 0
}

fn select_sun_shadow_updates(
    rendered: &[Option<SunShadowCascade>; SUN_SHADOW_CASCADES],
    desired: &[SunShadowCascade; SUN_SHADOW_CASCADES],
    caster_dirty_mask: u8,
    active_last_frame: bool,
    update_frame: u64,
    dynamic_near_caster: bool,
) -> u8 {
    if !active_last_frame {
        return 0b11;
    }
    let forced = sun_shadow_forced_refresh_mask(rendered, desired);
    let mut dirty = 0u8;
    for index in 0..SUN_SHADOW_CASCADES {
        let projection_changed = rendered[index].is_none_or(|rendered| {
            sun_shadow_projection_requires_refresh(&rendered, &desired[index])
        });
        if projection_changed || caster_dirty_mask & (1 << index) != 0 {
            dirty |= 1 << index;
        }
    }
    if dynamic_near_caster {
        dirty |= 0b01;
    }
    let eligible = match update_frame % 8 {
        0 | 2 | 4 | 6 => 0b01,
        7 => 0b10,
        _ => 0,
    };
    forced | (dirty & eligible)
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SunShadowCasterKey {
    resident: ResidentId,
    upload_generation: u64,
    chunk_index: usize,
}

#[derive(Default)]
struct SunShadowCasterPopulation {
    // Probe epochs make exact membership/count comparison order-independent
    // without allocating a fresh set, including repeated draw-list entries.
    keys: HashMap<SunShadowCasterKey, u64>,
    landmark_delta: Option<[u64; 16]>,
    had_player: bool,
}

#[derive(Default)]
struct SunShadowCasterProbe {
    matched: usize,
    added: bool,
    landmark: bool,
}
impl SunShadowCasterProbe {
    fn observe(
        &mut self,
        cached: &mut SunShadowCasterPopulation,
        key: SunShadowCasterKey,
        landmark: bool,
        epoch: u64,
    ) {
        self.landmark |= landmark;
        if let Some(seen) = cached.keys.get_mut(&key) {
            if *seen != epoch {
                *seen = epoch;
                self.matched += 1;
            }
        } else {
            self.added = true;
        }
    }

    fn matches(&self, cached: &SunShadowCasterPopulation, delta: Option<DMat4>) -> bool {
        !self.added
            && self.matched == cached.keys.len()
            && cached.landmark_delta == shadow_landmark_delta(self.landmark, delta)
    }
}

fn shadow_landmark_delta(present: bool, delta: Option<DMat4>) -> Option<[u64; 16]> {
    present
        .then_some(delta)
        .flatten()
        .map(|matrix| matrix.to_cols_array().map(f64::to_bits))
}

#[derive(Clone, Copy)]
struct SunShadowCandidate {
    key: SunShadowCasterKey,
    cell: CellId,
    cascade_mask: u8,
    distance_sq: f64,
}

fn sun_shadow_capacity(requested: usize) -> (usize, usize) {
    let admitted = requested.min(MAX_SHADOW_CHUNKS);
    (admitted, requested - admitted)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FloraInstance {
    /// Camera-relative affine transform stored as three rows. The omitted
    /// fourth row is always `[0, 0, 0, 1]`.
    model_x: [f32; 4],
    model_y: [f32; 4],
    model_z: [f32; 4],
    identity: [u32; 4],
    state: [u32; 4],
    params: [f32; 4],
    coverage: [u32; 8],
    /// Centimetre base plus 25 signed 13-bit centimetre offsets. Managed
    /// fields are slope-gated; ±40.95 m within one cell covers valid field
    /// relief while keeping all 25 samples and exact centimetre precision.
    ground_base_cm: i32,
    ground_offsets_cm: [u32; 11],
    /// Bit-cast f32 crop-row spacing, phase and perturbation phase.
    crop_rows: [u32; 3],
    /// Explicit storage-array stride padding.
    _padding: u32,
}

#[derive(Clone, Copy)]
struct FloraFrameGpu {
    model: DMat4,
    bound_center: DVec3,
    bound_radius: f64,
    local_y_min: f64,
    local_y_max: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
enum FloraLod {
    Close,
    Middle,
    Coarse,
    Distant,
}

impl FloraLod {
    const COUNT: usize = 4;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum FloraTopology {
    CropFlower,
    Orchard,
    Vineyard,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FloraLodAssignment {
    lod: FloraLod,
    /// Signed complementary dither alpha: positive fades in; negative fades
    /// out with the exact opposite predicate.
    fade: f32,
}

fn flora_lod_assignments(distance_m: f64) -> ([FloraLodAssignment; 2], usize) {
    const NONE: FloraLodAssignment = FloraLodAssignment {
        lod: FloraLod::Coarse,
        fade: 0.0,
    };
    if distance_m < 50.0 {
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Close,
                    fade: 1.0,
                },
                NONE,
            ],
            1,
        )
    } else if distance_m < f64::from(CROP_CLOSE_END_M) {
        let t = ((distance_m - 50.0) / f64::from(CROP_CLOSE_END_M - 50.0)) as f32;
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Close,
                    fade: -(1.0 - t),
                },
                FloraLodAssignment {
                    lod: FloraLod::Middle,
                    fade: t,
                },
            ],
            2,
        )
    } else if distance_m < 180.0 {
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Middle,
                    fade: 1.0,
                },
                NONE,
            ],
            1,
        )
    } else if distance_m < f64::from(CROP_MIDDLE_END_M) {
        let t = ((distance_m - 180.0) / f64::from(CROP_MIDDLE_END_M - 180.0)) as f32;
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Middle,
                    fade: -(1.0 - t),
                },
                FloraLodAssignment {
                    lod: FloraLod::Coarse,
                    fade: t,
                },
            ],
            2,
        )
    } else if distance_m < 550.0 {
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Coarse,
                    fade: 1.0,
                },
                NONE,
            ],
            1,
        )
    } else if distance_m < f64::from(CROP_COARSE_END_M) {
        let t = ((distance_m - 550.0) / f64::from(CROP_COARSE_END_M - 550.0)) as f32;
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Coarse,
                    fade: -(1.0 - t),
                },
                FloraLodAssignment {
                    lod: FloraLod::Distant,
                    fade: t,
                },
            ],
            2,
        )
    } else if distance_m < 5_000.0 {
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Distant,
                    fade: 1.0,
                },
                NONE,
            ],
            1,
        )
    } else if distance_m < f64::from(CROP_DISTANT_END_M) {
        let t = ((distance_m - 5_000.0) / f64::from(CROP_DISTANT_END_M - 5_000.0)) as f32;
        (
            [
                FloraLodAssignment {
                    lod: FloraLod::Distant,
                    fade: 1.0 - t,
                },
                NONE,
            ],
            1,
        )
    } else {
        ([NONE, NONE], 0)
    }
}

fn flora_topology(archetype: vearth_gen::flora::FloraArchetype) -> FloraTopology {
    use vearth_gen::flora::FloraArchetype;
    match archetype {
        FloraArchetype::Orchard => FloraTopology::Orchard,
        FloraArchetype::Vineyard => FloraTopology::Vineyard,
        _ => FloraTopology::CropFlower,
    }
}

fn flora_candidate_target(topology: FloraTopology, lod: FloraLod) -> u32 {
    match (topology, lod) {
        (FloraTopology::CropFlower, FloraLod::Close) => 512,
        (FloraTopology::CropFlower, FloraLod::Middle) => 256,
        (FloraTopology::CropFlower, FloraLod::Coarse) => 64,
        (FloraTopology::CropFlower, FloraLod::Distant) => CROP_DISTANT_GRID_EDGE.pow(2),
        (FloraTopology::Orchard, FloraLod::Close) => 128,
        (FloraTopology::Orchard, FloraLod::Middle) => 64,
        (FloraTopology::Orchard, FloraLod::Coarse) => 32,
        (FloraTopology::Orchard, FloraLod::Distant) => 12,
        (FloraTopology::Vineyard, FloraLod::Close) => 256,
        (FloraTopology::Vineyard, FloraLod::Middle) => 128,
        (FloraTopology::Vineyard, FloraLod::Coarse) => 48,
        (FloraTopology::Vineyard, FloraLod::Distant) => 16,
    }
}

fn flora_active_candidates(archetype: vearth_gen::flora::FloraArchetype, lod: FloraLod) -> u32 {
    use vearth_gen::flora::FloraArchetype::{FlowerCrop, MeadowWildflowers, OrnamentalBed};
    if matches!(archetype, FlowerCrop | OrnamentalBed | MeadowWildflowers) && lod != FloraLod::Close
    {
        // All flower archetypes at Middle, Coarse, and Distant LODs render the
        // unified 4x4 terrain-hugging continuous botanical canopy grid,
        // aligning with the 5x5 ground heightfield with zero LOD snap.
        CROP_DISTANT_GRID_EDGE.pow(2)
    } else {
        flora_candidate_target(flora_topology(archetype), lod)
    }
}

fn flora_boxes_per_glyph(topology: FloraTopology, lod: FloraLod) -> u32 {
    match (topology, lod) {
        // Middle annual/flower glyphs are already cluster proxies. One larger
        // opaque box preserves their conceptual density for half the triangle
        // cost, leaving budget for the multi-kilometre overview ring.
        (FloraTopology::CropFlower, FloraLod::Middle)
        | (_, FloraLod::Coarse | FloraLod::Distant) => 1,
        (_, FloraLod::Close | FloraLod::Middle) => 2,
    }
}

fn flora_indices_per_glyph(topology: FloraTopology, lod: FloraLod) -> u32 {
    flora_boxes_per_glyph(topology, lod) * FLORA_INDICES_PER_BOX
}

fn flora_triangles_per_glyph(topology: FloraTopology, lod: FloraLod) -> u64 {
    u64::from(flora_indices_per_glyph(topology, lod) / 3)
}

fn append_flora_indices(indices: &mut Vec<u16>, boxes_per_glyph: u32) {
    for glyph in 0..MAX_FLORA_CANDIDATES_PER_INSTANCE {
        for primitive in 0..boxes_per_glyph {
            let box_vertex = (glyph * boxes_per_glyph + primitive) * FLORA_VERTICES_PER_BOX;
            for face in 0..6 {
                let face_vertex = box_vertex + face * 4;
                for corner in [0, 1, 2, 0, 2, 3] {
                    indices.push(
                        u16::try_from(face_vertex + corner)
                            .expect("flora index layout fits in u16"),
                    );
                }
            }
        }
    }
}

fn flora_index_data() -> Vec<u16> {
    let total_indices = FLORA_SINGLE_INDEX_COUNT + FLORA_COMPOUND_INDEX_COUNT;
    let mut indices = Vec::with_capacity(total_indices as usize);
    append_flora_indices(&mut indices, 1);
    append_flora_indices(&mut indices, 2);
    debug_assert_eq!(indices.len(), total_indices as usize);
    indices
}

fn flora_index_range(topology: FloraTopology, lod: FloraLod) -> std::ops::Range<u32> {
    let candidates = flora_candidate_target(topology, lod);
    assert!(candidates <= MAX_FLORA_CANDIDATES_PER_INSTANCE);
    let first = if flora_boxes_per_glyph(topology, lod) == 1 {
        0
    } else {
        FLORA_COMPOUND_INDEX_OFFSET
    };
    first..first + candidates * flora_indices_per_glyph(topology, lod)
}

fn flora_frame_distance(frame: FloraFrameGpu, cam_pos: DVec3) -> f64 {
    let local = frame.model.inverse().transform_point3(cam_pos);
    let closest = DVec3::new(
        local.x.clamp(0.0, 32.0),
        local.y.clamp(frame.local_y_min, frame.local_y_max),
        local.z.clamp(0.0, 32.0),
    );
    frame.model.transform_point3(closest).distance(cam_pos)
}

/// Canonical lattice address mirrored by `flora.wgsl`. The cap is irrelevant
/// to close geometry (which runs on the detailed cut) but prevents shifts from
/// overflowing if a custom caller supplies a very coarse fallback cell.
#[cfg(test)]
fn canonical_flora_lattice(cell: CellId, candidate: u32) -> (u32, u32) {
    let shift = 19u8.saturating_sub(cell.level).min(7);
    let edge = 16u32 << shift;
    let total = edge * edge;
    let flat = candidate.wrapping_mul(40_503) % total;
    let scale = 1u32 << shift;
    let reference_cells = 1u32 << (cell.level + shift);
    (
        (cell.i << shift) * 16 + flat % edge,
        (reference_cells - (cell.j + 1) * scale) * 16 + flat / edge,
    )
}

struct VisibleFloraUnit<'a> {
    cell: CellId,
    descriptor_index: usize,
    descriptor: &'a FloraCell,
    frame: FloraFrameGpu,
    terrain_fade: f32,
    distance_m: f64,
    assignments: [FloraLodAssignment; 2],
    assignment_count: usize,
}

struct FloraDraw {
    topology: FloraTopology,
    lod: FloraLod,
    instances: std::ops::Range<u32>,
}

struct PreparedFlora {
    instances: Vec<FloraInstance>,
    draws: Vec<FloraDraw>,
    stats: FloraRendererStats,
}

fn make_flora_instance(
    unit: &VisibleFloraUnit<'_>,
    assignment: FloraLodAssignment,
    cam_pos: DVec3,
) -> FloraInstance {
    let descriptor = unit.descriptor;
    let mut model = unit.frame.model;
    model.w_axis.x -= cam_pos.x;
    model.w_axis.y -= cam_pos.y;
    model.w_axis.z -= cam_pos.z;
    let model = model.to_cols_array().map(|value| value as f32);
    let mut ground_offsets_cm = [0u32; 11];
    for (index, offset) in descriptor.ground_cm.into_iter().enumerate() {
        let bits = (i32::from(offset).clamp(-4_096, 4_095) as u32) & FLORA_GROUND_OFFSET_MASK;
        let bit = index * FLORA_GROUND_OFFSET_BITS;
        let word = bit / u32::BITS as usize;
        let shift = bit % u32::BITS as usize;
        ground_offsets_cm[word] |= bits << shift;
        if shift + FLORA_GROUND_OFFSET_BITS > u32::BITS as usize {
            ground_offsets_cm[word + 1] |= bits >> (u32::BITS as usize - shift);
        }
    }
    let packed_identity = descriptor.archetype as u32
        | u32::from(descriptor.phenology_offset) << 8
        | u32::from(descriptor.curated_style) << 16
        | u32::from(descriptor.calendar as u8) << 24;
    let mut flora_rows = flora_row_gpu_data(
        unit.cell,
        descriptor.archetype,
        descriptor.row_heading_rad,
        descriptor.field_seed,
    );
    if descriptor.palette == vearth_gen::agriculture_catalog::CropKind::Tea.palette() {
        flora_rows = vearth_gen::flora::tea_row_gpu_data(
            unit.cell,
            descriptor.row_heading_rad,
            descriptor.field_seed,
        );
    }
    FloraInstance {
        model_x: [model[0], model[4], model[8], model[12]],
        model_y: [model[1], model[5], model[9], model[13]],
        model_z: [model[2], model[6], model[10], model[14]],
        identity: [
            descriptor.field_seed as u32,
            (descriptor.field_seed >> 32) as u32,
            unit.cell.i,
            unit.cell.j,
        ],
        state: [
            packed_identity,
            assignment.lod as u32,
            flora_active_candidates(descriptor.archetype, assignment.lod),
            u32::from(unit.cell.face.0)
                | u32::from(unit.cell.level) << 8
                | u32::from(descriptor.palette) << 16,
        ],
        params: [
            descriptor.row_heading_rad,
            f32::from(descriptor.base_density) / 255.0,
            unit.terrain_fade,
            assignment.fade,
        ],
        coverage: descriptor.coverage,
        ground_base_cm: descriptor.ground_base_cm,
        ground_offsets_cm,
        crop_rows: flora_rows,
        _padding: 0,
    }
}

fn prepare_flora(
    mut units: Vec<VisibleFloraUnit<'_>>,
    cam_pos: DVec3,
    resident_cells: usize,
) -> PreparedFlora {
    let distribution_key = |unit: &VisibleFloraUnit<'_>| {
        let mut key = u64::from(unit.cell.face.0)
            | u64::from(unit.cell.level) << 8
            | u64::from(unit.cell.i) << 16
            | u64::from(unit.cell.j) << 40;
        key ^= (unit.descriptor_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        key ^= key >> 30;
        key = key.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        key ^= key >> 27;
        key.wrapping_mul(0x94d0_49bb_1331_11eb) ^ (key >> 31)
    };
    let lod_rank = |unit: &VisibleFloraUnit<'_>| {
        unit.assignments[..unit.assignment_count]
            .iter()
            .map(|assignment| assignment.lod as u8)
            .min()
            .unwrap_or(u8::MAX)
    };
    units.sort_unstable_by(|a, b| {
        let a_lod = lod_rank(a);
        let b_lod = lod_rank(b);
        a_lod.cmp(&b_lod).then_with(|| {
            if a_lod <= FloraLod::Middle as u8 {
                a.distance_m
                    .total_cmp(&b.distance_m)
                    .then_with(|| a.cell.cmp(&b.cell))
                    .then_with(|| a.descriptor_index.cmp(&b.descriptor_index))
            } else {
                // At aggregate LODs, deterministic field-wide sampling avoids
                // a circular nearest-first cutoff when the upload cap binds.
                distribution_key(a)
                    .cmp(&distribution_key(b))
                    .then_with(|| a.cell.cmp(&b.cell))
                    .then_with(|| a.descriptor_index.cmp(&b.descriptor_index))
            }
        })
    });
    let nearest_visible_m = units
        .iter()
        .map(|unit| unit.distance_m)
        .fold(f64::INFINITY, f64::min);
    let mut stats = FloraRendererStats {
        resident_cells,
        visible_cells: units.len(),
        glyph_budget: MAX_FLORA_GLYPHS,
        instance_upload_budget_bytes: MAX_FLORA_UPLOAD_BYTES,
        nearest_visible_m: if nearest_visible_m.is_finite() {
            nearest_visible_m
        } else {
            0.0
        },
        farthest_visible_m: units.iter().map(|unit| unit.distance_m).fold(0.0, f64::max),
        ..FloraRendererStats::default()
    };
    for unit in &units {
        stats.visible_by_archetype[unit.descriptor.archetype as usize] += 1;
        stats.visible_by_calendar[unit.descriptor.calendar as usize] += 1;
        if let Some(treatment) =
            vearth_gen::agriculture_catalog::treatment_for_palette(unit.descriptor.palette)
        {
            stats.visible_by_crop[treatment.kind as usize] += 1;
        }
        stats.curated_destination_matches += usize::from(unit.descriptor.curated_style != 0);
        if unit.descriptor.curated_style == 0 {
            stats.inferred_by_archetype[unit.descriptor.archetype as usize] += 1;
        } else if let Some(count) = stats
            .visible_by_registry
            .get_mut(usize::from(unit.descriptor.curated_style - 1))
        {
            *count += 1;
        }
        for assignment in &unit.assignments[..unit.assignment_count] {
            stats.visible_by_lod[assignment.lod as usize] += 1;
        }
    }

    // Budget admission is unit-atomic: both sides of a plant-LOD transition
    // are kept or suppressed together, which preserves complementary coverage.
    let mut admitted = 0usize;
    let mut admitted_glyphs = 0u32;
    let mut admitted_triangles = 0u64;
    let mut admitted_instances = 0usize;
    for (index, unit) in units.iter().enumerate() {
        let topology = flora_topology(unit.descriptor.archetype);
        let unit_glyphs = unit.assignments[..unit.assignment_count]
            .iter()
            .map(|assignment| flora_candidate_target(topology, assignment.lod))
            .sum::<u32>();
        let unit_triangles = unit.assignments[..unit.assignment_count]
            .iter()
            .map(|assignment| {
                u64::from(flora_candidate_target(topology, assignment.lod))
                    * flora_triangles_per_glyph(topology, assignment.lod)
            })
            .sum::<u64>();
        if admitted_glyphs.saturating_add(unit_glyphs) > MAX_FLORA_GLYPHS {
            stats.cells_suppressed_by_glyph_budget = units.len() - index;
            stats.suppression_reason = FloraSuppressionReason::GlyphBudget;
            break;
        }
        if admitted_triangles.saturating_add(unit_triangles) > MAX_FLORA_TRIANGLES {
            stats.cells_suppressed_by_triangle_budget = units.len() - index;
            stats.suppression_reason = FloraSuppressionReason::TriangleBudget;
            break;
        }
        if admitted_instances.saturating_add(unit.assignment_count) > MAX_FLORA_INSTANCES {
            stats.cells_suppressed_by_upload_budget = units.len() - index;
            stats.suppression_reason = FloraSuppressionReason::InstanceUploadBudget;
            break;
        }
        admitted += 1;
        admitted_glyphs += unit_glyphs;
        admitted_triangles += unit_triangles;
        admitted_instances += unit.assignment_count;
    }
    units.truncate(admitted);

    let mut grouped: BTreeMap<(FloraTopology, FloraLod), Vec<FloraInstance>> = BTreeMap::new();
    for unit in &units {
        let topology = flora_topology(unit.descriptor.archetype);
        for &assignment in &unit.assignments[..unit.assignment_count] {
            grouped
                .entry((topology, assignment.lod))
                .or_default()
                .push(make_flora_instance(unit, assignment, cam_pos));
        }
    }
    let mut instances = Vec::with_capacity(admitted_instances);
    let mut draws = Vec::with_capacity(grouped.len());
    for ((topology, lod), group) in grouped {
        let first = instances.len() as u32;
        instances.extend(group);
        draws.push(FloraDraw {
            topology,
            lod,
            instances: first..instances.len() as u32,
        });
    }
    for unit in &units {
        let coverage = unit
            .descriptor
            .coverage
            .iter()
            .map(|word| word.count_ones())
            .sum::<u32>() as f64
            / 256.0;
        let density = f64::from(unit.descriptor.base_density) / 255.0;
        let flower = matches!(
            unit.descriptor.archetype,
            vearth_gen::flora::FloraArchetype::FlowerCrop
                | vearth_gen::flora::FloraArchetype::OrnamentalBed
                | vearth_gen::flora::FloraArchetype::MeadowWildflowers
        );
        let crop = matches!(
            unit.descriptor.archetype,
            vearth_gen::flora::FloraArchetype::Cereal
                | vearth_gen::flora::FloraArchetype::BroadleafRows
                | vearth_gen::flora::FloraArchetype::TallRows
                | vearth_gen::flora::FloraArchetype::LowDenseCrop
        );
        for assignment in &unit.assignments[..unit.assignment_count] {
            let lod_index = assignment.lod as usize;
            let topology = flora_topology(unit.descriptor.archetype);
            let candidates = flora_candidate_target(topology, assignment.lod);
            let triangles =
                u64::from(candidates) * flora_triangles_per_glyph(topology, assignment.lod);
            stats.glyphs_by_lod[lod_index] += candidates;
            stats.triangles_by_lod[lod_index] += triangles;
            let fade_weight = f64::from(assignment.fade.abs());
            let active_candidates =
                flora_active_candidates(unit.descriptor.archetype, assignment.lod);
            let occupied = f64::from(active_candidates) * coverage * density * fade_weight;
            stats.estimated_occupied_glyphs += occupied;
            if flower {
                let heads = match assignment.lod {
                    // A close glyph has two closed primitives. Each primitive
                    // independently becomes either a seasonal flower head or
                    // a non-blooming stem/foliage cluster, so one head per
                    // occupied glyph is the bounded aggregate estimate.
                    FloraLod::Close => 1.0,
                    FloraLod::Middle | FloraLod::Coarse | FloraLod::Distant => 1.0,
                };
                stats.estimated_flower_heads += occupied * heads;
            }
            if crop {
                let represented_plants = match assignment.lod {
                    FloraLod::Close => 4.0,
                    FloraLod::Middle => 8.0,
                    FloraLod::Coarse => 24.0,
                    FloraLod::Distant => 64.0,
                };
                stats.estimated_crop_clusters += occupied;
                stats.estimated_crop_plant_equivalents += occupied * represented_plants;
            }
        }
    }
    stats.glyphs = stats.glyphs_by_lod.iter().sum();
    stats.triangles = stats.triangles_by_lod.iter().sum();
    stats.draw_calls = draws.len();
    stats.instance_upload_bytes = instances.len() * std::mem::size_of::<FloraInstance>();
    stats.admitted_instances = instances.len();
    debug_assert!(stats.glyphs <= MAX_FLORA_GLYPHS);
    debug_assert!(stats.triangles <= MAX_FLORA_TRIANGLES);
    debug_assert!(stats.draw_calls <= MAX_FLORA_DRAWS);
    debug_assert!(stats.instance_upload_bytes <= MAX_FLORA_UPLOAD_BYTES);
    PreparedFlora {
        instances,
        draws,
        stats,
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NightLightVertex {
    center: [f32; 3],
    energy: f32,
    corner: [f32; 2],
    color: [u8; 4],
    bucket: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StarInstance {
    direction_icrs: [f32; 3],
    magnitude: f32,
    bv: f32,
}

/// One cell to draw with its LOD crossfade state. `fade` in (0, 1] draws
/// the cell dithering *in* (keep pixels where hash < fade); `fade` in
/// [-1, 0) draws it dithering *out* with weight |fade| (keep pixels where
/// hash ≥ 1-|fade| — the exact complement, so a paired swap covers every
/// pixel exactly once). 1.0 is fully opaque.
#[derive(Clone, Copy)]
pub struct DrawCell {
    pub resident: ResidentId,
    pub cell: CellId,
    pub fade: f32,
}

impl DrawCell {
    pub fn opaque(resident: ResidentId, cell: CellId) -> Self {
        DrawCell {
            resident,
            cell,
            fade: 1.0,
        }
    }
}

pub struct ChunkGpu {
    detail: Option<(DVec3, f64, f64)>,
    detail_visible: std::cell::Cell<bool>,
    allocation: ArenaAllocation,
    /// Live payload bytes suballocated inside the shared arena pages.
    vertex_bytes: u64,
    index_bytes: u64,
    index_count: u32,
    ranges: Vec<RenderIndexRange>,
    material_ranges: Vec<MaterialRangeCounts>,
    shadow: Option<ShadowIndexGpu>,
    /// True when every referenced vertex fits the lossless 16-bit path.
    indices_u16: bool,
    /// False when a terrain vertex cannot be represented exactly in signed 8.8
    /// fixed point; that path retains full floats.
    packed_vertices: bool,
    /// f64 ECEF model transform, rebased per frame.
    model: DMat4,
    /// Immutable geodetic height modulo the shared 256 m facade/material period.
    construction_height_phase: f32,
    /// Unit normals of the positive local faces (not necessarily the model
    /// edge directions: cube-sphere u/v form a skewed horizontal basis).
    axes: [DVec3; 3],
    /// Signed cofactor magnitudes and X pitch from the submitted f32 model.
    /// Translation/rebasing cannot change these immutable vertex parameters.
    normal_parameters: [f32; 4],
    /// Bounding sphere in ECEF (center, radius) for frustum culling.
    pub bound_center: DVec3,
    pub bound_radius: f64,
    bound_box: Option<RenderBoxGpu>,
    has_calibration_landmark: bool,
    has_fragment_feedback: bool,
    has_rare_surface: bool,
    is_terrain_only: bool,
    arch_only: bool,
    /// Unique monotonic ID for this resident GPU chunk, used to key the
    /// demand-allocated LRU virtual `TerrainMaterialAtlas`.
    chunk_uid: u64,
    /// True when this `is_terrain_only` chunk is eligible for top-down XZ
    /// virtual material atlas baking (non-sheer-cliff, `L11..=L19`, unit tile XZ).
    terrain_atlas_eligible: bool,
    /// True when this batch was emitted exclusively as `material::WATER`
    /// with `face != 7` (rendered in the dedicated physical water pass,
    /// skipped in sun shadows and the opaque world pass).
    is_water_batch: bool,
    /// True when `is_water_batch` is uniformly deep open ocean (`water_class == 1`,
    /// `optics_class == 3`, optical depth >= 40 m), eligible for `OPEN_OCEAN_FAST`.
    is_deep_open_ocean_batch: bool,
    /// True when this batch was emitted exclusively as `material::WATER`
    /// with `face == 7` (animated 3D waterfall curtains, spray veils, and
    /// plunge mist cards rendered after the dedicated physical water pass).
    is_waterfall_batch: bool,
    /// Sampled geodetic water-surface altitude (metres) for `is_water_batch`,
    /// avoiding AABB chord sag when selecting the dominant planar reflection plane.
    water_altitude_m: f64,
    /// Metric surface area (m^2) for `is_water_batch`, used for accurate
    /// screen-coverage gating of planar reflections.
    water_area_m2: f32,
}

fn vertices_within_unit_tile_xz(vertices: &TerrainVertices) -> bool {
    let check = |x: f32, z: f32| (-0.05..=32.05).contains(&x) && (-0.05..=32.05).contains(&z);
    match vertices {
        TerrainVertices::Packed(v) => v.iter().all(|vert| {
            let full = vert.to_full();
            check(full.pos[0], full.pos[2])
        }),
        TerrainVertices::Full(v) => v.iter().all(|vert| check(vert.pos[0], vert.pos[2])),
    }
}

fn is_water_surface_batch(vertices: &TerrainVertices, has_calibration_landmark: bool) -> bool {
    if has_calibration_landmark {
        return false;
    }
    let len = vertices.len();
    if len == 0 {
        return false;
    }
    let calibration_tag = u32::from(vearth_gen::landmarks::CALIBRATION_MATERIAL_FLAG) << 5;
    let is_water_surface_at = |index: usize| -> bool {
        let face_ao = match vertices {
            TerrainVertices::Packed(v) => v[index].to_full().face_ao,
            TerrainVertices::Full(v) => v[index].face_ao,
        };
        let mat = (((face_ao & !calibration_tag) >> 5) & 255) as u8;
        mat == vearth_gen::material::WATER && (face_ao & 7) != 7
    };
    let probes = [0, len / 3, (2 * len) / 3, len - 1];
    probes.into_iter().all(is_water_surface_at)
}

fn is_deep_open_ocean_batch(
    vertices: &TerrainVertices,
    has_calibration_landmark: bool,
    is_water_batch: bool,
) -> bool {
    if !is_water_batch || has_calibration_landmark {
        return false;
    }
    let len = vertices.len();
    if len == 0 {
        return false;
    }
    let calibration_tag = u32::from(vearth_gen::landmarks::CALIBRATION_MATERIAL_FLAG) << 5;
    // Stay strictly above water_surface.wgsl's 39.5 m ocean coastal surf/shelf
    // probe cap so steep coastal cliffs and shallow beaches never switch to the
    // open-ocean fast path mid-surf.
    let deep_depth_u8 = vearth_gen::encode_optical_depth_u8(40.0);
    let check = |index: usize| -> bool {
        let (face_ao, alpha) = match vertices {
            TerrainVertices::Packed(v) => {
                let full = v[index].to_full();
                (full.face_ao, full.rgba[3])
            }
            TerrainVertices::Full(v) => (v[index].face_ao, v[index].rgba[3]),
        };
        let clean = face_ao & !calibration_tag;
        let mat = ((clean >> 5) & 255) as u8;
        let water_class = (clean >> 13) & 3;
        let optics_class = (clean >> 3) & 3;
        mat == vearth_gen::material::WATER
            && (clean & 7) != 7
            && water_class == 1
            && optics_class == 3
            && alpha >= deep_depth_u8
    };
    if len <= 256 {
        (0..len).all(check)
    } else {
        let step = (len / 32).max(1);
        (0..len).step_by(step).all(check) && check(len - 1)
    }
}

fn is_waterfall_surface_batch(vertices: &TerrainVertices, has_calibration_landmark: bool) -> bool {
    if has_calibration_landmark {
        return false;
    }
    let len = vertices.len();
    if len == 0 {
        return false;
    }
    let calibration_tag = u32::from(vearth_gen::landmarks::CALIBRATION_MATERIAL_FLAG) << 5;
    let is_waterfall_at = |index: usize| -> bool {
        let face_ao = match vertices {
            TerrainVertices::Packed(v) => v[index].to_full().face_ao,
            TerrainVertices::Full(v) => v[index].face_ao,
        };
        let mat = (((face_ao & !calibration_tag) >> 5) & 255) as u8;
        mat == vearth_gen::material::WATER && (face_ao & 7) == 7
    };
    let probes = [0, len / 3, (2 * len) / 3, len - 1];
    probes.into_iter().all(is_waterfall_at)
}

fn sample_water_surface_altitude_m(vertices: &TerrainVertices, model: DMat4) -> f64 {
    let len = vertices.len();
    if len == 0 {
        return 0.0;
    }
    let probes = [0, len / 3, (2 * len) / 3, len - 1];
    let mut sum = 0.0;
    let mut count = 0.0;
    for index in probes {
        let pos = match vertices {
            TerrainVertices::Packed(v) => v[index].to_full().pos,
            TerrainVertices::Full(v) => v[index].pos,
        };
        let ecef = model.transform_point3(DVec3::from_array(pos.map(f64::from)));
        if ecef.is_finite() && ecef.length_squared() > 1.0e12 {
            let normal = vearth_core::ellipsoid::geodetic_normal(ecef);
            let surface_pt = vearth_core::ellipsoid::surface_point_along(ecef);
            sum += (ecef - surface_pt).dot(normal);
            count += 1.0;
        }
    }
    if count > 0.0 { sum / count } else { 0.0 }
}

struct MaterialRangeCounts {
    first_index: u32,
    index_count: u32,
    counts: Vec<(u8, u32)>,
}

// This opt-in diagnostic scans upload payloads once. Its main-thread cost is
// included in upload preparation, so census runs are not timing baselines.
fn material_range_counts(
    vertices: &TerrainVertices,
    indices: &TerrainIndices,
    ranges: &[RenderIndexRange],
) -> Vec<MaterialRangeCounts> {
    let spans = if ranges.is_empty() {
        vec![(0, indices.len() as u32)]
    } else {
        ranges
            .iter()
            .map(|range| (range.first_index, range.index_count))
            .collect()
    };
    let calibration_tag = u32::from(vearth_gen::landmarks::CALIBRATION_MATERIAL_FLAG) << 5;
    spans
        .into_iter()
        .map(|(first_index, index_count)| {
            let mut counts = [0u32; 256];
            for offset in (first_index as usize..(first_index + index_count) as usize).step_by(3) {
                let index = match indices {
                    TerrainIndices::U16(indices) => usize::from(indices[offset]),
                    TerrainIndices::U32(indices) => indices[offset] as usize,
                };
                let face_ao = match vertices {
                    TerrainVertices::Packed(vertices) => vertices[index].to_full().face_ao,
                    TerrainVertices::Full(vertices) => vertices[index].face_ao,
                };
                // The shader removes calibration tagging before decoding the
                // flat material carried by the triangle's first vertex.
                let material = ((face_ao & !calibration_tag) >> 5) & 255;
                counts[material as usize] += 3;
            }
            MaterialRangeCounts {
                first_index,
                index_count,
                counts: counts
                    .into_iter()
                    .enumerate()
                    .filter_map(|(material, count)| (count != 0).then_some((material as u8, count)))
                    .collect(),
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct RenderBoxGpu {
    half_axes: [DVec3; 3],
    padding_m: f64,
}

impl RenderBoxGpu {
    fn new(frame: &ChunkFrame, local: crate::prepared_render::RenderLocalBox) -> Self {
        Self {
            half_axes: [
                frame.x_axis * (frame.grid_scale.x * local.half_extents[0]),
                frame.y_axis * (frame.grid_scale.y * local.half_extents[1]),
                frame.z_axis * (frame.grid_scale.z * local.half_extents[2]),
            ],
            padding_m: local.padding_m,
        }
    }

    fn support(&self, normal: DVec3, projection_padding: f64) -> f64 {
        self.half_axes
            .iter()
            .map(|axis| normal.dot(*axis).abs())
            .sum::<f64>()
            + self.padding_m
            + projection_padding
    }

    fn visible(
        &self,
        planes: &[(DVec3, f64); 4],
        relative_center: DVec3,
        projection_padding: f64,
    ) -> bool {
        planes.iter().all(|(normal, offset)| {
            normal.dot(relative_center) + offset + self.support(*normal, projection_padding) >= 0.0
        })
    }
}

fn sun_shadow_box_mask_for_updates(
    cascades: &[SunShadowCascade; SUN_SHADOW_CASCADES],
    center_ecef: DVec3,
    radius_m: f64,
    bounds: Option<&RenderBoxGpu>,
    projection_padding: f64,
    eligible_mask: u8,
) -> u8 {
    let mut mask =
        sun_shadow_cascade_mask_for_updates(cascades, center_ecef, radius_m, eligible_mask);
    if let Some(bounds) = bounds {
        for (index, cascade) in cascades.iter().enumerate() {
            if mask & (1 << index) == 0 {
                continue;
            }
            let relative = center_ecef - cascade.center_ecef;
            let x = bounds.support(cascade.right, projection_padding);
            let y = bounds.support(cascade.up, projection_padding);
            let z = bounds.support(cascade.forward, projection_padding);
            let depth = cascade.forward.dot(relative);
            if cascade.right.dot(relative).abs() > cascade.radius_m + x
                || cascade.up.dot(relative).abs() > cascade.radius_m + y
                || depth < -cascade.depth_extent_m - z
                || depth > cascade.radius_m + z
            {
                mask &= !(1 << index);
            }
        }
    }
    mask
}

fn sun_shadow_receiver_mask(
    supports: &[Option<ReceiverSupport>; SUN_SHADOW_CASCADES],
    center_ecef: DVec3,
    radius_m: f64,
    bounds: Option<&RenderBoxGpu>,
    projection_padding: f64,
    eligible_mask: u8,
) -> u8 {
    let mut mask = eligible_mask;
    for (index, support) in supports.iter().enumerate() {
        if mask & (1 << index) != 0
            && support.is_some_and(|support| {
                !support.intersects(center_ecef, |normal| {
                    bounds.map_or(radius_m, |bounds| {
                        bounds.support(normal, projection_padding)
                    })
                })
            })
        {
            mask &= !(1 << index);
        }
    }
    mask
}

fn sun_shadow_receiver_refresh_mask(
    rendered: &[Option<SunShadowCascade>; SUN_SHADOW_CASCADES],
    supports: &[Option<ReceiverSupport>; SUN_SHADOW_CASCADES],
    camera: DVec3,
    view_rot: DMat4,
    fov_y: f64,
    aspect: f64,
) -> u8 {
    let mut mask = 0;
    for index in 0..SUN_SHADOW_CASCADES {
        if let (Some(cascade), Some(support)) = (&rendered[index], &supports[index])
            && !support.covers(cascade, camera, view_rot, fov_y, aspect)
        {
            mask |= 1 << index;
        }
    }
    mask
}

const SUN_SHADOW_RECEIVER_RECOVERY_FRAMES: u64 = 8;

#[derive(Clone, Copy)]
struct SunShadowReceiverRecovery {
    probe: Option<ReceiverSupport>,
    stable_since: u64,
}

#[derive(Clone, Copy, Default)]
struct SunShadowReceiverPlan {
    supports: [Option<ReceiverSupport>; SUN_SHADOW_CASCADES],
    forced_refresh_mask: u8,
    reentry_dirty_mask: u8,
}

#[allow(clippy::too_many_arguments)]
fn plan_sun_shadow_receivers(
    rendered: &[Option<SunShadowCascade>; SUN_SHADOW_CASCADES],
    supports: &[Option<ReceiverSupport>; SUN_SHADOW_CASCADES],
    recovery: &mut [Option<SunShadowReceiverRecovery>; SUN_SHADOW_CASCADES],
    desired: &[SunShadowCascade; SUN_SHADOW_CASCADES],
    camera: DVec3,
    view_rot: DMat4,
    fov_y: f64,
    aspect: f64,
    frame: u64,
) -> SunShadowReceiverPlan {
    let forced_refresh_mask =
        sun_shadow_receiver_refresh_mask(rendered, supports, camera, view_rot, fov_y, aspect);
    let mut plan = SunShadowReceiverPlan {
        supports: desired
            .map(|cascade| ReceiverSupport::build(&cascade, camera, view_rot, fov_y, aspect)),
        forced_refresh_mask,
        reentry_dirty_mask: 0,
    };
    for index in 0..SUN_SHADOW_CASCADES {
        if forced_refresh_mask & (1 << index) != 0 {
            recovery[index] = Some(SunShadowReceiverRecovery {
                probe: plan.supports[index],
                stable_since: frame,
            });
            // A newly exposed receiver needs a complete map now. Keep the full
            // cascade through continuing motion instead of chasing narrow hulls.
            plan.supports[index] = None;
        } else if let Some(state) = &mut recovery[index] {
            let covered = state.probe.is_some_and(|probe| {
                probe.covers(&desired[index], camera, view_rot, fov_y, aspect)
            });
            if !covered {
                state.probe = plan.supports[index];
                state.stable_since = frame;
            }
            // One whole existing far-cascade cadence must fit a fixed probe.
            // This only admits reentry; rendered support still certifies reuse.
            if covered
                && frame.wrapping_sub(state.stable_since) >= SUN_SHADOW_RECEIVER_RECOVERY_FRAMES
                && plan.supports[index].is_some()
            {
                plan.reentry_dirty_mask |= 1 << index;
            } else {
                plan.supports[index] = None;
            }
        }
    }
    plan
}

fn commit_sun_shadow_receivers(
    supports: &mut [Option<ReceiverSupport>; SUN_SHADOW_CASCADES],
    recovery: &mut [Option<SunShadowReceiverRecovery>; SUN_SHADOW_CASCADES],
    plan: SunShadowReceiverPlan,
    update_mask: u8,
) {
    for index in 0..SUN_SHADOW_CASCADES {
        if update_mask & (1 << index) != 0 {
            supports[index] = plan.supports[index];
            if supports[index].is_some() {
                recovery[index] = None;
            }
        }
    }
}

struct ShadowIndexGpu {
    first_index: u32,
    index_count: u32,
    ranges: Vec<RenderIndexRange>,
    max_deviation_m: f32,
}

fn world_normal_parameters(model: [f32; 16]) -> [f32; 4] {
    let model = Mat4::from_cols_array(&model);
    let [x, y, z] = [
        model.x_axis.truncate(),
        model.y_axis.truncate(),
        model.z_axis.truncate(),
    ];
    let cofactors = [y.cross(z), z.cross(x), x.cross(y)];
    let sign = if x.dot(cofactors[0]) < 0.0 { -1.0 } else { 1.0 };
    [
        cofactors[0].length() * sign,
        cofactors[1].length() * sign,
        cofactors[2].length() * sign,
        x.length(),
    ]
}

fn shadow_proxy_resolved(radius_m: f64, max_deviation_m: f32) -> bool {
    radius_m * 2.0 / f64::from(SUN_SHADOW_RESOLUTION) >= f64::from(max_deviation_m) * 4.0
}

fn building_detail_visible(projected_px: f64, threshold_px: f64, was_visible: bool) -> bool {
    projected_px >= threshold_px * if was_visible { 0.88 } else { 1.0 }
}

fn landmark_aware_chunk_bounds(
    center: DVec3,
    radius: f64,
    landmark: bool,
    delta: Option<DMat4>,
) -> (DVec3, f64) {
    if landmark && let Some(delta) = delta {
        // Tagged landmarks share their chunk with untagged surroundings.
        // Include both positions for world visibility and shadow admission.
        let moved = delta.transform_point3(center);
        (
            (center + moved) * 0.5,
            radius + center.distance(moved) * 0.5,
        )
    } else {
        (center, radius)
    }
}

fn render_range_bounds(range: &RenderIndexRange, camera: DVec3) -> (DVec3, f64) {
    camera_relative_render_bounds(
        DVec3::from_array(range.bounds.center_ecef),
        range.bounds.radius_m,
        camera,
    )
}

fn camera_relative_render_bounds(center: DVec3, radius: f64, camera: DVec3) -> (DVec3, f64) {
    // Prepared bounds cover local model products. The renderer additionally
    // rounds camera-relative translation and projection to f32; that error
    // grows with distance even when a far-away range itself is very small.
    (
        center,
        radius + camera_relative_render_padding(center, radius, camera),
    )
}

fn camera_relative_render_padding(center: DVec3, radius: f64, camera: DVec3) -> f64 {
    (center.distance(camera) + radius) * f64::from(f32::EPSILON) * 8.0
}

impl ChunkGpu {
    fn admit_detail(&self, camera: DVec3, pixel_scale: f64) -> bool {
        let Some((center, radius, minimum)) = self.detail else {
            return true;
        };
        let pixels = 2.0 * radius * pixel_scale / center.distance(camera).max(1.0);
        let visible = building_detail_visible(pixels, minimum, self.detail_visible.get());
        self.detail_visible.set(visible);
        visible
    }
}

#[derive(Default)]
struct ResidentGpuSlot {
    generation: u32,
    cell: Option<CellGpu>,
}

/// Secondary generational storage for GPU allocations. Cell identity and
/// metadata remain in `ResidentStore`; this table can resolve only a live
/// `ResidentId`, so a stale draw cannot accidentally target a reused slot.
#[derive(Default)]
struct ResidentGpuStore {
    slots: Vec<ResidentGpuSlot>,
    len: usize,
    next_upload_generation: u64,
}

impl ResidentGpuStore {
    fn get(&self, id: ResidentId) -> Option<&CellGpu> {
        let slot = self.slots.get(id.slot())?;
        if slot.generation == id.generation() {
            slot.cell.as_ref()
        } else {
            None
        }
    }

    fn insert(&mut self, id: ResidentId, mut cell: CellGpu) -> Option<CellGpu> {
        self.next_upload_generation = self
            .next_upload_generation
            .checked_add(1)
            .expect("GPU upload generation exhausted");
        cell.upload_generation = self.next_upload_generation;
        if self.slots.len() <= id.slot() {
            self.slots
                .resize_with(id.slot() + 1, ResidentGpuSlot::default);
        }
        let slot = &mut self.slots[id.slot()];
        let old = slot.cell.take();
        debug_assert!(
            old.is_none() || slot.generation == id.generation(),
            "live GPU resident slot was reused without eviction"
        );
        slot.generation = id.generation();
        slot.cell = Some(cell);
        if old.is_none() {
            self.len += 1;
        }
        old
    }

    fn remove(&mut self, id: ResidentId) -> Option<CellGpu> {
        let slot = self.slots.get_mut(id.slot())?;
        if slot.generation != id.generation() {
            return None;
        }
        let old = slot.cell.take()?;
        self.len -= 1;
        Some(old)
    }

    fn contains(&self, id: ResidentId) -> bool {
        self.get(id).is_some()
    }

    fn len(&self) -> usize {
        self.len
    }
}

fn pack_indices_u16(indices: &[u32]) -> Option<Vec<u16>> {
    // Queue writes are four-byte aligned; retain u32 for odd-length index lists.
    indices
        .len()
        .is_multiple_of(2)
        .then(|| {
            indices
                .iter()
                .copied()
                .map(u16::try_from)
                .collect::<Result<Vec<_>, _>>()
                .ok()
        })
        .flatten()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArenaAllocation {
    page: usize,
    vertex_offset: u64,
    vertex_bytes: u64,
    index_offset: u64,
    index_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeRange {
    offset: u64,
    size: u64,
}

#[derive(Clone, Debug)]
struct RangeAllocator {
    capacity: u64,
    free: Vec<FreeRange>,
}

impl RangeAllocator {
    fn new(size: u64) -> Self {
        Self {
            capacity: size,
            free: vec![FreeRange { offset: 0, size }],
        }
    }

    fn is_empty(&self) -> bool {
        self.free.as_slice()
            == [FreeRange {
                offset: 0,
                size: self.capacity,
            }]
    }

    fn allocate(&mut self, size: u64, alignment: u64) -> Option<u64> {
        let size = align_up(size, 4);
        for index in 0..self.free.len() {
            let range = self.free[index];
            let offset = align_up(range.offset, alignment);
            let end = offset.checked_add(size)?;
            if end > range.offset + range.size {
                continue;
            }
            let prefix = offset - range.offset;
            let suffix = range.offset + range.size - end;
            match (prefix > 0, suffix > 0) {
                (true, true) => {
                    self.free[index].size = prefix;
                    self.free.insert(
                        index + 1,
                        FreeRange {
                            offset: end,
                            size: suffix,
                        },
                    );
                }
                (true, false) => self.free[index].size = prefix,
                (false, true) => {
                    self.free[index] = FreeRange {
                        offset: end,
                        size: suffix,
                    }
                }
                (false, false) => {
                    self.free.remove(index);
                }
            }
            return Some(offset);
        }
        None
    }

    fn free(&mut self, offset: u64, size: u64) {
        let size = align_up(size, 4);
        let mut index = self.free.partition_point(|range| range.offset < offset);
        self.free.insert(index, FreeRange { offset, size });
        // Free ranges stay ordered and coalesced. Only the inserted range's
        // immediate neighbors can become adjacent after a release.
        if index > 0 && self.free[index - 1].offset + self.free[index - 1].size == offset {
            self.free[index - 1].size += size;
            self.free.remove(index);
            index -= 1;
        }
        if index + 1 < self.free.len()
            && self.free[index].offset + self.free[index].size == self.free[index + 1].offset
        {
            self.free[index].size += self.free[index + 1].size;
            self.free.remove(index + 1);
        }
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two() || alignment.is_multiple_of(4));
    value.div_ceil(alignment) * alignment
}

struct BufferUploadStaging {
    device: wgpu::Device,
    belt: wgpu::util::StagingBelt,
    encoder: wgpu::CommandEncoder,
    cpu_write_ns: u64,
    polled_since_submit: bool,
    poll_failure_reported: bool,
}

impl BufferUploadStaging {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            device: device.clone(),
            belt: wgpu::util::StagingBelt::new(device.clone(), STAGING_BELT_CHUNK_BYTES),
            encoder: Self::create_encoder(device),
            cpu_write_ns: 0,
            polled_since_submit: false,
            poll_failure_reported: false,
        }
    }

    fn create_encoder(device: &wgpu::Device) -> wgpu::CommandEncoder {
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("streaming buffer uploads"),
        })
    }

    fn write_buffer(&mut self, target: &wgpu::Buffer, offset: u64, data: &[u8]) {
        let started = Instant::now();
        if !self.polled_since_submit {
            if let Err(error) = self.device.poll(wgpu::PollType::Poll)
                && !self.poll_failure_reported
            {
                log::warn!("streaming upload staging poll failed: {error}");
                self.poll_failure_reported = true;
            }
            self.polled_since_submit = true;
        }
        let Some(size) =
            wgpu::BufferSize::new(align_up(data.len() as u64, wgpu::COPY_BUFFER_ALIGNMENT))
        else {
            return;
        };
        debug_assert_eq!(offset % wgpu::COPY_BUFFER_ALIGNMENT, 0);
        // An odd number of u16 triangles occupies 2 mod 4 bytes. Arena ranges
        // already reserve copy-aligned capacity; pad only the transfer, keeping
        // the index count and geometry unchanged.
        let mut destination = self
            .belt
            .write_buffer(&mut self.encoder, target, offset, size);
        destination.slice(..data.len()).copy_from_slice(data);
        destination
            .slice(data.len()..)
            .copy_from_slice(&[0; 4][..size.get() as usize - data.len()]);
        self.cpu_write_ns = self
            .cpu_write_ns
            .saturating_add(started.elapsed().as_nanos() as u64);
    }

    fn take_cpu_write_ns(&mut self) -> u64 {
        std::mem::take(&mut self.cpu_write_ns)
    }

    fn take_encoder(&mut self, device: &wgpu::Device) -> wgpu::CommandEncoder {
        std::mem::replace(&mut self.encoder, Self::create_encoder(device))
    }

    fn finish_and_recall_on_submit(&mut self, encoder: &wgpu::CommandEncoder) {
        self.belt.finish_and_recall_on_submit(encoder);
        self.polled_since_submit = false;
    }
}

// Resident allocations keep page indices until their last range is freed.
// Empty slots are reusable, but removing one page never moves another page.
// Dropping its buffers releases our ownership; command buffers retain their
// own references until GPU work completes. Do not call Buffer::destroy here.
struct ArenaPages<T> {
    slots: Vec<Option<(T, u64)>>,
    vacant: Vec<usize>,
    count: usize,
    capacity_bytes: u64,
}

impl<T> Default for ArenaPages<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            vacant: Vec::new(),
            count: 0,
            capacity_bytes: 0,
        }
    }
}

impl<T> ArenaPages<T> {
    fn insert(&mut self, page: T, capacity_bytes: u64) -> usize {
        let index = if let Some(index) = self.vacant.pop() {
            debug_assert!(self.slots[index].is_none());
            self.slots[index] = Some((page, capacity_bytes));
            index
        } else {
            let index = self.slots.len();
            self.slots.push(Some((page, capacity_bytes)));
            index
        };
        self.count += 1;
        self.capacity_bytes += capacity_bytes;
        index
    }

    fn remove(&mut self, index: usize) -> Option<T> {
        let (page, capacity_bytes) = self.slots.get_mut(index)?.take()?;
        self.vacant.push(index);
        self.count -= 1;
        self.capacity_bytes -= capacity_bytes;
        Some(page)
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = (usize, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(index, slot)| slot.as_mut().map(|(page, _)| (index, page)))
    }

    fn len(&self) -> usize {
        self.count
    }
}

impl<T> std::ops::Index<usize> for ArenaPages<T> {
    type Output = T;
    fn index(&self, index: usize) -> &Self::Output {
        &self.slots[index]
            .as_ref()
            .expect("resident allocation requires a live GPU page")
            .0
    }
}

impl<T> std::ops::IndexMut<usize> for ArenaPages<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.slots[index]
            .as_mut()
            .expect("resident allocation requires a live GPU page")
            .0
    }
}

fn index_stream_layout(world_bytes: u64, shadow_bytes: u64) -> (u64, u64) {
    let shadow_offset = align_up(world_bytes, wgpu::COPY_BUFFER_ALIGNMENT);
    let total = if shadow_bytes == 0 {
        world_bytes
    } else {
        shadow_offset + shadow_bytes
    };
    (shadow_offset, total)
}

struct MeshArenaPage {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    vertices: RangeAllocator,
    indices: RangeAllocator,
}

struct MeshArena {
    label: &'static str,
    vertex_stride: u64,
    pages: ArenaPages<MeshArenaPage>,
}

impl MeshArena {
    fn new(label: &'static str, vertex_stride: u64) -> Self {
        Self {
            label,
            vertex_stride,
            pages: ArenaPages::default(),
        }
    }

    fn allocate_and_upload(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut BufferUploadStaging,
        vertices: &[u8],
        indices: &[u8],
        shadow_indices: &[u8],
        index_alignment: u64,
    ) -> ArenaAllocation {
        let vertex_bytes = vertices.len() as u64;
        let (shadow_offset, index_bytes) =
            index_stream_layout(indices.len() as u64, shadow_indices.len() as u64);
        let allocation = self
            .try_allocate(vertex_bytes, index_bytes, index_alignment)
            .unwrap_or_else(|| {
                self.add_page(device, vertex_bytes, index_bytes);
                self.try_allocate(vertex_bytes, index_bytes, index_alignment)
                    .expect("new mesh arena page fits requested chunk")
            });
        let page = &self.pages[allocation.page];
        uploads.write_buffer(&page.vertex, allocation.vertex_offset, vertices);
        uploads.write_buffer(&page.index, allocation.index_offset, indices);
        if !shadow_indices.is_empty() {
            uploads.write_buffer(
                &page.index,
                allocation.index_offset + shadow_offset,
                shadow_indices,
            );
        }
        allocation
    }

    fn try_allocate(
        &mut self,
        vertex_bytes: u64,
        index_bytes: u64,
        index_alignment: u64,
    ) -> Option<ArenaAllocation> {
        for (page_index, page) in self.pages.iter_mut() {
            let Some(vertex_offset) = page.vertices.allocate(vertex_bytes, self.vertex_stride)
            else {
                continue;
            };
            if let Some(index_offset) = page.indices.allocate(index_bytes, index_alignment) {
                return Some(ArenaAllocation {
                    page: page_index,
                    vertex_offset,
                    vertex_bytes,
                    index_offset,
                    index_bytes,
                });
            }
            page.vertices.free(vertex_offset, vertex_bytes);
        }
        None
    }

    fn add_page(&mut self, device: &wgpu::Device, vertex_bytes: u64, index_bytes: u64) {
        let max = device.limits().max_buffer_size;
        let vertex_capacity = ARENA_VERTEX_PAGE_BYTES
            .max(align_up(vertex_bytes, self.vertex_stride))
            .min(max);
        let index_capacity = ARENA_INDEX_PAGE_BYTES
            .max(align_up(index_bytes, 4))
            .min(max);
        assert!(vertex_capacity >= vertex_bytes && index_capacity >= index_bytes);
        let vertex = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: vertex_capacity,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: index_capacity,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.pages.insert(
            MeshArenaPage {
                vertex,
                index,
                vertices: RangeAllocator::new(vertex_capacity),
                indices: RangeAllocator::new(index_capacity),
            },
            vertex_capacity + index_capacity,
        );
    }

    fn free(&mut self, allocation: ArenaAllocation) -> bool {
        let page = &mut self.pages[allocation.page];
        page.vertices
            .free(allocation.vertex_offset, allocation.vertex_bytes);
        page.indices
            .free(allocation.index_offset, allocation.index_bytes);
        if page.vertices.is_empty() && page.indices.is_empty() {
            drop(self.pages.remove(allocation.page));
            true
        } else {
            false
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VertexAllocation {
    page: usize,
    offset: u64,
    bytes: u64,
}

struct VertexArenaPage {
    buffer: wgpu::Buffer,
    vertices: RangeAllocator,
}

struct VertexArena {
    label: &'static str,
    stride: u64,
    pages: ArenaPages<VertexArenaPage>,
}

impl VertexArena {
    fn new(label: &'static str, stride: u64) -> Self {
        Self {
            label,
            stride,
            pages: ArenaPages::default(),
        }
    }

    fn allocate_and_upload(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut BufferUploadStaging,
        vertices: &[u8],
    ) -> VertexAllocation {
        let bytes = vertices.len() as u64;
        let allocation = self.try_allocate(bytes).unwrap_or_else(|| {
            let capacity = LIGHT_ARENA_PAGE_BYTES
                .max(align_up(bytes, self.stride))
                .min(device.limits().max_buffer_size);
            assert!(capacity >= bytes);
            self.pages.insert(
                VertexArenaPage {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(self.label),
                        size: capacity,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    vertices: RangeAllocator::new(capacity),
                },
                capacity,
            );
            self.try_allocate(bytes)
                .expect("new vertex arena page fits requested allocation")
        });
        uploads.write_buffer(
            &self.pages[allocation.page].buffer,
            allocation.offset,
            vertices,
        );
        allocation
    }

    fn try_allocate(&mut self, bytes: u64) -> Option<VertexAllocation> {
        self.pages.iter_mut().find_map(|(page, arena)| {
            arena
                .vertices
                .allocate(bytes, self.stride)
                .map(|offset| VertexAllocation {
                    page,
                    offset,
                    bytes,
                })
        })
    }

    fn free(&mut self, allocation: VertexAllocation) -> bool {
        let page = &mut self.pages[allocation.page];
        page.vertices.free(allocation.offset, allocation.bytes);
        if page.vertices.is_empty() {
            drop(self.pages.remove(allocation.page));
            true
        } else {
            false
        }
    }
}

pub struct CellGpu {
    upload_generation: u64,
    horizon: vearth_core::lod::CellHorizon,
    pub chunks: Vec<ChunkGpu>,
    lights: Option<NightLightGpu>,
    trees: Vec<TreeInstanceGpu>,
    trees_bound: Option<(DVec3, f64)>,
    impostor_handle: Option<crate::tree_impostor::ImpostorArenaHandle>,
    impostor_profiles_mask: u64,
    ground_cover_handle: Option<crate::ground_cover::GroundCoverArenaHandle>,
    ground_cover_bound: Option<(DVec3, f64)>,
    /// CPU-resident immutable descriptors used to build procedural flora draws.
    flora: Vec<FloraCell>,
    flora_frame: Option<FloraFrameGpu>,
    /// Conservative ECEF bounding sphere of all non-water, non-detail,
    /// non-landmark chunks in this cell for fast planar extra-draw rejection.
    planar_extra_bound: Option<(DVec3, f64)>,
}

#[derive(Clone, Copy)]
struct TreeInstanceGpu {
    profile: TreeProfileId,
    basis: DMat3,
    origin: DVec3,
    height_m: f32,
    color_scale: f32,
    rnd: f32,
}

struct TreeAssetGpu {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    lod_indices: [std::ops::Range<u32>; 3],
    index_format: wgpu::IndexFormat,
    height_m: f32,
    radius_m: f32,
    ready_at: Instant,
}

enum TreeAssetState {
    Pending,
    Ready(TreeAssetGpu),
}

struct BuiltTreeAsset {
    profile: TreeProfileId,
    vertices: Vec<SurfaceVertex>,
    indices: BuiltTreeIndices,
    lod_indices: [std::ops::Range<u32>; 3],
    height_m: f32,
    radius_m: f32,
}

enum BuiltTreeIndices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

fn build_tree_asset(profile: TreeProfileId) -> BuiltTreeAsset {
    let mut mesh = vearth_core::mesh::MeshBuffers::default();
    let mut height_m = 0.0_f32;
    let mut radius_m = 0.0_f32;
    let lod_indices = std::array::from_fn(|lod| {
        let asset = vearth_gen::tree_mesh::build_tree_mesh(profile, lod as u8);
        if lod == 0 {
            height_m = asset.height_m;
        }
        radius_m = radius_m.max(asset.radius_m);
        let first_vertex = mesh.vertices.len() as u32;
        let first_index = mesh.indices.len() as u32;
        mesh.vertices.extend(asset.mesh.vertices);
        mesh.indices
            .extend(asset.mesh.indices.into_iter().map(|i| i + first_vertex));
        first_index..mesh.indices.len() as u32
    });
    let indices = match pack_indices_u16(&mesh.indices) {
        Some(indices) => BuiltTreeIndices::U16(indices),
        None => BuiltTreeIndices::U32(mesh.indices),
    };
    BuiltTreeAsset {
        profile,
        vertices: mesh.vertices,
        indices,
        lod_indices,
        height_m,
        radius_m,
    }
}

struct NightLightGpu {
    allocation: VertexAllocation,
    vertex_count: u32,
    model: DMat4,
    axes: [DVec3; 3],
    bound_center: DVec3,
    bound_radius: f64,
}

fn night_light_cell_can_contribute(
    enabled: bool,
    lighting: Lighting,
    bound_center: DVec3,
    bound_radius: f64,
) -> bool {
    if !enabled {
        return false;
    }
    // Every proxy center lies inside this ECEF sphere. Bound its smallest
    // solar dot product before normalizing, using the largest possible radius
    // from Earth's center. The shader is exactly dark at sine >= 0.07; 0.08
    // leaves a conservative margin for camera-relative f32 transforms.
    // A cell crossing the terminator remains admitted even in a daytime view.
    let minimum_solar_projection = bound_center.dot(lighting.direction_ecef) - bound_radius;
    let maximum_geocentric_radius = bound_center.length() + bound_radius;
    minimum_solar_projection <= 0.08 * maximum_geocentric_radius
}

/// One pre-uploaded player or marker mesh. Player UVs use a separate stream
/// so the shared world/shadow position format retains its existing stride.
struct PlayerPartGpu {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    uvbuf: Option<wgpu::Buffer>,
    vertex_bytes: u64,
    index_bytes: u64,
    index_count: u32,
}

/// Normalized flight inputs for continuously varying engine presentation.
#[derive(Clone, Copy)]
pub struct VehicleEffects {
    pub kind: crate::vehicles::VehicleKind,
    pub throttle: f32,
    pub boost: f32,
}

/// The player drawn this frame, using a rebased f64 model and normal frame.
pub struct PlayerDraw {
    pub model: DMat4,
    pub axes: [DVec3; 3],
    pub parts: Vec<usize>,
    pub effects: Option<VehicleEffects>,
}

/// GPU mesh residency. Byte totals are live mesh payloads inside the arenas;
/// buffer counts are physical arena pages plus standalone player/light
/// buffers. Opaque driver overhead and non-mesh resources are excluded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMeshStats {
    pub world_cells: usize,
    pub world_chunks: usize,
    pub player_parts: usize,
    pub vertex_buffers: usize,
    pub index_buffers: usize,
    pub vertex_bytes: u64,
    pub index_bytes: u64,
    /// The share of `vertex_bytes + index_bytes` held by player-model parts.
    pub player_bytes: u64,
    /// Owned terrain/light arena buffer capacities, including free ranges.
    /// This excludes standalone assets and driver-retained in-flight buffers;
    /// it is allocation capacity rather than measured physical GPU memory.
    pub arena_capacity_bytes: u64,
    /// Visual descriptor residency is reported beside mesh residency but is
    /// CPU memory and deliberately excluded from `total_bytes()`.
    pub flora_cells: usize,
    pub flora_descriptor_bytes: u64,
}

impl GpuMeshStats {
    pub fn buffer_count(self) -> usize {
        self.vertex_buffers + self.index_buffers
    }

    pub fn total_bytes(self) -> u64 {
        self.vertex_bytes + self.index_bytes
    }

    fn add_world_cell(&mut self, footprint: MeshFootprint) {
        self.world_cells += 1;
        self.world_chunks += footprint.chunks;
        self.vertex_buffers += footprint.vertex_buffers;
        self.index_buffers += footprint.index_buffers;
        self.vertex_bytes += footprint.vertex_bytes;
        self.index_bytes += footprint.index_bytes;
        self.flora_cells += footprint.flora_cells;
        self.flora_descriptor_bytes += footprint.flora_descriptor_bytes;
    }

    fn remove_world_cell(&mut self, footprint: MeshFootprint) {
        self.world_cells -= 1;
        self.world_chunks -= footprint.chunks;
        self.vertex_buffers -= footprint.vertex_buffers;
        self.index_buffers -= footprint.index_buffers;
        self.vertex_bytes -= footprint.vertex_bytes;
        self.index_bytes -= footprint.index_bytes;
        self.flora_cells -= footprint.flora_cells;
        self.flora_descriptor_bytes -= footprint.flora_descriptor_bytes;
    }

    /// Bytes of world cells, which the resident index accounts for.
    pub fn world_bytes(self) -> u64 {
        self.total_bytes() - self.player_bytes
    }

    fn add_player_parts(&mut self, footprint: MeshFootprint) {
        self.player_bytes += footprint.total_bytes();
        self.player_parts += footprint.chunks;
        self.vertex_buffers += footprint.vertex_buffers;
        self.index_buffers += footprint.index_buffers;
        self.vertex_bytes += footprint.vertex_bytes;
        self.index_bytes += footprint.index_bytes;
    }

    fn remove_player_parts(&mut self, footprint: MeshFootprint) {
        self.player_bytes -= footprint.total_bytes();
        self.player_parts -= footprint.chunks;
        self.vertex_buffers -= footprint.vertex_buffers;
        self.index_buffers -= footprint.index_buffers;
        self.vertex_bytes -= footprint.vertex_bytes;
        self.index_bytes -= footprint.index_bytes;
    }
}

/// Mesh uploads admitted since the preceding render call. This makes burst
/// size visible to frame telemetry without changing `upload_cell`'s API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuUploadStats {
    pub world_cells: usize,
    pub world_chunks: usize,
    pub player_parts: usize,
    pub vertex_buffers: usize,
    pub index_buffers: usize,
    pub vertex_bytes: u64,
    pub index_bytes: u64,
    /// CPU time spent packing/validating upload payloads and resident records.
    pub preparation_ns: u64,
    /// CPU enqueue/staging time spent in upload calls (not GPU execution).
    pub queue_upload_ns: u64,
}

impl GpuUploadStats {
    pub fn buffer_count(self) -> usize {
        self.vertex_buffers + self.index_buffers
    }

    pub fn total_bytes(self) -> u64 {
        self.vertex_bytes + self.index_bytes
    }

    fn record_world_cell(&mut self, footprint: MeshFootprint) {
        self.world_cells += 1;
        self.world_chunks += footprint.chunks;
        self.vertex_buffers += footprint.vertex_buffers;
        self.index_buffers += footprint.index_buffers;
        self.vertex_bytes += footprint.vertex_bytes;
        self.index_bytes += footprint.index_bytes;
    }

    fn record_player_parts(&mut self, footprint: MeshFootprint) {
        self.player_parts += footprint.chunks;
        self.vertex_buffers += footprint.vertex_buffers;
        self.index_buffers += footprint.index_buffers;
        self.vertex_bytes += footprint.vertex_bytes;
        self.index_bytes += footprint.index_bytes;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MeshFootprint {
    chunks: usize,
    vertex_buffers: usize,
    index_buffers: usize,
    vertex_bytes: u64,
    index_bytes: u64,
    flora_cells: usize,
    flora_descriptor_bytes: u64,
}

impl MeshFootprint {
    fn total_bytes(self) -> u64 {
        self.vertex_bytes + self.index_bytes
    }

    fn from_chunks(chunks: &[ChunkGpu]) -> Self {
        MeshFootprint {
            chunks: chunks.len(),
            // Terrain allocations share arena pages; page buffer creation is
            // accounted separately when an arena grows.
            vertex_buffers: 0,
            index_buffers: 0,
            vertex_bytes: chunks.iter().map(|c| c.vertex_bytes).sum(),
            index_bytes: chunks.iter().map(|c| c.index_bytes).sum(),
            flora_cells: 0,
            flora_descriptor_bytes: 0,
        }
    }

    fn from_cell(cell: &CellGpu) -> Self {
        let mut footprint = Self::from_chunks(&cell.chunks);
        footprint.flora_cells = cell.flora.len();
        footprint.flora_descriptor_bytes =
            (cell.flora.capacity() * std::mem::size_of::<FloraCell>()) as u64;
        if let Some(lights) = &cell.lights {
            // Light allocations share arena pages; page creation is counted
            // separately when the arena grows.
            footprint.vertex_bytes += lights.allocation.bytes;
        }
        footprint
    }

    fn from_player_parts(parts: &[PlayerPartGpu]) -> Self {
        MeshFootprint {
            chunks: parts.len(),
            vertex_buffers: parts.len() + parts.iter().filter(|part| part.uvbuf.is_some()).count(),
            index_buffers: parts.len(),
            vertex_bytes: parts.iter().map(|p| p.vertex_bytes).sum(),
            index_bytes: parts.iter().map(|p| p.index_bytes).sum(),
            flora_cells: 0,
            flora_descriptor_bytes: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DrawAdmission {
    world: usize,
    player: usize,
    dropped_world: usize,
    dropped_player: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum WorldSurfaceSpec {
    General,
    TerrainOnly,
    TerrainBaked,
    ArchOnly,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ArenaBatch {
    opaque: bool,
    rare_surfaces: bool,
    spec: WorldSurfaceSpec,
    packed: bool,
    indices_u16: bool,
    landmark: bool,
    page: usize,
    command_start: usize,
    command_count: u32,
    min_distance_sq: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShadowArenaBatch {
    cascade: usize,
    packed: bool,
    indices_u16: bool,
    page: usize,
    command_start: usize,
    command_count: u32,
}

/// Landmark pipeline, rare-surface shading, specialization (`General` /
/// `TerrainOnly` / `ArchOnly`), packed vertices, u16 indices and arena page.
type WorldGroupKey = (bool, bool, WorldSurfaceSpec, bool, bool, usize);

#[derive(Clone, Copy)]
struct WorldDrawRange<'a> {
    chunk: &'a ChunkGpu,
    slot: u32,
    landmark_pipeline: bool,
    opaque_pipeline: bool,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    distance_sq: f64,
    fade: f32,
    bound_center: DVec3,
    bound_radius: f64,
}

fn submitted_material_indices(draws: &[WorldDrawRange<'_>]) -> MaterialIndexCounts {
    let mut result = MaterialIndexCounts::default();
    for draw in draws {
        let end = draw.first_index + draw.index_count;
        let mut counted = 0u64;
        for range in &draw.chunk.material_ranges {
            if range.first_index >= draw.first_index && range.first_index + range.index_count <= end
            {
                for &(material, count) in &range.counts {
                    result.0[usize::from(material)] += u64::from(count);
                    counted += u64::from(count);
                }
            }
        }
        debug_assert_eq!(counted, u64::from(draw.index_count));
    }
    result
}

fn opaque_world_eligible(chunk: &ChunkGpu, fade: f32) -> bool {
    // Equality also excludes NaN/infinite fades; every transition retains
    // the original complementary screen-door coverage path.
    fade == 1.0 && !chunk.has_calibration_landmark && !chunk.has_fragment_feedback
}

fn append_world_draw_ranges<'a>(
    out: &mut Vec<WorldDrawRange<'a>>,
    chunk: &'a ChunkGpu,
    slot: u32,
    landmark_pipeline: bool,
    opaque_pipeline: bool,
    range_visible: impl FnMut(&RenderIndexRange) -> bool,
) {
    append_index_draw_ranges(
        out,
        chunk,
        slot,
        landmark_pipeline,
        opaque_pipeline,
        0,
        chunk.index_count,
        &chunk.ranges,
        range_visible,
    );
}

fn append_shadow_draw_ranges<'a>(
    out: &mut Vec<WorldDrawRange<'a>>,
    chunk: &'a ChunkGpu,
    slot: u32,
    cascade: &SunShadowCascade,
    range_visible: impl FnMut(&RenderIndexRange) -> bool,
) {
    if let Some(shadow) = &chunk.shadow
        && shadow_proxy_resolved(cascade.radius_m, shadow.max_deviation_m)
    {
        append_index_draw_ranges(
            out,
            chunk,
            slot,
            chunk.has_calibration_landmark,
            false,
            shadow.first_index,
            shadow.index_count,
            &shadow.ranges,
            range_visible,
        );
    } else {
        append_world_draw_ranges(
            out,
            chunk,
            slot,
            chunk.has_calibration_landmark,
            false,
            range_visible,
        );
    }
}

fn append_index_draw_ranges<'a>(
    out: &mut Vec<WorldDrawRange<'a>>,
    chunk: &'a ChunkGpu,
    slot: u32,
    landmark_pipeline: bool,
    opaque_pipeline: bool,
    first_index: u32,
    index_count: u32,
    ranges: &[RenderIndexRange],
    mut range_visible: impl FnMut(&RenderIndexRange) -> bool,
) {
    if index_count == 0 {
        return;
    }
    if ranges.is_empty() {
        out.push(WorldDrawRange {
            chunk,
            slot,
            landmark_pipeline,
            opaque_pipeline,
            first_index,
            index_count,
            base_vertex: 0,
            distance_sq: 0.0,
            fade: 1.0,
            bound_center: chunk.bound_center,
            bound_radius: chunk.bound_radius,
        });
        return;
    }
    let first_draw = out.len();
    for range in ranges {
        if !range_visible(range) {
            continue;
        }
        let offset = first_index + range.first_index;
        let rc = DVec3::from_array(range.bounds.center_ecef);
        let rr = range.bounds.radius_m;
        // Neighboring visible spans can share one command. This preserves
        // index order and never bridges a rejected spatial range.
        if out.len() > first_draw
            && let Some(last) = out.last_mut()
            && last.first_index + last.index_count == offset
        {
            last.index_count += range.index_count;
            // Expand bounding sphere to enclose both merged ranges.
            let delta = rc - last.bound_center;
            let dist = delta.length();
            if dist + rr > last.bound_radius {
                if dist + last.bound_radius <= rr {
                    last.bound_center = rc;
                    last.bound_radius = rr;
                } else {
                    let new_r = 0.5 * (dist + last.bound_radius + rr);
                    if dist > 1e-6 {
                        last.bound_center += delta * ((new_r - last.bound_radius) / dist);
                    }
                    last.bound_radius = new_r;
                }
            }
        } else {
            out.push(WorldDrawRange {
                chunk,
                slot,
                landmark_pipeline,
                opaque_pipeline,
                first_index: offset,
                index_count: range.index_count,
                base_vertex: 0,
                distance_sq: 0.0,
                fade: 1.0,
                bound_center: rc,
                bound_radius: rr,
            });
        }
    }
}

fn build_world_indirect_batches(
    grouped: BTreeMap<WorldGroupKey, Vec<WorldDrawRange<'_>>>,
    command_capacity: usize,
    full_stride: u64,
    packed_stride: u64,
    cam_pos: DVec3,
) -> (
    Vec<wgpu::util::DrawIndexedIndirectArgs>,
    Vec<crate::hiz_cull::WorldDrawBoundGpu>,
    Vec<ArenaBatch>,
    u64,
) {
    let mut commands = Vec::with_capacity(command_capacity);
    let mut bounds = Vec::with_capacity(command_capacity);
    let mut batches: Vec<ArenaBatch> = Vec::with_capacity(grouped.len());
    let mut opaque_indices = 0;
    for ((landmark, rare_surfaces, spec, packed, indices_u16, page), draws) in grouped {
        let first_batch = batches.len();
        let stride = if packed { packed_stride } else { full_stride };
        let index_stride = if indices_u16 { 2 } else { 4 };
        for draw in draws {
            let command_start = commands.len();
            commands.push(wgpu::util::DrawIndexedIndirectArgs {
                index_count: draw.index_count,
                instance_count: 1,
                first_index: (draw.chunk.allocation.index_offset / index_stride) as u32
                    + draw.first_index,
                base_vertex: (draw.chunk.allocation.vertex_offset / stride) as i32
                    + draw.base_vertex,
                first_instance: draw.slot,
            });
            let rel = draw.bound_center - cam_pos;
            let always_visible = u32::from(!draw.opaque_pipeline || landmark);
            bounds.push(crate::hiz_cull::WorldDrawBoundGpu {
                center_radius: [
                    rel.x as f32,
                    rel.y as f32,
                    rel.z as f32,
                    draw.bound_radius as f32,
                ],
                flags_pad: [always_visible, 0, 0, 0],
            });
            opaque_indices += u64::from(draw.index_count) * u64::from(draw.opaque_pipeline);
            // Pipeline eligibility cannot reorder commands: only consecutive
            // runs inside the existing page/format group may be combined.
            if batches.len() > first_batch
                && let Some(last) = batches.last_mut()
                && last.opaque == draw.opaque_pipeline
            {
                last.command_count += 1;
                last.min_distance_sq = last.min_distance_sq.min(draw.distance_sq);
            } else {
                batches.push(ArenaBatch {
                    opaque: draw.opaque_pipeline,
                    rare_surfaces,
                    spec,
                    packed,
                    indices_u16,
                    landmark,
                    page,
                    command_start,
                    command_count: 1,
                    min_distance_sq: draw.distance_sq,
                });
            }
        }
    }
    (commands, bounds, batches, opaque_indices)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LightArenaBatch {
    page: usize,
    command_start: usize,
    command_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WaterArenaBatch {
    opaque: bool,
    ocean_fast: bool,
    packed: bool,
    indices_u16: bool,
    page: usize,
    command_start: usize,
    command_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PlanarArenaBatch {
    opaque: bool,
    packed: bool,
    indices_u16: bool,
    page: usize,
    command_start: usize,
    command_count: u32,
    min_distance_sq: f64,
}

const PLANAR_MIN_TOP_M: f64 = 2.0;
const PLANAR_LOW_TOP_M: f64 = 180.0;
const PLANAR_LOW_MAX_DIST_M: f64 = 4_600.0;
const PLANAR_PEAK_MAX_DIST_M: f64 = 11_000.0;
const PLANAR_MIN_ANGULAR_RADIUS: f64 = 0.011;
const PLANAR_MIN_ANGULAR_RADIUS_SQ: f64 = PLANAR_MIN_ANGULAR_RADIUS * PLANAR_MIN_ANGULAR_RADIUS;
const PLANAR_OPAQUE_CLEARANCE_M: f64 = 0.75;

/// Classifies a chunk for the planar reflection pass. Returns `None` when the
/// chunk is below/hugging the water plane, beyond the reflection distance cap,
/// or too small in the downsampled planar buffer. Returns `Some(true)` when
/// the chunk is fully opaque (`fade == 1.0`) and strictly above the waterline
/// clip margin, qualifying for discard-free `fs_planar_opaque` Early-Z/HSR.
fn classify_planar_chunk(
    signed_center: f64,
    bound_radius: f64,
    dist_sq: f64,
    fade: f32,
) -> Option<bool> {
    let top_above_plane = signed_center + bound_radius;
    if !(top_above_plane >= PLANAR_MIN_TOP_M) {
        return None;
    }
    let max_dist = if top_above_plane < PLANAR_LOW_TOP_M {
        PLANAR_LOW_MAX_DIST_M
    } else {
        PLANAR_PEAK_MAX_DIST_M
    };
    if dist_sq > max_dist * max_dist {
        return None;
    }
    if bound_radius * bound_radius < PLANAR_MIN_ANGULAR_RADIUS_SQ * dist_sq {
        return None;
    }
    let opaque = fade == 1.0 && signed_center - bound_radius > PLANAR_OPAQUE_CLEARANCE_M;
    Some(opaque)
}

/// Reserve scarce draw slots for the on-screen player, then fill the rest
/// with already-priority-ordered world chunks. Kept pure for boundary tests.
fn admit_draws(visible_world: usize, valid_player: usize) -> DrawAdmission {
    let player = valid_player.min(MAX_DRAWS);
    let world = visible_world.min(MAX_DRAWS - player);
    DrawAdmission {
        world,
        player,
        dropped_world: visible_world - world,
        dropped_player: valid_player - player,
    }
}

/// Per-bucket partition of unity for additive light LODs. A descendant's
/// transition alpha removes the same share from the ancestor bucket that
/// contains it. The descendant then contributes that share using its finer
/// distribution, avoiding the brightness surge a normal overlapping
/// additive crossfade would produce.
fn effective_light_fades(cell: CellId, alpha: f32, draws: &HashMap<CellId, f32>) -> [[f32; 4]; 4] {
    let mut remaining = [[1.0f32; 4]; 4];
    for (bz, row) in remaining.iter_mut().enumerate() {
        for (bx, value) in row.iter_mut().enumerate() {
            for shift in 1..=crate::streaming::MAX_STREAM_LEVEL.saturating_sub(cell.level) {
                let scale = 1u32 << shift;
                let ri = (((2 * bx + 1) as u32 * scale) / 8).min(scale - 1);
                let rz = (((2 * bz + 1) as u32 * scale) / 8).min(scale - 1);
                // Cell j increases with cube-face +v, while ChunkFrame local
                // +z is -v. Flip the sampled descendant row.
                let rj = scale - 1 - rz;
                let descendant = CellId {
                    face: cell.face,
                    level: cell.level + shift,
                    i: cell.i * scale + ri,
                    j: cell.j * scale + rj,
                };
                if let Some(descendant_alpha) = draws.get(&descendant) {
                    *value *= 1.0 - descendant_alpha.abs().clamp(0.0, 1.0);
                }
            }
        }
    }
    let alpha = alpha.abs().clamp(0.0, 1.0);
    remaining.map(|row| row.map(|uncovered| alpha * uncovered))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GpuTimings {
    pub(crate) total_ms: f64,
    pub(crate) shadow_ms: f64,
    pub(crate) sky_env_ms: f64,
    pub(crate) planar_refl_ms: f64,
    pub(crate) world_ms: f64,
    pub(crate) depth_resolve_ms: f64,
    pub(crate) flora_ms: Option<f64>,
    pub(crate) atmosphere_ms: f64,
    pub(crate) gtao_ms: f64,
    pub(crate) water_prep_ms: f64,
    pub(crate) cloud_march_ms: f64,
    pub(crate) cloud_composite_ms: f64,
    pub(crate) cloud_ms: f64,
    pub(crate) water_ms: f64,
    pub(crate) waterfall_ms: f64,
    pub(crate) precipitation_ms: f64,
    pub(crate) volumetric_ms: f64,
    pub(crate) taa_ms: f64,
    pub(crate) bloom_ms: f64,
    pub(crate) tonemap_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GpuTimingSample {
    pub(crate) id: u64,
    pub(crate) timings: GpuTimings,
}

/// Every decoded slot from one nonblocking collection. The readback ring is
/// the capacity bound; batches are returned with the render that collects them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GpuTimingBatch {
    samples: [Option<GpuTimingSample>; GPU_TIMING_RING_SIZE],
}

impl GpuTimingBatch {
    pub(crate) fn iter(&self) -> impl Iterator<Item = GpuTimingSample> + '_ {
        self.samples.iter().flatten().copied()
    }

    fn push(&mut self, sample: GpuTimingSample) {
        *self
            .samples
            .iter_mut()
            .find(|entry| entry.is_none())
            .expect("one collection cannot exceed the readback ring") = Some(sample);
    }
}

// Replay needs every valid completion, including IDs older than the HUD's
// latest value. Keep those delivery and presentation decisions independent.
fn accept_gpu_timing(
    latest_frame_id: &mut u64,
    latest: &mut Option<GpuTimings>,
    completed: Option<&mut GpuTimingBatch>,
    frame_id: u64,
    ticks: [u64; GPU_QUERY_COUNT as usize],
    active_mask: u32,
    period_ns: f64,
) {
    let newer = frame_id > *latest_frame_id;
    if !newer && completed.is_none() {
        return;
    }
    let Some(timings) = decode_gpu_timings(ticks, active_mask, period_ns) else {
        return;
    };
    if newer {
        *latest_frame_id = frame_id;
        *latest = Some(timings);
    }
    if let Some(completed) = completed {
        completed.push(GpuTimingSample {
            id: frame_id,
            timings,
        });
    }
}

// Pass-boundary intervals are latency, not additive exclusive GPU time. Metal
// measures render passes from vertex start to fragment end; those stages can
// overlap adjacent passes. Only total_ms spans the frame's critical path.
// Reject reversed timestamps after a device reset or malformed readback.
fn decode_gpu_timings(
    ticks: [u64; GPU_QUERY_COUNT as usize],
    active_mask: u32,
    period_ns: f64,
) -> Option<GpuTimings> {
    if !period_ns.is_finite() || period_ns <= 0.0 || active_mask == 0 {
        return None;
    }
    let pair_ticks = |pair: usize| -> Option<u64> {
        if active_mask & (1u32 << pair) == 0 {
            return Some(0);
        }
        ticks[pair * 2 + 1].checked_sub(ticks[pair * 2])
    };
    let shadow_ticks = pair_ticks(SHADOW_PAIR)?;
    let planar_refl_ticks = pair_ticks(PLANAR_REFL_PAIR)?;
    let world_ticks = pair_ticks(WORLD_PAIR)?;
    let atmosphere_ticks = pair_ticks(ATMOSPHERE_PAIR)?;
    let gtao_ticks = pair_ticks(GTAO_PAIR)?;
    let water_prep_ticks = pair_ticks(WATER_PREP_PAIR)?;
    let cloud_march_ticks = pair_ticks(CLOUD_MARCH_PAIR)?;
    let water_ticks = pair_ticks(WATER_PAIR)?;
    let waterfall_ticks = pair_ticks(WATERFALL_PAIR)?;
    let cloud_composite_ticks = pair_ticks(CLOUD_COMPOSITE_PAIR)?;
    let precipitation_ticks = pair_ticks(PRECIPITATION_PAIR)?;
    let volumetric_ticks = pair_ticks(VOLUMETRIC_PAIR)?;
    let taa_ticks = pair_ticks(TAA_PAIR)?;
    let bloom_ticks = pair_ticks(BLOOM_PAIR)?;
    let tone_ticks = pair_ticks(TONEMAP_PAIR)?;
    let sky_env_ticks = pair_ticks(SKY_ENV_PAIR)?;
    let depth_resolve_ticks = pair_ticks(DEPTH_RESOLVE_PAIR)?;
    let first_tick = (0..GPU_TIMING_PAIR_COUNT)
        .filter(|&pair| active_mask & (1u32 << pair) != 0)
        .map(|pair| ticks[pair * 2])
        .min()?;
    let last_tick = (0..GPU_TIMING_PAIR_COUNT)
        .filter(|&pair| active_mask & (1u32 << pair) != 0)
        .map(|pair| ticks[pair * 2 + 1])
        .max()?;
    let total_ticks = last_tick.checked_sub(first_tick)?;
    let to_ms = |duration: u64| duration as f64 * period_ns * 1e-6;
    Some(GpuTimings {
        total_ms: to_ms(total_ticks),
        shadow_ms: to_ms(shadow_ticks),
        sky_env_ms: to_ms(sky_env_ticks),
        planar_refl_ms: to_ms(planar_refl_ticks),
        world_ms: to_ms(world_ticks),
        depth_resolve_ms: to_ms(depth_resolve_ticks),
        // Apple GPUs expose pass boundaries, so flora sharing the world pass
        // has no independently measurable interval.
        flora_ms: None,
        atmosphere_ms: to_ms(atmosphere_ticks),
        gtao_ms: to_ms(gtao_ticks),
        water_prep_ms: to_ms(water_prep_ticks),
        cloud_march_ms: to_ms(cloud_march_ticks),
        cloud_composite_ms: to_ms(cloud_composite_ticks),
        cloud_ms: to_ms(cloud_march_ticks.saturating_add(cloud_composite_ticks)),
        water_ms: to_ms(water_ticks),
        waterfall_ms: to_ms(waterfall_ticks),
        precipitation_ms: to_ms(precipitation_ticks),
        volumetric_ms: to_ms(volumetric_ticks),
        taa_ms: to_ms(taa_ticks),
        bloom_ms: to_ms(bloom_ticks),
        tonemap_ms: to_ms(tone_ticks),
    })
}

/// Timestamp queries are useful only when both the feature and queue-timeline
/// query resolution are available. The latter keeps collection from stalling
/// the device's CPU timeline on downlevel adapters.
fn timestamp_query_feature(
    adapter_features: wgpu::Features,
    downlevel_flags: wgpu::DownlevelFlags,
) -> wgpu::Features {
    if adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY)
        && downlevel_flags.contains(wgpu::DownlevelFlags::NONBLOCKING_QUERY_RESOLVE)
    {
        wgpu::Features::TIMESTAMP_QUERY
    } else {
        wgpu::Features::empty()
    }
}

pub(crate) fn renderer_features(
    adapter_features: wgpu::Features,
    downlevel_flags: wgpu::DownlevelFlags,
) -> wgpu::Features {
    let indirect = if downlevel_flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION) {
        adapter_features & wgpu::Features::INDIRECT_FIRST_INSTANCE
    } else {
        wgpu::Features::empty()
    };
    let world_half = if WorldInterface::from_env() == WorldInterface::Half {
        adapter_features & wgpu::Features::SHADER_F16
    } else {
        wgpu::Features::empty()
    };
    // WebGPU guarantees one and four samples; two needs adapter support.
    let world_samples = if crate::world_aa::requested_samples() == 2 {
        adapter_features & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
    } else {
        wgpu::Features::empty()
    };
    timestamp_query_feature(adapter_features, downlevel_flags)
        | indirect
        | world_half
        | world_samples
}

fn surface_primitive_state(cull_backfaces: bool) -> wgpu::PrimitiveState {
    wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: cull_backfaces.then_some(wgpu::Face::Back),
        ..Default::default()
    }
}

struct GpuTimingSlot {
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame_id: u64,
    active_mask: u32,
}

/// A small asynchronous readback ring. A busy ring drops instrumentation for
/// that frame rather than making frame submission wait for the GPU.
struct GpuTiming {
    query_set: wgpu::QuerySet,
    slots: Vec<GpuTimingSlot>,
    timestamp_period_ns: f64,
    next_slot: usize,
    next_frame_id: u64,
    latest_frame_id: u64,
    latest: Option<GpuTimings>,
    capture_completed: bool,
    completed: Option<GpuTimingBatch>,
    map_failure_reported: bool,
    poll_failure_reported: bool,
}

impl GpuTiming {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }

        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("frame timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: GPU_QUERY_COUNT,
        });
        let slots = (0..GPU_TIMING_RING_SIZE)
            .map(|_| GpuTimingSlot {
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame timestamp resolve"),
                    size: GPU_QUERY_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame timestamp readback"),
                    size: GPU_QUERY_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(TIMING_IDLE)),
                frame_id: 0,
                active_mask: 0,
            })
            .collect();
        Some(GpuTiming {
            query_set,
            slots,
            timestamp_period_ns: queue.get_timestamp_period() as f64,
            next_slot: 0,
            next_frame_id: 1,
            latest_frame_id: 0,
            latest: None,
            capture_completed: false,
            completed: None,
            map_failure_reported: false,
            poll_failure_reported: false,
        })
    }

    fn prepare_frame(&mut self, device: &wgpu::Device) -> Option<usize> {
        if let Err(error) = device.poll(wgpu::PollType::Poll)
            && !self.poll_failure_reported
        {
            log::warn!("non-blocking GPU timestamp poll failed: {error}");
            self.poll_failure_reported = true;
        }
        self.completed = self.collect_ready();

        for offset in 0..self.slots.len() {
            let index = (self.next_slot + offset) % self.slots.len();
            let slot = &mut self.slots[index];
            if slot
                .state
                .compare_exchange(
                    TIMING_IDLE,
                    TIMING_PENDING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                slot.frame_id = self.next_frame_id;
                slot.active_mask = 0;
                self.next_frame_id += 1;
                self.next_slot = (index + 1) % self.slots.len();
                return Some(index);
            }
        }
        None
    }

    fn collect_ready(&mut self) -> Option<GpuTimingBatch> {
        let mut completed = self.capture_completed.then(GpuTimingBatch::default);
        for slot in &self.slots {
            match slot.state.load(Ordering::Acquire) {
                TIMING_READY => {
                    let mapped = match slot.readback.slice(..).get_mapped_range() {
                        Ok(mapped) => mapped,
                        Err(error) => {
                            slot.readback.unmap();
                            slot.state.store(TIMING_IDLE, Ordering::Release);
                            if !self.map_failure_reported {
                                log::warn!(
                                    "GPU timestamp readback range failed ({error}); later frames will retry"
                                );
                                self.map_failure_reported = true;
                            }
                            continue;
                        }
                    };
                    let mut ticks = [0u64; GPU_QUERY_COUNT as usize];
                    for (tick, bytes) in ticks.iter_mut().zip(mapped.chunks_exact(8)) {
                        *tick = u64::from_le_bytes(
                            bytes
                                .try_into()
                                .expect("timestamp chunks have exactly eight bytes"),
                        );
                    }
                    drop(mapped);
                    slot.readback.unmap();
                    accept_gpu_timing(
                        &mut self.latest_frame_id,
                        &mut self.latest,
                        completed.as_mut(),
                        slot.frame_id,
                        ticks,
                        slot.active_mask,
                        self.timestamp_period_ns,
                    );
                    slot.state.store(TIMING_IDLE, Ordering::Release);
                }
                TIMING_FAILED => {
                    slot.readback.unmap();
                    slot.state.store(TIMING_IDLE, Ordering::Release);
                    if !self.map_failure_reported {
                        log::warn!("GPU timestamp readback failed; later frames will retry");
                        self.map_failure_reported = true;
                    }
                }
                _ => {}
            }
        }
        completed
    }

    fn schedule_readback(&self, encoder: &wgpu::CommandEncoder, slot_index: usize) {
        let slot = &self.slots[slot_index];
        let state = Arc::clone(&slot.state);
        encoder.map_buffer_on_submit(&slot.readback, wgpu::MapMode::Read, .., move |result| {
            state.store(
                if result.is_ok() {
                    TIMING_READY
                } else {
                    TIMING_FAILED
                },
                Ordering::Release,
            );
        });
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FloraSuppressionReason {
    #[default]
    None,
    GlyphBudget,
    TriangleBudget,
    InstanceUploadBudget,
}

impl FloraSuppressionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GlyphBudget => "glyph_budget",
            Self::TriangleBudget => "triangle_budget",
            Self::InstanceUploadBudget => "instance_upload_budget",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloraRendererStats {
    /// CPU-resident descriptors, including cells outside the visible cut.
    pub resident_cells: usize,
    /// Unique descriptors surviving terrain-cut, horizon, frustum, and the
    /// 1.5 km geometry handoff, before hard-budget fallback.
    pub visible_cells: usize,
    pub visible_by_lod: [usize; FloraLod::COUNT],
    pub visible_by_archetype: [usize; vearth_gen::flora::FloraArchetype::COUNT],
    pub visible_by_calendar: [usize; vearth_gen::flora::CultivationCalendar::COUNT],
    pub visible_by_crop: [usize; vearth_gen::agriculture_catalog::CROP_TREATMENTS.len()],
    pub visible_by_registry: [usize; vearth_gen::flower_destinations::FLOWER_DESTINATION_COUNT],
    pub inferred_by_archetype: [usize; vearth_gen::flora::FloraArchetype::COUNT],
    /// Candidate slots submitted. Coverage and density can collapse a slot in
    /// the shader, but GPU work can never exceed this conservative count.
    pub glyphs: u32,
    pub glyphs_by_lod: [u32; FloraLod::COUNT],
    pub glyph_budget: u32,
    pub triangles: u64,
    pub triangles_by_lod: [u64; FloraLod::COUNT],
    /// Expected occupied candidates after descriptor coverage and authored
    /// density, before seasonal shader suppression.
    pub estimated_occupied_glyphs: f64,
    /// Expected rendered flower-head solids. Close/middle commercial glyphs
    /// intentionally carry two heads; aggregate LODs carry one volume.
    pub estimated_flower_heads: f64,
    /// Expected occupied annual-crop glyphs after coverage and authored
    /// density. Each glyph is one bounded procedural cluster.
    pub estimated_crop_clusters: f64,
    /// Conceptual plants represented by those clusters. This does not create
    /// CPU objects or GPU instances; it makes crop-density changes observable.
    pub estimated_crop_plant_equivalents: f64,
    pub nearest_visible_m: f64,
    pub farthest_visible_m: f64,
    pub draw_calls: usize,
    pub admitted_instances: usize,
    pub instance_upload_bytes: usize,
    pub instance_upload_budget_bytes: usize,
    pub cells_suppressed_by_glyph_budget: usize,
    pub cells_suppressed_by_triangle_budget: usize,
    pub cells_suppressed_by_upload_budget: usize,
    pub suppression_reason: FloraSuppressionReason,
    pub curated_destination_matches: usize,
    /// CPU time for culling, deterministic budget admission, packing, and
    /// topology/LOD grouping.
    pub cpu_preparation_ms: f64,
}

impl Default for FloraRendererStats {
    fn default() -> Self {
        Self {
            resident_cells: 0,
            visible_cells: 0,
            visible_by_lod: [0; FloraLod::COUNT],
            visible_by_archetype: [0; vearth_gen::flora::FloraArchetype::COUNT],
            visible_by_calendar: [0; vearth_gen::flora::CultivationCalendar::COUNT],
            visible_by_crop: [0; vearth_gen::agriculture_catalog::CROP_TREATMENTS.len()],
            visible_by_registry: [0; vearth_gen::flower_destinations::FLOWER_DESTINATION_COUNT],
            inferred_by_archetype: [0; vearth_gen::flora::FloraArchetype::COUNT],
            glyphs: 0,
            glyphs_by_lod: [0; FloraLod::COUNT],
            glyph_budget: 0,
            triangles: 0,
            triangles_by_lod: [0; FloraLod::COUNT],
            estimated_occupied_glyphs: 0.0,
            estimated_flower_heads: 0.0,
            estimated_crop_clusters: 0.0,
            estimated_crop_plant_equivalents: 0.0,
            nearest_visible_m: 0.0,
            farthest_visible_m: 0.0,
            draw_calls: 0,
            admitted_instances: 0,
            instance_upload_bytes: 0,
            instance_upload_budget_bytes: 0,
            cells_suppressed_by_glyph_budget: 0,
            cells_suppressed_by_triangle_budget: 0,
            cells_suppressed_by_upload_budget: 0,
            suppression_reason: FloraSuppressionReason::default(),
            curated_destination_matches: 0,
            cpu_preparation_ms: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameStats {
    /// Requested draw cells supplied by the streaming controller.
    pub requested_cells: usize,
    /// Requested cells present in GPU residency.
    pub resident_draw_cells: usize,
    /// Requested cells absent from GPU residency.
    pub missing_draw_cells: usize,
    /// Resident chunks considered before horizon/frustum culling.
    pub candidate_chunks: usize,
    /// Chunks surviving horizon and frustum culling, before capacity admission.
    pub visible_chunks: usize,
    /// World chunks submitted to the GPU.
    pub submitted_chunks: usize,
    /// Exact index and emitted-vertex populations in submitted world meshes.
    pub submitted_world_indices: u64,
    /// Optional material census of these exact admitted world index ranges.
    pub world_material_indices: Option<MaterialIndexCounts>,
    /// Submitted world indices by fragment pipeline; their sum is the total.
    pub opaque_world_indices: u64,
    pub feedback_world_indices: u64,
    pub submitted_world_vertices: u64,
    /// Contiguous pipeline runs within arena-page/vertex-format groups.
    /// With indirect support, each run is one CPU render-pass command.
    pub submitted_world_batches: usize,
    pub indirect_world_batches: bool,
    /// World chunks using the rare mixed landmark path and lossless u16
    /// index path respectively.
    pub submitted_landmark_chunks: usize,
    pub submitted_u16_index_chunks: usize,
    /// Exact ordinary + landmark per-draw bytes uploaded this frame.
    pub world_draw_upload_bytes: usize,
    /// Visible world chunks explicitly omitted because `MAX_DRAWS` was full.
    pub dropped_chunks: usize,
    /// Player parts omitted because `MAX_DRAWS` was full.
    pub dropped_player_parts: usize,
    /// Player-part indices that did not name an uploaded non-empty mesh.
    pub invalid_player_parts: usize,
    /// Uploaded non-empty player parts submitted this frame.
    pub submitted_player_parts: usize,
    /// Distinct physical trees admitted to the fine renderer. A tree with
    /// two complementary geometry LOD submissions is counted once.
    pub submitted_tree_instances: usize,
    /// Draw calls used to submit all admitted tree LOD representations.
    pub submitted_tree_batches: usize,
    pub tree_instancing_active: bool,
    /// Exact bytes written to the dedicated per-tree storage buffer.
    pub tree_instance_upload_bytes: usize,
    /// Submitted 8-view distant tree impostor instances and bytes uploaded this frame.
    pub submitted_tree_impostors: usize,
    pub impostor_upload_bytes: usize,
    /// Submitted procedural ground-cover tufts/boulders and bytes uploaded this frame.
    pub submitted_ground_cover_instances: usize,
    pub ground_cover_upload_bytes: usize,
    /// Independent night-light cell draws submitted/dropped at their own
    /// capacity boundary. A non-zero drop is a failed visual-continuity
    /// invariant even when the opaque world remains within its draw cap.
    pub submitted_light_cells: usize,
    pub submitted_light_batches: usize,
    pub dropped_light_cells: usize,
    /// Per-draw storage slots available to world chunks + player parts.
    pub draw_capacity: usize,
    /// Cumulative explicitly dropped draws since renderer creation.
    pub draw_overflow_total: u64,
    /// Whether the cached atmosphere depth bind group was rebuilt this frame.
    pub atmo_bind_group_rebuilt: bool,
    /// Exact logical bytes retained by the half-resolution cloud history.
    pub cloud_working_set_bytes: u64,
    /// Bounded directional-Sun shadow state and exact submitted population.
    pub sun_shadow_configured: bool,
    pub sun_shadow_active: bool,
    pub sun_shadow_cascades: usize,
    pub sun_shadow_updated_cascades: usize,
    pub sun_shadow_caster_chunks: usize,
    pub sun_shadow_caster_chunks_by_cascade: [usize; SUN_SHADOW_CASCADES],
    pub sun_shadow_caster_indices: u64,
    pub sun_shadow_caster_indices_by_cascade: [u64; SUN_SHADOW_CASCADES],
    pub sun_shadow_batches: usize,
    pub sun_shadow_capacity_drops: usize,
    pub sun_shadow_working_set_bytes: u64,
    pub cpu_sun_shadow_preparation_ms: f64,
    /// Monotonic id of the asynchronously collected GPU timestamp sample.
    /// Consumers can discard repeated values when rendering faster than the
    /// readback ring advances.
    pub gpu_timing_sample_id: Option<u64>,
    /// All valid completions collected by this render when explicitly enabled.
    /// Unlike the latest HUD sample, these IDs may arrive out of order.
    pub(crate) gpu_timing_completed: Option<GpuTimingBatch>,
    /// Timing slot issued for this render. Join a future completed sample with
    /// this ID; neither ID is a presentation or replay frame number.
    pub gpu_timing_issued_id: Option<u64>,
    /// Latest asynchronously collected GPU duration spanning active passes.
    /// `None` means timestamps are unsupported or not ready yet.
    pub gpu_total_ms: Option<f64>,
    /// Latest asynchronously collected Sun-shadow depth-pass duration.
    pub gpu_shadow_ms: Option<f64>,
    /// Latest asynchronously collected sky environment cubemap update duration.
    pub gpu_sky_env_ms: Option<f64>,
    /// Latest asynchronously collected quarter-res planar water reflection duration.
    pub gpu_planar_refl_ms: Option<f64>,
    /// Latest asynchronously collected combined world/flora render-pass duration.
    pub gpu_world_ms: Option<f64>,
    /// Latest asynchronously collected MSAA world depth-resolve duration.
    pub gpu_depth_resolve_ms: Option<f64>,
    /// Unavailable independently: procedural flora is included in `gpu_world_ms`.
    pub gpu_flora_ms: Option<f64>,
    /// Latest asynchronously collected atmosphere render-pass duration.
    pub gpu_atmosphere_ms: Option<f64>,
    /// Latest asynchronously collected half-res GTAO + contact shadows duration.
    pub gpu_gtao_ms: Option<f64>,
    /// Latest asynchronously collected water depth snapshot + Hi-Z pyramid duration.
    pub gpu_water_prep_ms: Option<f64>,
    /// Latest asynchronously collected cloud march + half-res history resolve duration.
    pub gpu_cloud_march_ms: Option<f64>,
    /// Latest asynchronously collected full-res cloud upscale/composite duration.
    pub gpu_cloud_composite_ms: Option<f64>,
    /// Latest asynchronously collected global cloud-shell duration (march + resolve + composite).
    pub gpu_cloud_ms: Option<f64>,
    /// Latest asynchronously collected dedicated physical water pass duration.
    pub gpu_water_ms: Option<f64>,
    /// Latest asynchronously collected animated 3D waterfalls pass duration.
    pub gpu_waterfall_ms: Option<f64>,
    /// Latest asynchronously collected near-precipitation duration.
    pub gpu_precipitation_ms: Option<f64>,
    /// Latest asynchronously collected quarter-res volumetric god-rays duration.
    pub gpu_volumetric_ms: Option<f64>,
    /// Latest asynchronously collected TAA compute resolve duration.
    pub gpu_taa_ms: Option<f64>,
    /// Latest asynchronously collected HDR bloom pyramid duration.
    pub gpu_bloom_ms: Option<f64>,
    /// Latest asynchronously collected tone-map, grading, and saturation duration.
    pub gpu_tonemap_ms: Option<f64>,
    /// Mesh uploads since the preceding render call.
    pub uploads: GpuUploadStats,
    /// Exact mesh-buffer residency at submission time.
    pub mesh: GpuMeshStats,
    pub flora: FloraRendererStats,
    /// Independently measured render-thread preparation stages.
    pub cpu_visibility_ms: f64,
    pub cpu_world_draw_construction_ms: f64,
    pub cpu_sorting_ms: f64,
    pub cpu_uniform_construction_ms: f64,
    pub cpu_grouping_ms: f64,
    pub cpu_indirect_construction_ms: f64,
    pub upload_preparation_ms: f64,
    pub queue_upload_ms: f64,
    /// Legacy alias for `submitted_chunks`.
    pub draws: usize,
    pub culled: usize,
    /// Chunks skipped by the draw-time behind-the-planet test.
    pub culled_horizon: usize,
    /// Submitted ordinary and landmark surface triangles, excluding trees,
    /// flora, sky, player parts and effects.
    pub world_triangles: u64,
    /// Submitted tree geometry, including both representations during a fade.
    pub tree_triangles: u64,
    pub triangles: u64,
}

const BLOOM_MIPS: usize = 5;

struct BloomTargets {
    _textures: [wgpu::Texture; BLOOM_MIPS],
    views: [wgpu::TextureView; BLOOM_MIPS],
    prefilter_bgs: [wgpu::BindGroup; 2],
    mip_bgs: [wgpu::BindGroup; BLOOM_MIPS],
}

/// Half-resolution GTAO + screen-space contact shadow compute & apply targets.
struct GtaoTargets {
    _raw_tex: wgpu::Texture,
    _tex: wgpu::Texture,
    width: u32,
    height: u32,
    compute_bg: wgpu::BindGroup,
    blur_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
}

/// Quarter-resolution volumetric god-ray / crepuscular light shaft targets.
struct VolumetricTargets {
    _raw_tex: wgpu::Texture,
    _tex: wgpu::Texture,
    width: u32,
    height: u32,
    rays_bg: wgpu::BindGroup,
    blur_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
}

const TAA_HALTON_SAMPLES: usize = 8;
const AMBIENT_MOTE_INSTANCES: u32 = 256;
const AMBIENT_BIRD_INSTANCES: u32 = 32;
const AMBIENT_LIFE_MAX_ALT_M: f64 = 1_800.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TaaUniform {
    unjittered_view_proj: [f32; 16],
    prev_unjittered_view_proj: [f32; 16],
    inv_jittered_view_proj: [f32; 16],
    /// xyz = current camera ECEF - previous camera ECEF, w = history_valid (1.0 or 0.0)
    camera_to_prev_valid: [f32; 4],
    /// xy = current NDC jitter, zw = 1.0 / width, 1.0 / height
    jitter_inv_size: [f32; 4],
}

#[derive(Clone, Copy)]
struct TaaHistoryState {
    camera_ecef: DVec3,
    view_rot: DMat4,
    unjittered_view_proj: DMat4,
}

/// Full-resolution ping-pong history targets for 1080p history-clamped TAA.
struct TaaTargets {
    _history_textures: [wgpu::Texture; 2],
    history_views: [wgpu::TextureView; 2],
    resolve_bgs: [wgpu::BindGroup; 2],
    read_index: usize,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AmbientLifeUniform {
    /// xyz = local East unit vector in ECEF, w = solar_alt_rad
    east_solar: [f32; 4],
    /// xyz = local North unit vector in ECEF, w = local_agl_m
    north_agl: [f32; 4],
    /// xyz = local Up unit vector in ECEF, w = mote_land_density [0..1]
    up_mote_density: [f32; 4],
    /// xyz = camera ECEF modulo 4096 m, w = cam_alt_m modulo 22 m
    cam_mod_alt: [f32; 4],
    /// x = local_agl_m (for bird band placement), y = time_s, zw = reserved
    params: [f32; 4],
}

fn halton_radical_inverse(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let base_f = f64::from(base);
    while index > 0 {
        f /= base_f;
        r += f * f64::from(index % base);
        index /= base;
    }
    r
}

/// Halton(2, 3) sub-pixel projection jitter centered to `[-0.5, +0.5]` px.
#[cfg_attr(not(test), allow(dead_code))]
fn taa_halton_jitter_px(frame_index: u32) -> [f64; 2] {
    let sample = (frame_index % TAA_HALTON_SAMPLES as u32) + 1;
    [
        halton_radical_inverse(sample, 2) - 0.5,
        halton_radical_inverse(sample, 3) - 0.5,
    ]
}

/// Per-viewport opaque scene snapshots, 7-mip conservative Hi-Z pyramid, and
/// half-resolution planar reflection targets for the dedicated physical water pass.
struct WaterTargets {
    scene_color_tex: wgpu::Texture,
    scene_color_view: wgpu::TextureView,
    _scene_depth_tex: wgpu::Texture,
    scene_depth_view: wgpu::TextureView,
    depth_copy_bg: wgpu::BindGroup,
    _scene_hiz_tex: wgpu::Texture,
    scene_hiz_view: wgpu::TextureView,
    hiz_width: u32,
    hiz_height: u32,
    hiz_mip_count: u32,
    hiz_base_bg: wgpu::BindGroup,
    hiz_down_bgs: Vec<(u32, u32, wgpu::BindGroup)>,
    _planar_refl_tex: wgpu::Texture,
    planar_refl_view: wgpu::TextureView,
    planar_refl_mip0_view: wgpu::TextureView,
    planar_down_bgs: Vec<(u32, u32, wgpu::BindGroup)>,
    _planar_refl_depth_tex: wgpu::Texture,
    planar_refl_depth_view: wgpu::TextureView,
    dummy_scene_bg: wgpu::BindGroup,
    cloud_scene_bgs: [Option<(wgpu::TextureView, wgpu::BindGroup)>; 2],
}

/// Cached full-resolution linear-light target and its tone-map binding.
/// Rebuilt when render dimensions or the caller's depth attachment change.
struct HdrTarget {
    multisample: Option<crate::world_aa::Targets>,
    width: u32,
    height: u32,
    display_width: u32,
    display_height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    water: WaterTargets,
    gtao: GtaoTargets,
    volumetric: VolumetricTargets,
    taa: TaaTargets,
    bloom: BloomTargets,
    tone_bgs: [wgpu::BindGroup; 2],
    depth: wgpu::TextureView,
}

struct SunShadowResources {
    _texture: wgpu::Texture,
    layer_views: [wgpu::TextureView; SUN_SHADOW_CASCADES],
    receiver_buf: wgpu::Buffer,
    receiver_bg: wgpu::BindGroup,
    pass_bufs: [wgpu::Buffer; SUN_SHADOW_CASCADES],
    pass_bgs: [wgpu::BindGroup; SUN_SHADOW_CASCADES],
    model_buf: wgpu::Buffer,
    model_bg: wgpu::BindGroup,
    full_pipeline: wgpu::RenderPipeline,
    player_pipeline: wgpu::RenderPipeline,
    packed_pipeline: wgpu::RenderPipeline,
    indirect_buf: wgpu::Buffer,
    configured: bool,
    working_set_bytes: u64,
    /// Stable regional origin for light-space texel snapping. It is rebased
    /// only after regional travel/teleport, never continuously with the camera.
    snap_anchors_ecef: [Option<DVec3>; SUN_SHADOW_CASCADES],
    rendered_cascades: [Option<SunShadowCascade>; SUN_SHADOW_CASCADES],
    receiver_culling: bool,
    rendered_receiver_support: [Option<ReceiverSupport>; SUN_SHADOW_CASCADES],
    receiver_recovery: [Option<SunShadowReceiverRecovery>; SUN_SHADOW_CASCADES],
    caster_populations: [SunShadowCasterPopulation; SUN_SHADOW_CASCADES],
    candidate_scratch: Vec<SunShadowCandidate>,
    update_frame: u64,
    active_last_frame: bool,
}

fn create_sun_shadow_receiver_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Sun shadow receiver"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<SunShadowU>() as u64
                    ),
                },
                count: None,
            },
        ],
    })
}

fn create_sun_shadow_resources(
    device: &wgpu::Device,
    receiver_bgl: &wgpu::BindGroupLayout,
    configured: bool,
) -> SunShadowResources {
    let texture_resolution = if configured { SUN_SHADOW_RESOLUTION } else { 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("two-cascade Sun shadow depth array"),
        size: wgpu::Extent3d {
            width: texture_resolution,
            height: texture_resolution,
            depth_or_array_layers: SUN_SHADOW_CASCADES as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SUN_SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("Sun shadow receiver array"),
        format: None,
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: None,
        aspect: wgpu::TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(SUN_SHADOW_CASCADES as u32),
    });
    let layer_views = std::array::from_fn(|index| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Sun shadow cascade layer"),
            format: None,
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: None,
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: index as u32,
            array_layer_count: Some(1),
        })
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Sun shadow comparison sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    let inactive_receiver = SunShadowU {
        light_view_proj_0: DMat4::IDENTITY.to_cols_array().map(|value| value as f32),
        light_view_proj_1: DMat4::IDENTITY.to_cols_array().map(|value| value as f32),
        splits: [0.0; 4],
        tuning: [1.0 / SUN_SHADOW_RESOLUTION as f32, 0.0, 0.0, 0.0],
        normal_bias: [0.0; 4],
    };
    let receiver_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Sun shadow receiver uniform"),
        contents: bytemuck::bytes_of(&inactive_receiver),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let receiver_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Sun shadow receiver"),
        layout: receiver_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&array_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: receiver_buf.as_entire_binding(),
            },
        ],
    });
    let pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Sun shadow pass"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<ShadowPassU>() as u64),
            },
            count: None,
        }],
    });
    let model_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Sun shadow models"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<ShadowModelU>() as u64),
            },
            count: None,
        }],
    });
    let identity_pass = ShadowPassU {
        light_view_proj: DMat4::IDENTITY.to_cols_array().map(|value| value as f32),
    };
    let pass_bufs = std::array::from_fn(|_| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sun shadow cascade pass uniform"),
            contents: bytemuck::bytes_of(&identity_pass),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    });
    let pass_bgs = std::array::from_fn(|index| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Sun shadow cascade pass"),
            layout: &pass_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: pass_bufs[index].as_entire_binding(),
            }],
        })
    });
    let model_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Sun shadow model transforms"),
        size: (MAX_SHADOW_MODELS * std::mem::size_of::<ShadowModelU>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Sun shadow model transforms"),
        layout: &model_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: model_buf.as_entire_binding(),
        }],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Sun shadow depth"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("shadow.wgsl"))),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Sun shadow depth"),
        bind_group_layouts: &[Some(&pass_bgl), Some(&model_bgl)],
        immediate_size: 0,
    });
    let depth_stencil = wgpu::DepthStencilState {
        format: SUN_SHADOW_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: Default::default(),
        bias: wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 2.5,
            clamp: 0.0,
        },
    };
    let full_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("full-float Sun shadow depth"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_full"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32],
            })],
        },
        fragment: None,
        primitive: surface_primitive_state(true),
        depth_stencil: Some(depth_stencil.clone()),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let player_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("two-sided player Sun shadow depth"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_full"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32],
            })],
        },
        fragment: None,
        primitive: surface_primitive_state(false),
        depth_stencil: Some(depth_stencil.clone()),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let packed_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("packed Sun shadow depth"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_packed"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<PackedSurfaceVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Uint32, 1 => Uint32],
            })],
        },
        fragment: None,
        primitive: surface_primitive_state(true),
        depth_stencil: Some(depth_stencil),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Sun shadow indirect draws"),
        size: (MAX_SHADOW_COMMANDS * std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>())
            as u64,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    SunShadowResources {
        _texture: texture,
        layer_views,
        receiver_buf,
        receiver_bg,
        pass_bufs,
        pass_bgs,
        model_buf,
        model_bg,
        full_pipeline,
        player_pipeline,
        packed_pipeline,
        indirect_buf,
        configured,
        working_set_bytes: if configured {
            SUN_SHADOW_WORKING_SET_BYTES
        } else {
            SUN_SHADOW_CASCADES as u64 * SUN_SHADOW_TEXEL_BYTES
        },
        snap_anchors_ecef: [None; SUN_SHADOW_CASCADES],
        rendered_cascades: [None; SUN_SHADOW_CASCADES],
        receiver_culling: vearth_platform::env::var("VEARTH_SHADOW_RECEIVER_CULL")
            .map_or(true, |value| value == "1"),
        rendered_receiver_support: [None; SUN_SHADOW_CASCADES],
        receiver_recovery: [None; SUN_SHADOW_CASCADES],
        caster_populations: std::array::from_fn(|_| SunShadowCasterPopulation::default()),
        candidate_scratch: Vec::new(),
        update_frame: 0,
        active_last_frame: false,
    }
}

struct CloudBuffer {
    _color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    _meta_texture: wgpu::Texture,
    meta_view: wgpu::TextureView,
    sample_bg: wgpu::BindGroup,
}

/// Ping-ponged half-resolution cloud radiance plus logarithmic depth metadata.
/// The sampled buffer is the preceding temporally resolved frame; the other
/// buffer receives the current integration and becomes history after submit.
struct CloudTargets {
    width: u32,
    height: u32,
    buffers: [CloudBuffer; 2],
    update_width: u32,
    update_height: u32,
    update: CloudBuffer,
    history_index: usize,
}

#[derive(Clone, Copy)]
struct CloudHistoryState {
    camera_ecef: DVec3,
    view_proj: DMat4,
    weather_time: f32,
    lightning_flash: f32,
    // The previous frame's inputs. A whole reset threshold crossed in one
    // frame is a discontinuity; gradual change shortens accumulation instead.
    weather: WeatherRenderState,
    lighting: Lighting,
}

fn cloud_target_dimensions(width: u32, height: u32) -> (u32, u32) {
    (width.max(1).div_ceil(2), height.max(1).div_ceil(2))
}

/// Exact logical allocation of the ping-ponged cloud color and metadata
/// textures. Backend row/heap alignment is intentionally not included.
pub fn cloud_working_set_bytes(width: u32, height: u32) -> u64 {
    let (width, height) = cloud_target_dimensions(width, height);
    let update_width = width.div_ceil(CLOUD_INTERLEAVE_SIZE);
    let update_height = height.div_ceil(CLOUD_INTERLEAVE_SIZE);
    let history_pixels = u64::from(width) * u64::from(height) * CLOUD_HISTORY_BUFFERS;
    let update_pixels = u64::from(update_width) * u64::from(update_height);
    (history_pixels + update_pixels) * (CLOUD_COLOR_BYTES_PER_PIXEL + CLOUD_META_BYTES_PER_PIXEL)
}

fn create_cloud_buffer(
    device: &wgpu::Device,
    sample_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    index: usize,
) -> CloudBuffer {
    let color_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(match index {
            0 => "half-resolution cloud color A",
            1 => "half-resolution cloud color B",
            _ => "interleaved cloud update color",
        }),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: CLOUD_COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let color_view = color_texture.create_view(&Default::default());
    let meta_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(match index {
            0 => "half-resolution cloud depth A",
            1 => "half-resolution cloud depth B",
            _ => "interleaved cloud update depth",
        }),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: CLOUD_META_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let meta_view = meta_texture.create_view(&Default::default());
    let sample_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(match index {
            0 => "sample cloud history A",
            1 => "sample cloud history B",
            _ => "sample interleaved cloud update",
        }),
        layout: sample_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&meta_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    CloudBuffer {
        _color_texture: color_texture,
        color_view,
        _meta_texture: meta_texture,
        meta_view,
        sample_bg,
    }
}

fn create_cloud_targets(
    device: &wgpu::Device,
    sample_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
) -> CloudTargets {
    let (width, height) = cloud_target_dimensions(width, height);
    let update_width = width.div_ceil(CLOUD_INTERLEAVE_SIZE);
    let update_height = height.div_ceil(CLOUD_INTERLEAVE_SIZE);
    CloudTargets {
        width,
        height,
        buffers: [
            create_cloud_buffer(device, sample_bgl, sampler, width, height, 0),
            create_cloud_buffer(device, sample_bgl, sampler, width, height, 1),
        ],
        update_width,
        update_height,
        update: create_cloud_buffer(device, sample_bgl, sampler, update_width, update_height, 2),
        history_index: 0,
    }
}

fn wrapped_weather_delta(current: f32, previous: f32) -> f32 {
    let mut delta = (current - previous).rem_euclid(65_536.0);
    if delta > 32_768.0 {
        delta -= 65_536.0;
    }
    delta
}

fn cloud_history_compatible(
    previous: CloudHistoryState,
    camera_ecef: DVec3,
    weather: WeatherRenderState,
    lighting: Lighting,
) -> bool {
    let elapsed = wrapped_weather_delta(weather.weather2[0], previous.weather_time);
    let old = previous.weather;
    previous.camera_ecef.distance(camera_ecef) <= 100_000.0
        && elapsed.abs() <= CLOUD_HISTORY_MAX_WEATHER_STEP_SECONDS
        // Cirrus and orbital clouds still read the modulo weather clock.
        && (weather.weather2[0] - previous.weather_time).abs() <= 32_768.0
        && (weather.weather2[1] - old.weather2[1]).abs() <= f32::EPSILON
        && (weather.weather3[3] - old.weather3[3]).abs() <= f32::EPSILON
        && (weather.surface[3] - old.surface[3]).abs() <= f32::EPSILON
        && cloud_appearance_step(old, weather, previous.lighting, lighting) < 1.0
}

/// Largest per-frame change in the inputs that shape cloud appearance, as a
/// fraction of the change that visibly outdates history.
fn cloud_appearance_step(
    old: WeatherRenderState,
    new: WeatherRenderState,
    old_light: Lighting,
    new_light: Lighting,
) -> f32 {
    let degrees = |a: DVec3, b: DVec3| a.dot(b).clamp(-1.0, 1.0).acos().to_degrees() as f32;
    let cover = (0..3)
        .map(|i| (new.weather5[i] - old.weather5[i]).abs())
        .fold(0.0, f32::max);
    [
        degrees(new_light.direction_ecef, old_light.direction_ecef),
        degrees(new_light.moon_direction_ecef, old_light.moon_direction_ecef),
        (new_light.moon_illumination - old_light.moon_illumination).abs() as f32 / 0.02,
        (new.weather3[0] - old.weather3[0]).abs() / 100.0,
        (new.weather3[1] - old.weather3[1]).abs() / 200.0,
        cover / 0.06,
        (new.weather1[3] - old.weather1[3]).abs() / 0.06,
        (new.weather0[1] - old.weather0[1]).abs() / 0.10,
        (new.surface[2] - old.surface[2]).abs() / 0.05,
        (new.weather6[0] - old.weather6[0]).abs() / 0.05,
        (new.weather0[2].max(120.0) / old.weather0[2].max(120.0) - 1.0).abs() / 0.20,
    ]
    .into_iter()
    .fold(0.0, f32::max)
}

/// History sample cap that keeps accumulated history within a quarter of a
/// visible appearance change, given that each texel refreshes every sixteen
/// frames. Normal time keeps the full 32 samples; 600x keeps very few.
fn cloud_history_sample_cap(appearance_step: f32) -> f32 {
    (0.25 / (16.0 * appearance_step.max(1e-6))).clamp(1.0, 32.0)
}

/// Every cloud tiling (four times a WGSL scale) divides this period, so
/// wrapping the accumulated drift shifts each pattern by whole tiles.
const CLOUD_DRIFT_PERIOD_M: f64 = 166_400.0;

/// The ENU wind at a position in ECEF, matching `cloud_common_wind`, so the
/// shader's history step equals the renderer's drift increment.
fn cloud_wind_ecef(position_ecef: DVec3, wind_enu: [f32; 4]) -> DVec3 {
    let up = position_ecef.normalize();
    let mut east = DVec3::Z.cross(up);
    if east.length_squared() < 1e-5 {
        east = DVec3::X.cross(up);
    }
    let east = east.normalize();
    let north = up.cross(east).normalize();
    east * f64::from(wind_enu[0]) + north * f64::from(wind_enu[1]) + up * f64::from(wind_enu[2])
}

/// Integrates the wind over simulated time. Wind times a clock jumps the whole
/// field whenever the wind changes; the integral stays continuous at any rate.
fn advance_cloud_drift(drift: DVec3, wind_ecef: DVec3, elapsed_seconds: f64) -> DVec3 {
    (drift + wind_ecef * elapsed_seconds).rem_euclid(DVec3::splat(CLOUD_DRIFT_PERIOD_M))
}

/// Surface-independent surface renderer + GPU residency.
pub struct Renderer {
    world_aa: crate::world_aa::WorldAa,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    rare_surfaces: SurfacePipelines,
    common_surfaces: SurfacePipelines,
    /// Same surface shading/depth path as terrain, but two-sided for small
    /// player meshes whose authored shells must remain readable from above.
    player_pipeline: wgpu::RenderPipeline,
    vehicle_effects: crate::vehicle_effects::VehicleEffectRenderer,
    landmark_pipeline: wgpu::RenderPipeline,
    packed_landmark_pipeline: wgpu::RenderPipeline,
    tree_pipeline: wgpu::RenderPipeline,
    tree_impostors: crate::tree_impostor::TreeImpostorSystem,
    ground_cover: crate::ground_cover::GroundCoverSystem,
    flora_pipeline: wgpu::RenderPipeline,
    sun_shadows: SunShadowResources,
    night_pipeline: wgpu::RenderPipeline,
    aurora_pipeline: wgpu::RenderPipeline,
    atmo_pipeline: wgpu::RenderPipeline,
    cloud_integrate_pipeline: wgpu::RenderPipeline,
    cloud_resolve_pipeline: wgpu::RenderPipeline,
    cloud_composite_pipeline: wgpu::RenderPipeline,
    precipitation_pipeline: wgpu::RenderPipeline,
    star_pipeline: wgpu::RenderPipeline,
    tone_pipeline: wgpu::RenderPipeline,
    tone_bgl: wgpu::BindGroupLayout,
    post_buf: wgpu::Buffer,
    post_bg: wgpu::BindGroup,
    hdr: Option<HdrTarget>,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_prefilter_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_upsample_pipeline: wgpu::RenderPipeline,
    gtao_compute_bgl: wgpu::BindGroupLayout,
    gtao_blur_bgl: wgpu::BindGroupLayout,
    gtao_apply_bgl: wgpu::BindGroupLayout,
    gtao_compute_pipeline: wgpu::ComputePipeline,
    gtao_blur_pipeline: wgpu::ComputePipeline,
    gtao_apply_pipeline: wgpu::RenderPipeline,
    volumetric_rays_bgl: wgpu::BindGroupLayout,
    volumetric_blur_bgl: wgpu::BindGroupLayout,
    volumetric_apply_bgl: wgpu::BindGroupLayout,
    volumetric_rays_pipeline: wgpu::ComputePipeline,
    volumetric_blur_pipeline: wgpu::ComputePipeline,
    volumetric_apply_pipeline: wgpu::RenderPipeline,
    taa_buf: wgpu::Buffer,
    taa_bgl: wgpu::BindGroupLayout,
    taa_pipeline: wgpu::ComputePipeline,
    taa_history: Option<TaaHistoryState>,
    taa_frame_index: u32,
    taa_jitter_enabled: bool,
    ambient_life_buf: wgpu::Buffer,
    ambient_life_bg: wgpu::BindGroup,
    ambient_motes_pipeline: wgpu::RenderPipeline,
    ambient_birds_pipeline: wgpu::RenderPipeline,
    _water_ripples_tex: wgpu::Texture,
    water_ripples_view: wgpu::TextureView,
    _water_foam_tex: wgpu::Texture,
    water_foam_view: wgpu::TextureView,
    _water_dummy_cloud_tex: wgpu::Texture,
    water_dummy_cloud_view: wgpu::TextureView,
    water_linear_clamp_samp: wgpu::Sampler,
    water_linear_repeat_samp: wgpu::Sampler,
    water_frame_buf: wgpu::Buffer,
    water_inv_planar_vp_buf: wgpu::Buffer,
    water_depth_copy_bgl: wgpu::BindGroupLayout,
    water_depth_copy_pipeline: wgpu::RenderPipeline,
    water_hiz_base_bgl: wgpu::BindGroupLayout,
    water_hiz_down_bgl: wgpu::BindGroupLayout,
    water_hiz_base_pipeline: wgpu::ComputePipeline,
    water_hiz_down_pipeline: wgpu::ComputePipeline,
    water_planar_down_bgl: wgpu::BindGroupLayout,
    water_planar_down_pipeline: wgpu::ComputePipeline,
    water_planar_bg: wgpu::BindGroup,
    water_planar_sky_pipeline: wgpu::RenderPipeline,
    water_planar_full_pipeline: wgpu::RenderPipeline,
    water_planar_packed_pipeline: wgpu::RenderPipeline,
    water_planar_opaque_full_pipeline: wgpu::RenderPipeline,
    water_planar_opaque_packed_pipeline: wgpu::RenderPipeline,
    water_scene_bgl: wgpu::BindGroupLayout,
    water_full_pipeline: wgpu::RenderPipeline,
    water_packed_pipeline: wgpu::RenderPipeline,
    water_opaque_full_pipeline: wgpu::RenderPipeline,
    water_opaque_packed_pipeline: wgpu::RenderPipeline,
    water_ocean_fast_full_pipeline: wgpu::RenderPipeline,
    water_ocean_fast_packed_pipeline: wgpu::RenderPipeline,
    waterfall_full_pipeline: wgpu::RenderPipeline,
    waterfall_packed_pipeline: wgpu::RenderPipeline,
    _grade_lut_texture: wgpu::Texture,
    grade_lut_view: wgpu::TextureView,
    grade_sampler: wgpu::Sampler,
    cloud_sample_bgl: wgpu::BindGroupLayout,
    cloud_sampler: wgpu::Sampler,
    cloud_targets: Option<CloudTargets>,
    cloud_history: Option<CloudHistoryState>,
    cloud_frame_index: u32,
    cloud_drift: DVec3,
    cloud_drift_utc: Option<f64>,
    atmo_depth_bgl: wgpu::BindGroupLayout,
    /// Cached by texture-view identity. A resize supplies a distinct view,
    /// which replaces this pair on the next render; holding the clone keeps
    /// the bound view alive for exactly as long as the bind group needs it.
    atmo_depth_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    _atmo_lut_texture: wgpu::Texture,
    atmo_lut_view: wgpu::TextureView,
    atmo_lut_sampler: wgpu::Sampler,
    sky_model_buf: wgpu::Buffer,
    lookdev_buf: wgpu::Buffer,
    sky_environment: crate::sky_environment::SkyEnvironment,
    cloud_shadows: crate::cloud_shadows::CloudShadows,
    aerial_lut: crate::aerial_lut::AerialLut,
    water_prepass: crate::water_prepass::WaterPrepass,
    planar_feedback_gate: crate::water_reflection::PlanarFeedbackGate,
    world_hiz_culler: crate::hiz_cull::WorldHizCuller,
    terrain_atlas: crate::terrain_atlas::TerrainMaterialAtlas,
    next_chunk_uid: u64,
    hiz_depth_gen: u64,
    hiz_scene_dirty: bool,
    _climate_texture: wgpu::Texture,
    climate_view: wgpu::TextureView,
    climate_sampler: wgpu::Sampler,
    _cloud_shape_texture: wgpu::Texture,
    cloud_shape_view: wgpu::TextureView,
    cloud_shape_sampler: wgpu::Sampler,
    milky_way_view: wgpu::TextureView,
    milky_way_sampler: wgpu::Sampler,
    star_buf: wgpu::Buffer,
    star_magnitudes: Vec<f32>,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    chunk_buf: wgpu::Buffer,
    chunk_bg: wgpu::BindGroup,
    landmark_chunk_buf: wgpu::Buffer,
    landmark_chunk_bg: wgpu::BindGroup,
    light_chunk_buf: wgpu::Buffer,
    light_chunk_bg: wgpu::BindGroup,
    tree_chunk_buf: wgpu::Buffer,
    tree_chunk_bg: wgpu::BindGroup,
    flora_instance_buf: wgpu::Buffer,
    flora_instance_bg: wgpu::BindGroup,
    flora_index_buf: wgpu::Buffer,
    atlas_bg: wgpu::BindGroup,
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    vehicle_tex: wgpu::Texture,
    packed_arena: MeshArena,
    full_arena: MeshArena,
    light_arena: VertexArena,
    buffer_uploads: BufferUploadStaging,
    indirect_buf: wgpu::Buffer,
    light_indirect_buf: wgpu::Buffer,
    planar_indirect_buf: Option<wgpu::Buffer>,
    indirect_first_instance: bool,
    resident: ResidentGpuStore,
    tree_assets: [Option<TreeAssetState>; vearth_gen::vegetation::TREE_PROFILE_COUNT],
    tree_asset_users: [usize; vearth_gen::vegetation::TREE_PROFILE_COUNT],
    tree_asset_requests: mpsc::Sender<TreeProfileId>,
    tree_asset_results: mpsc::Receiver<BuiltTreeAsset>,
    uniforms_scratch: Vec<u8>,
    tree_uniforms_scratch: Vec<u8>,
    shadow_models_scratch: Vec<ShadowModelU>,
    planar_main_visible_scratch: HashSet<(CellId, usize)>,
    planar_grouped_scratch:
        BTreeMap<(bool, bool, bool, usize), Vec<(f64, wgpu::util::DrawIndexedIndirectArgs)>>,
    planar_indirect_commands_scratch: Vec<wgpu::util::DrawIndexedIndirectArgs>,
    player_parts: Vec<PlayerPartGpu>,
    mesh_stats: GpuMeshStats,
    pending_uploads: GpuUploadStats,
    material_stats_enabled: bool,
    draw_overflow_total: u64,
    draw_overflow_active: bool,
    sun_shadow_overflow_active: bool,
    building_night_lights_enabled: bool,
    shadows: ShadowPreference,
    clouds_visible: bool,
    precipitation_visible: bool,
    post_process_settings: PostProcessSettings,
    /// Rigid ECEF source-placement -> edited-placement transform. Landmark
    /// vertices are tagged during the calibrator's one-time generation.
    landmark_delta_ecef: Option<DMat4>,
    gpu_timing: Option<GpuTiming>,
}

fn landmark_model_basis(lat: f64, lon: f64, heading: f64) -> (DMat3, DVec3) {
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    let east = DVec3::new(-sin_lon, cos_lon, 0.0);
    let north = DVec3::new(-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat);
    let up = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
    let (sin_heading, cos_heading) = heading.sin_cos();
    let model_x = east * cos_heading - north * sin_heading;
    let model_z = east * sin_heading + north * cos_heading;
    (DMat3::from_cols(model_x, up, model_z), up)
}

fn live_tree_instance(instance: TreeInstance) -> TreeInstanceGpu {
    let basis = vearth_gen::tree_render::instance_basis(
        instance.lat_rad,
        instance.lon_rad,
        f64::from(instance.yaw_rad),
    );
    let up = basis.y_axis;
    let origin = vearth_core::ellipsoid::geodetic_to_ecef(
        instance.lat_rad,
        instance.lon_rad,
        f64::from(instance.elevation_m),
    ) + up * 0.04;
    TreeInstanceGpu {
        profile: instance.profile,
        basis,
        origin,
        height_m: instance.height_m,
        color_scale: near_tree_color_scale(instance.profile, instance.seed),
        rnd: ((instance.seed >> 40) as f32) / 16_777_216.0,
    }
}

fn live_tree_scale(instance: &TreeInstanceGpu, asset: &TreeAssetGpu) -> f64 {
    (f64::from(instance.height_m) / f64::from(asset.height_m.max(0.1))).clamp(0.35, 2.2)
}

fn live_tree_model_with_scale(instance: &TreeInstanceGpu, scale: f64) -> DMat4 {
    DMat4::from_cols(
        (instance.basis.x_axis * scale).extend(0.0),
        (instance.basis.y_axis * scale).extend(0.0),
        (instance.basis.z_axis * scale).extend(0.0),
        instance.origin.extend(1.0),
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TreeLodAssignment {
    lod: usize,
    alpha: f32,
}

fn tree_lod_assignments(projected_height_px: f64) -> ([TreeLodAssignment; 2], usize) {
    let steady = |lod| ([TreeLodAssignment { lod, alpha: 1.0 }; 2], 1);
    let transition = |lod, lower, upper| {
        let t = ((projected_height_px - lower) / (upper - lower)) as f32;
        let alpha = t * t * (3.0 - 2.0 * t);
        (
            [
                TreeLodAssignment { lod, alpha },
                TreeLodAssignment {
                    lod: lod + 1,
                    alpha: alpha - 1.0,
                },
            ],
            2,
        )
    };
    if projected_height_px >= 230.0 {
        steady(0)
    } else if projected_height_px > 185.0 {
        transition(0, 185.0, 230.0)
    } else if projected_height_px >= 65.0 {
        steady(1)
    } else if projected_height_px > 50.0 {
        transition(1, 50.0, 65.0)
    } else {
        steady(2)
    }
}

const TREE_READINESS_FADE: vearth_platform::time::Duration =
    vearth_platform::time::Duration::from_millis(240);

fn tree_readiness_blend(age: vearth_platform::time::Duration) -> f32 {
    let t = (age.as_secs_f32() / TREE_READINESS_FADE.as_secs_f32()).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn ready_tree_cell_blend(
    farthest_tree_m: f64,
    readiness: impl IntoIterator<Item = Option<vearth_platform::time::Duration>>,
) -> f32 {
    let mut blend = 1.0_f32;
    let mut any = false;
    for age in readiness {
        let Some(age) = age else {
            return 0.0;
        };
        any = true;
        blend = blend.min(tree_readiness_blend(age));
    }
    if any {
        near_tree_blend(farthest_tree_m) * blend
    } else {
        0.0
    }
}

fn tree_cell_readiness_blend(
    trees: &[TreeInstanceGpu],
    camera: DVec3,
    mut readiness: impl FnMut(TreeProfileId) -> Option<vearth_platform::time::Duration>,
) -> f32 {
    let mut farthest_sq = 0.0_f64;
    for tree in trees {
        let distance_sq = tree.origin.distance_squared(camera);
        // The fallback transition is cell-atomic: any tree outside the outer
        // radius makes every near-tree instance in this cell exactly invisible.
        if distance_sq >= NEAR_TREE_FADE_OUTER_M * NEAR_TREE_FADE_OUTER_M {
            return 0.0;
        }
        farthest_sq = farthest_sq.max(distance_sq);
    }
    let farthest_m = farthest_sq.sqrt();
    if near_tree_blend(farthest_m) == 0.0 {
        return 0.0;
    }
    ready_tree_cell_blend(farthest_m, trees.iter().map(|tree| readiness(tree.profile)))
}

fn admit_tree_cells(
    cells: impl Iterator<Item = CellId> + Clone,
    capacity: usize,
) -> HashSet<CellId> {
    let mut counts = HashMap::<CellId, usize>::new();
    for cell in cells.clone() {
        *counts.entry(cell).or_default() += 1;
    }
    let mut accepted = HashSet::new();
    let mut considered = HashSet::new();
    let mut count = 0;
    for cell in cells {
        if considered.insert(cell) && counts[&cell] <= capacity.saturating_sub(count) {
            count += counts[&cell];
            accepted.insert(cell);
        }
    }
    accepted
}

#[cfg(test)]
fn distinct_tree_instance_count(instances: impl IntoIterator<Item = (CellId, usize)>) -> usize {
    instances.into_iter().collect::<HashSet<_>>().len()
}

fn tree_distance_bin(distance_sq: f64) -> u16 {
    (distance_sq.sqrt() / TREE_DISTANCE_BIN_M).floor() as u16
}

fn tree_batch_key(profile: TreeProfileId, distance_sq: f64) -> (u16, u8) {
    (tree_distance_bin(distance_sq), profile as u8)
}

fn should_batch_tree_instances(instance_count: usize, batch_count: usize) -> bool {
    instance_count >= TREE_INSTANCE_BATCH_THRESHOLD
        && batch_count.saturating_mul(4) <= instance_count.saturating_mul(3)
}

fn near_tree_blend(distance_m: f64) -> f32 {
    let t = ((NEAR_TREE_FADE_OUTER_M - distance_m)
        / (NEAR_TREE_FADE_OUTER_M - NEAR_TREE_FADE_INNER_M))
        .clamp(0.0, 1.0) as f32;
    t * t * (3.0 - 2.0 * t)
}

fn impostor_tree_blend(distance_m: f64) -> f32 {
    let t = ((IMPOSTOR_TREE_OUTER_M - distance_m) / (IMPOSTOR_TREE_OUTER_M - IMPOSTOR_TREE_INNER_M))
        .clamp(0.0, 1.0) as f32;
    t * t * (3.0 - 2.0 * t)
}

fn ground_cover_shader_source() -> String {
    [
        DERIVATIVES_IN_BRANCHES,
        include_str!("lookdev_uniform.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("ground_cover.wgsl"),
    ]
    .join("\n")
}

fn tree_impostor_shader_source() -> String {
    [
        DERIVATIVES_IN_BRANCHES,
        include_str!("lookdev_uniform.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("tree_impostor.wgsl"),
    ]
    .join("\n")
}

fn landmark_delta_ecef(value: vearth_gen::landmarks::CalibrationOverride) -> DMat4 {
    let landmark = vearth_gen::landmarks::LANDMARKS
        .iter()
        .find(|landmark| landmark.name == value.name)
        .expect("calibration landmark exists");
    let resolved = vearth_gen::landmarks::resolve_calibration(value);
    let source_lat = landmark.lat_deg.to_radians();
    let source_lon = landmark.lon_deg.to_radians();
    let target_lat = resolved.lat_deg.to_radians();
    let target_lon = resolved.lon_deg.to_radians();
    let (source_basis, _) =
        landmark_model_basis(source_lat, source_lon, landmark.heading_deg.to_radians());
    let (target_basis, target_up) =
        landmark_model_basis(target_lat, target_lon, resolved.heading_deg.to_radians());
    let rotation = target_basis * source_basis.transpose();
    let source_origin = vearth_core::ellipsoid::geodetic_to_ecef(source_lat, source_lon, 0.0);
    let target_origin = vearth_core::ellipsoid::geodetic_to_ecef(target_lat, target_lon, 0.0)
        + target_up * resolved.base_offset_m;
    let translation = target_origin - rotation * source_origin;
    DMat4::from_cols(
        rotation.x_axis.extend(0.0),
        rotation.y_axis.extend(0.0),
        rotation.z_axis.extend(0.0),
        translation.extend(1.0),
    )
}

fn construction_material_origin(origin: DVec3) -> [f32; 3] {
    let (_, _, altitude) = vearth_core::ellipsoid::ecef_to_geodetic(origin);
    [0.0, altitude.rem_euclid(256.0) as f32, 0.0]
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WorldInterface {
    Original,
    Compact,
    Half,
}

impl WorldInterface {
    fn from_value(value: Option<&str>) -> Self {
        match value {
            None => Self::Half,
            Some("compact") => Self::Compact,
            Some("half") => Self::Half,
            _ => Self::Original,
        }
    }

    fn from_env() -> Self {
        Self::from_value(
            vearth_platform::env::var("VEARTH_WORLD_INTERFACE")
                .ok()
                .as_deref(),
        )
    }

    fn for_device(self, features: wgpu::Features) -> Self {
        if self == Self::Half && !features.contains(wgpu::Features::SHADER_F16) {
            Self::Original
        } else {
            self
        }
    }
}

fn highrise_shader_profiles() -> String {
    use std::fmt::Write;
    let mut source = String::from(
        "struct HighriseProfile { floor_m: f32, glazing: vec2<f32>, roughness: f32, glass: vec3<f32>, coarse_glass: f32, };\nfn highrise_profile(system: u32) -> HighriseProfile { switch system {\n",
    );
    for (index, system) in vearth_gen::highrise::System::ALL.into_iter().enumerate() {
        let profile = system.profile();
        let roughness = match system {
            vearth_gen::highrise::System::SilverOffice => 0.17,
            vearth_gen::highrise::System::BronzeOffice => 0.27,
            _ => 0.22,
        };
        let glass = profile.glass.map(|channel| {
            let c = f64::from(channel) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        });
        // Coarse RGB already includes the actual source-edge area. Only the
        // unresolved reflection/emission uses this bounded typical-bay prior.
        let coarse_glass = (1.0 - 2.0 * profile.pier_m / profile.bay_m.max(4.0)).clamp(0.0, 1.0)
            * if system.residential() {
                profile.glazing.1 - profile.glazing.0
            } else {
                0.72 + 0.28 * (profile.glazing.1 - profile.glazing.0)
            };
        writeln!(
            source,
            "{case} {{ return HighriseProfile({:.8}, vec2<f32>({:.8}, {:.8}), {:.8}, vec3<f32>({:.8}, {:.8}, {:.8}), {:.8}); }}",
            profile.floor_m,
            profile.glazing.0,
            profile.glazing.1,
            roughness,
            glass[0], glass[1], glass[2], coarse_glass,
            case = if index == 7 {
                "default:".to_string()
            } else {
                format!("case {index}u:")
            }
        )
        .unwrap();
    }
    source.push_str("} }\n");
    source
}

/// Fragment options for world-surface pipelines. World meshes never carry
/// vehicle materials, so that shader path is always compiled out. Only chunks
/// flagged `has_rare_surface` need the rare-surface paths; pure natural-ground
/// opaque chunks specialize `TERRAIN_ONLY = true`.
fn world_fragment_options(
    rare_surfaces: bool,
    spec: WorldSurfaceSpec,
) -> wgpu::PipelineCompilationOptions<'static> {
    const RARE: &[(&str, f64)] = &[
        ("VEHICLE_SURFACES", 0.0),
        ("RARE_SURFACES", 1.0),
        ("TERRAIN_ONLY", 0.0),
        ("ARCH_ONLY", 0.0),
    ];
    const RARE_ARCH: &[(&str, f64)] = &[
        ("VEHICLE_SURFACES", 0.0),
        ("RARE_SURFACES", 1.0),
        ("TERRAIN_ONLY", 0.0),
        ("ARCH_ONLY", 1.0),
    ];
    const COMMON: &[(&str, f64)] = &[
        ("VEHICLE_SURFACES", 0.0),
        ("RARE_SURFACES", 0.0),
        ("TERRAIN_ONLY", 0.0),
        ("ARCH_ONLY", 0.0),
    ];
    const TERRAIN: &[(&str, f64)] = &[
        ("VEHICLE_SURFACES", 0.0),
        ("RARE_SURFACES", 0.0),
        ("TERRAIN_ONLY", 1.0),
        ("ARCH_ONLY", 0.0),
    ];
    const ARCH: &[(&str, f64)] = &[
        ("VEHICLE_SURFACES", 0.0),
        ("RARE_SURFACES", 0.0),
        ("TERRAIN_ONLY", 0.0),
        ("ARCH_ONLY", 1.0),
    ];
    wgpu::PipelineCompilationOptions {
        constants: if rare_surfaces {
            match spec {
                WorldSurfaceSpec::ArchOnly => RARE_ARCH,
                _ => RARE,
            }
        } else {
            match spec {
                WorldSurfaceSpec::General => COMMON,
                WorldSurfaceSpec::TerrainOnly | WorldSurfaceSpec::TerrainBaked => TERRAIN,
                WorldSurfaceSpec::ArchOnly => ARCH,
            }
        },
        ..Default::default()
    }
}

/// Ordinary world-surface pipelines for one `RARE_SURFACES` specialization.
struct SurfacePipelines {
    feedback: wgpu::RenderPipeline,
    opaque: wgpu::RenderPipeline,
    packed_feedback: wgpu::RenderPipeline,
    packed_opaque: wgpu::RenderPipeline,
    terrain_full: Option<wgpu::RenderPipeline>,
    terrain_packed: Option<wgpu::RenderPipeline>,
    terrain_baked_full: Option<wgpu::RenderPipeline>,
    terrain_baked_packed: Option<wgpu::RenderPipeline>,
    arch_full: Option<wgpu::RenderPipeline>,
    arch_packed: Option<wgpu::RenderPipeline>,
}

impl SurfacePipelines {
    fn select(&self, packed: bool, opaque: bool, spec: WorldSurfaceSpec) -> &wgpu::RenderPipeline {
        if opaque {
            match (spec, packed) {
                (WorldSurfaceSpec::TerrainBaked, true) => {
                    if let Some(pipeline) = &self.terrain_baked_packed {
                        return pipeline;
                    }
                }
                (WorldSurfaceSpec::TerrainBaked, false) => {
                    if let Some(pipeline) = &self.terrain_baked_full {
                        return pipeline;
                    }
                }
                (WorldSurfaceSpec::TerrainOnly, true) => {
                    if let Some(pipeline) = &self.terrain_packed {
                        return pipeline;
                    }
                }
                (WorldSurfaceSpec::TerrainOnly, false) => {
                    if let Some(pipeline) = &self.terrain_full {
                        return pipeline;
                    }
                }
                (WorldSurfaceSpec::ArchOnly, true) => {
                    if let Some(pipeline) = &self.arch_packed {
                        return pipeline;
                    }
                }
                (WorldSurfaceSpec::ArchOnly, false) => {
                    if let Some(pipeline) = &self.arch_full {
                        return pipeline;
                    }
                }
                (WorldSurfaceSpec::General, _) => {}
            }
        }
        match (packed, opaque) {
            (false, false) => &self.feedback,
            (false, true) => &self.opaque,
            (true, false) => &self.packed_feedback,
            (true, true) => &self.packed_opaque,
        }
    }
}

/// These shaders deliberately take implicit-derivative samples inside
/// branches whose conditions vary per pixel (skipping work, see the shading
/// notes). WGSL's uniformity analysis rejects that; Metal, Vulkan and D3D
/// evaluate it as written, which is the intended result.
const DERIVATIVES_IN_BRANCHES: &str = "diagnostic(off, derivative_uniformity);";

fn world_shader_source() -> String {
    let highrise_profiles = highrise_shader_profiles();
    [
        DERIVATIVES_IN_BRANCHES,
        highrise_profiles.as_str(),
        include_str!("lookdev_uniform.wgsl"),
        include_str!("sky_palette.wgsl"),
        include_str!("water.wgsl"),
        include_str!("sky_environment_common.wgsl"),
        include_str!("sky_environment_sample.wgsl"),
        include_str!("construction_material.wgsl"),
        include_str!("terrain_material.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("aerial_lut_sample.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("shader.wgsl"),
    ]
    .join("\n")
}

fn world_shader_source_with_interface(interface: WorldInterface) -> String {
    let source = world_shader_source();
    match interface {
        WorldInterface::Original => source,
        WorldInterface::Compact => format!(
            "{source}\nalias WorldScalar = f32;\n{}",
            include_str!("world_interface.wgsl"),
        ),
        WorldInterface::Half => format!(
            "enable f16;\n{source}\nalias WorldScalar = f16;\n{}",
            include_str!("world_interface.wgsl"),
        ),
    }
}

fn atmosphere_shader_source() -> String {
    [
        DERIVATIVES_IN_BRANCHES,
        include_str!("lookdev_uniform.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("cloud_common.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("solar_optics.wgsl"),
        include_str!("sky_palette.wgsl"),
        include_str!("atmosphere.wgsl"),
    ]
    .join("\n")
}

fn water_surface_shader_source() -> String {
    [
        DERIVATIVES_IN_BRANCHES,
        include_str!("lookdev_uniform.wgsl"),
        include_str!("sky_environment_common.wgsl"),
        include_str!("sky_environment_sample.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("water_surface.wgsl"),
    ]
    .join("\n")
}

fn waterfall_shader_source() -> String {
    [
        DERIVATIVES_IN_BRANCHES,
        include_str!("lookdev_uniform.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("waterfall.wgsl"),
    ]
    .join("\n")
}

fn volumetric_light_shader_source() -> String {
    [
        include_str!("volumetric_light.wgsl"),
        include_str!("lookdev_uniform.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
    ]
    .join("\n")
}

const WATER_DEPTH_COPY_WGSL: &str = r#"
@group(0) @binding(0) var src_depth_tex: texture_depth_2d;

@vertex
fn vs_depth_copy(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.5, 1.0);
}

@fragment
fn fs_depth_copy(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let dims = vec2<i32>(textureDimensions(src_depth_tex));
    let px = clamp(vec2<i32>(pos.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(src_depth_tex, px, 0);
}
"#;

const WATER_PLANAR_WGSL: &str = r#"
struct Globals {
    view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,
    moon_dir: vec4<f32>,
    ambient: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    planet_center: vec4<f32>,
    viewport: vec4<f32>,
    sky: vec4<f32>,
    horizon_glow_0: vec4<f32>,
    horizon_glow_1: vec4<f32>,
    weather0: vec4<f32>,
    weather1: vec4<f32>,
    wind: vec4<f32>,
    surface: vec4<f32>,
    weather2: vec4<f32>,
    weather3: vec4<f32>,
    weather4: vec4<f32>,
    weather5: vec4<f32>,
    weather6: vec4<f32>,
    wind_low: vec4<f32>,
    wind_mid: vec4<f32>,
    wind_upper: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_to_prev: vec4<f32>,
    temporal: vec4<f32>,
    material_origin: vec4<f32>,
    aerial_sunward: vec4<f32>,
    aerial_side: vec4<f32>,
    aerial_away: vec4<f32>,
    cloud_drift: vec4<f32>,
};

struct TerrainU {
    model: mat4x4<f32>,
    bx: vec4<f32>,
    by: vec4<f32>,
    bz: vec4<f32>,
    fade: vec4<f32>,
};

struct WaterFrameUniform {
    planar_view_proj: mat4x4<f32>,
    plane_origin_enabled: vec4<f32>,
    plane_normal_pad: vec4<f32>,
    screen_params: vec4<f32>,
    hiz_params: vec4<f32>,
};

struct SunShadow {
    light_view_proj_0: mat4x4<f32>,
    light_view_proj_1: mat4x4<f32>,
    splits: vec4<f32>,
    tuning: vec4<f32>,
    normal_bias: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> chunks: array<TerrainU>;
@group(2) @binding(0) var<uniform> water_frame: WaterFrameUniform;
@group(2) @binding(1) var<uniform> inv_planar_vp: mat4x4<f32>;
@group(3) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(3) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(3) @binding(2) var<uniform> sun_shadow: SunShadow;

struct PlanarSkyOut {
    @invariant @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_planar_sky(@builtin(vertex_index) vi: u32) -> PlanarSkyOut {
    var out: PlanarSkyOut;
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    out.ndc = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_planar_sky(in: PlanarSkyOut) -> @location(0) vec4<f32> {
    let p_near = inv_planar_vp * vec4<f32>(in.ndc, 0.5, 1.0);
    let p_far = inv_planar_vp * vec4<f32>(in.ndc, 0.001, 1.0);
    let rd = normalize(
        p_far.xyz / max(abs(p_far.w), 1e-6) - p_near.xyz / max(abs(p_near.w), 1e-6),
    );
    return vec4<f32>(max(sample_reflected_environment(rd), vec3<f32>(0.0)), 1.0);
}

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) face_ao: u32,
    @location(2) rgba: vec4<u32>,
};

struct PackedVsIn {
    @location(0) pos_xy: u32,
    @location(1) pos_z_face: u32,
    @location(2) rgba: vec4<u32>,
};

struct PlanarVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color_ao: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) aerial_trans_cloud: vec4<f32>,
    @location(4) aerial_inscatter_detail: vec4<f32>,
    @location(5) @interpolate(flat) fade: f32,
    @location(6) @interpolate(flat) mat_id: u32,
};

struct PlanarAerial {
    trans: vec3<f32>,
    inscatter: vec3<f32>,
};

fn planar_aerial_terms(position: vec3<f32>, sample_pitch_m: f32) -> PlanarAerial {
    let distance_m = length(position);
    if (distance_m < 0.001) {
        return PlanarAerial(vec3<f32>(1.0), vec3<f32>(0.0));
    }
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    let orbital_fade = 1.0 - smoothstep(250000.0, 420000.0, observer_height);
    let high_alt_pitch_guard = mix(
        1.0,
        clamp((4000.0 - sample_pitch_m) / 3000.0, 0.0, 1.0),
        smoothstep(25000.0, 60000.0, observer_height),
    );
    let coarse_fade = high_alt_pitch_guard * orbital_fade;
    if (coarse_fade <= 0.0) {
        return PlanarAerial(vec3<f32>(1.0), vec3<f32>(0.0));
    }
    let observer_up = -g.planet_center.xyz / max(planet_r, 1.0);
    let depth = min(
        aerial_optical_depth_with(position, distance_m, observer_height, observer_up),
        40.0,
    );
    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    let spectral_w = smoothstep(3500.0, 14000.0, visibility) * ld.sun_color_intensity.w;
    let spectral_k = mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.84, 0.98, 1.24), spectral_w);
    let transmittance = mix(vec3<f32>(1.0), exp(-spectral_k * depth), coarse_fade);
    let horizon = aerial_haze_color(position / distance_m, observer_up, normalize(g.sun_dir.xyz));
    return PlanarAerial(transmittance, horizon * (vec3<f32>(1.0) - transmittance));
}

fn planar_srgb_ch(c: u32) -> f32 {
    let v = f32(c) * (1.0 / 255.0);
    if (v <= 0.04045) {
        return v * (1.0 / 12.92);
    }
    return pow((v + 0.055) * (1.0 / 1.055), 2.4);
}

fn planar_srgb(rgb: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(planar_srgb_ch(rgb.r), planar_srgb_ch(rgb.g), planar_srgb_ch(rgb.b));
}

fn planar_unpack_i16(v: u32) -> f32 {
    return f32(bitcast<i32>(v << 16u) >> 16) * (1.0 / 256.0);
}

fn planar_unpack_i14(v: u32) -> f32 {
    return f32(bitcast<i32>(v << 18u) >> 18) * (1.0 / 64.0);
}

fn planar_packed_snorm(in: PackedVsIn) -> bool {
    return (in.pos_z_face & 0x80000000u) != 0u;
}

fn planar_decode_oct(packed: u32) -> vec3<f32> {
    let x = f32(packed & 127u) * (2.0 / 127.0) - 1.0;
    let y = f32((packed >> 7u) & 127u) * (2.0 / 127.0) - 1.0;
    var n = vec3<f32>(x, y, 1.0 - abs(x) - abs(y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

fn planar_surface_normal(face_ao: u32, model: mat4x4<f32>, fallback: vec3<f32>) -> vec3<f32> {
    if ((face_ao & 0x80000000u) == 0u) {
        return normalize(fallback);
    }
    let local_n = planar_decode_oct((face_ao >> 16u) & 0x3fffu);
    let world_n = (model * vec4<f32>(local_n, 0.0)).xyz;
    let len2 = dot(world_n, world_n);
    return select(normalize(fallback), world_n * inverseSqrt(len2), len2 > 1e-10);
}

fn planar_build_chunk(pos: vec3<f32>, face_ao: u32, rgba: vec4<u32>, chunk_index: u32) -> PlanarVsOut {
    var out: PlanarVsOut;
    let c = chunks[chunk_index];
    let world = c.model * vec4<f32>(pos, 1.0);
    out.clip = water_frame.planar_view_proj * world;
    out.world_pos = world.xyz;
    out.fade = c.fade.x;
    let face = face_ao & 7u;
    var n: vec3<f32>;
    switch face {
        case 0u: { n = c.bx.xyz; }
        case 1u: { n = -c.bx.xyz; }
        case 2u: { n = c.by.xyz; }
        case 3u: { n = -c.by.xyz; }
        case 4u: { n = c.bz.xyz; }
        default: { n = -c.bz.xyz; }
    }
    out.normal = planar_surface_normal(face_ao, c.model, n);
    let ao = f32((face_ao >> 3u) & 3u) / 3.0;
    out.color_ao = vec4<f32>(planar_srgb(rgba.rgb), ao);
    out.mat_id = ((face_ao & ~(128u << 5u)) >> 5u) & 255u;

    let local_detail = 1.0 - smoothstep(48.0, 512.0, c.fade.w);
    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w) * local_detail;
    let cloud_t = max(
        cloud_sunlight(world.xyz, local_detail, mix(1.0, 0.38, local_overcast)),
        0.38,
    );
    let aerial = planar_aerial_terms(world.xyz, c.fade.w);
    out.aerial_trans_cloud = vec4<f32>(aerial.trans, cloud_t);
    out.aerial_inscatter_detail = vec4<f32>(aerial.inscatter, local_detail);
    return out;
}

@vertex
fn vs_planar_full(in: VsIn, @builtin(instance_index) chunk_index: u32) -> PlanarVsOut {
    return planar_build_chunk(in.pos, in.face_ao, in.rgba, chunk_index);
}

@vertex
fn vs_planar_packed(in: PackedVsIn, @builtin(instance_index) chunk_index: u32) -> PlanarVsOut {
    var pos: vec3<f32>;
    var face_ao: u32;
    if (planar_packed_snorm(in)) {
        pos = vec3<f32>(
            planar_unpack_i14(in.pos_xy),
            planar_unpack_i14(in.pos_xy >> 14u),
            planar_unpack_i14(in.pos_z_face),
        );
        let normal = (in.pos_xy >> 28u)
            | (((in.pos_z_face >> 27u) & 15u) << 4u)
            | ((in.rgba.a & 63u) << 8u);
        face_ao = ((in.pos_z_face >> 14u) & 0x1fffu) | ((in.rgba.a >> 6u) << 13u)
            | (normal << 16u) | 0x80000000u;
    } else {
        pos = vec3<f32>(
            planar_unpack_i16(in.pos_xy),
            planar_unpack_i16(in.pos_xy >> 16u),
            planar_unpack_i16(in.pos_z_face),
        );
        face_ao = in.pos_z_face >> 16u;
    }
    let rgba = vec4<u32>(in.rgba.rgb, select(in.rgba.a, 255u, planar_packed_snorm(in)));
    return planar_build_chunk(pos, face_ao, rgba, chunk_index);
}

fn planar_sun_vis(world_pos: vec3<f32>, ndl: f32) -> f32 {
    if (sun_shadow.tuning.y <= 0.0 || ndl <= 0.0) {
        return 1.0;
    }
    let max_dist = min(sun_shadow.splits.y, 850.0);
    let dist_sq = dot(world_pos, world_pos);
    if (dist_sq >= max_dist * max_dist) {
        return 1.0;
    }
    let cascade = select(0u, 1u, dist_sq >= sun_shadow.splits.x * sun_shadow.splits.x);
    var lvp = sun_shadow.light_view_proj_0;
    if (cascade == 1u) {
        lvp = sun_shadow.light_view_proj_1;
    }
    let p = lvp * vec4<f32>(world_pos, 1.0);
    let uv = p.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (p.z <= 0.0 || p.z >= 1.0 || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return 1.0;
    }
    let ref_z = p.z - sun_shadow.tuning.z - sun_shadow.tuning.w * (1.0 - ndl);
    let vis = textureSampleCompareLevel(
        sun_shadow_tex, sun_shadow_samp,
        clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999)),
        i32(cascade), ref_z,
    );
    return mix(1.0, vis, sun_shadow.tuning.y);
}

fn planar_shade(in: PlanarVsOut) -> vec4<f32> {
    let up = normalize(in.world_pos - g.planet_center.xyz);
    let n = normalize(in.normal);
    let sun_dir = normalize(g.sun_dir.xyz);
    let local_detail = in.aerial_inscatter_detail.w;
    let horizon = smoothstep(-0.015, 0.025, dot(up, sun_dir));
    let direct_color = ld.sun_color_intensity.rgb * ld.sun_color_intensity.w;
    let cloud_t = in.aerial_trans_cloud.w;
    let ndl = max(dot(n, sun_dir), 0.0) * horizon;
    let vis = planar_sun_vis(in.world_pos, ndl);
    let sky_up = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
    let hemi = mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, sky_up);
    let bounce = ld.bounce_color.rgb * 0.55 * (1.0 - sky_up * 0.45) * horizon;
    let ao = mix(0.55, 1.0, in.color_ao.w);
    var lit = in.color_ao.rgb * (hemi + bounce + direct_color * cloud_t * ndl * vis) * ao;

    // Match runtime weather snow on upward slopes so reflected peaks stay white.
    if (g.weather1.y > 0.01 && in.mat_id != 1u) {
        let is_foliage = in.mat_id >= 22u && in.mat_id < 66u;
        let slope = select(
            smoothstep(0.56, 0.84, dot(n, up)),
            smoothstep(0.62, 0.90, dot(n, up)) * 0.30,
            is_foliage,
        );
        let snow = g.weather1.y * local_detail * slope;
        let snow_col = vec3<f32>(0.76, 0.81, 0.88) * (hemi + direct_color * cloud_t * ndl * vis * 0.82);
        lit = mix(lit, snow_col, snow);
    }

    let final_rgb = max(lit, vec3<f32>(0.0)) * in.aerial_trans_cloud.rgb
        + in.aerial_inscatter_detail.rgb;
    return vec4<f32>(max(final_rgb, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_planar_opaque(in: PlanarVsOut) -> @location(0) vec4<f32> {
    return planar_shade(in);
}

@fragment
fn fs_planar(in: PlanarVsOut) -> @location(0) vec4<f32> {
    // Curvature-corrected signed height above the WGS84 water datum so Earth
    // curvature never shifts the clip plane below the -0.05 m carved ocean bed
    // and exposes submerged terrain chunk skirts in planar reflections.
    let d_plane = in.world_pos - water_frame.plane_origin_enabled.xyz;
    let r_earth = max(g.planet_center.w, 1000.0);
    let plane_signed = dot(d_plane, water_frame.plane_normal_pad.xyz)
        + dot(d_plane, d_plane) / (2.0 * r_earth);
    if (plane_signed < 0.55) {
        discard;
    }
    // Avoid per-texel hash screen-door discard in the third-res planar pass:
    // 1-texel sky holes punched through LOD-fading buildings sparkle across water.
    if (in.fade < 1.0) {
        let keep = select(in.fade <= -0.5, in.fade >= 0.5, 0.0 <= in.fade);
        if (!keep) {
            discard;
        }
    }
    return planar_shade(in);
}
"#;

fn water_planar_shader_source() -> String {
    [
        DERIVATIVES_IN_BRANCHES,
        include_str!("lookdev_uniform.wgsl"),
        include_str!("sky_environment_common.wgsl"),
        include_str!("sky_environment_sample.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        WATER_PLANAR_WGSL,
    ]
    .join("\n")
}

fn flora_shader_source() -> String {
    let cards =
        vearth_platform::env::var("VEARTH_CROP_GEOMETRY").is_ok_and(|value| value == "ribbons");
    flora_shader_source_with_ribbons(cards)
}

fn flora_shader_source_with_ribbons(ribbons: bool) -> String {
    let crop_geometry = format!(
        "const CROP_RIBBONS: bool = {ribbons};\nconst CROP_DISTANT_GRID_EDGE: u32 = {CROP_DISTANT_GRID_EDGE}u;\n"
    );
    let crop_catalog = crop_shader_catalog();
    [
        DERIVATIVES_IN_BRANCHES,
        crop_geometry.as_str(),
        crop_catalog.as_str(),
        include_str!("lookdev_uniform.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("flora.wgsl"),
    ]
    .join("\n")
}

fn crop_shader_catalog() -> String {
    use std::fmt::Write;
    let mut source = String::from(
        "struct CropTreatment { green: vec3<f32>, mature: vec3<f32>, soil: vec3<f32>, height: f32, evergreen: bool };\nfn crop_treatment(palette: u32) -> CropTreatment { switch palette {\n",
    );
    for (index, treatment) in vearth_gen::agriculture_catalog::CROP_TREATMENTS
        .iter()
        .enumerate()
    {
        let rgb = |color: [u8; 3]| {
            format!(
                "vec3<f32>({:.8}, {:.8}, {:.8})",
                f32::from(color[0]) / 255.0,
                f32::from(color[1]) / 255.0,
                f32::from(color[2]) / 255.0,
            )
        };
        let case = if index == 0 {
            "default:".to_owned()
        } else {
            format!("case {}u:", index + 16)
        };
        writeln!(
            source,
            "{case} {{ return CropTreatment({}, {}, {}, {:.8}, {}); }}",
            rgb(treatment.green),
            rgb(treatment.mature),
            rgb(treatment.soil),
            treatment.height_scale,
            treatment.kind == vearth_gen::agriculture_catalog::CropKind::Tea
        )
        .unwrap();
    }
    source.push_str("} }\n");
    source
}

impl Renderer {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        // Material texels are device-independent; prepare them while the main
        // thread creates cloud resources and validates the world shaders.
        let material_atlas = vearth_platform::thread::Builder::new()
            .name("vearth-material-atlas".into())
            .spawn(crate::atlas::build)
            .ok();
        let world_aa = crate::world_aa::WorldAa::new(&device, DEPTH_FORMAT);
        let requested_world_interface = WorldInterface::from_env();
        let world_interface = requested_world_interface.for_device(device.features());
        if requested_world_interface != world_interface {
            log::warn!("half world interface unavailable without SHADER_F16; using original");
        }
        log::info!("opaque world interface: {world_interface:?}");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("surface"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(world_shader_source_with_interface(
                world_interface,
            ))),
        });
        let flora_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("procedural flora"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(flora_shader_source())),
        });
        let sun_shadow_receiver_bgl = create_sun_shadow_receiver_layout(&device);
        let sun_shadows_configured = !vearth_platform::env::var("VEARTH_DISABLE_SUN_SHADOWS")
            .is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "yes"));
        let sun_shadows =
            create_sun_shadow_resources(&device, &sun_shadow_receiver_bgl, sun_shadows_configured);

        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            crate::cloud_shadows::Frame,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<LookDevUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(TERRAIN_U_SIZE),
                },
                count: None,
            }],
        });
        let landmark_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibration landmark chunks"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(LANDMARK_U_SIZE),
                },
                count: None,
            }],
        });
        let light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("night-light cells"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(LIGHT_U_SIZE),
                },
                count: None,
            }],
        });
        let tree_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("near-tree instances"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(TREE_U_SIZE),
                },
                count: None,
            }],
        });
        let flora_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("procedural flora instances"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(FLORA_INSTANCE_SIZE),
                },
                count: None,
            }],
        });

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sky_model_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Hosek-Wilkie all-sky coefficients"),
            contents: bytemuck::bytes_of(&sky_model_lighting(0.5, 0.08, 0.5, 0.0).uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let lookdev_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("unified look-dev atmosphere and lighting"),
            contents: bytemuck::bytes_of(&evaluate_lookdev(
                22.0, 0.0, 0.45, 0.0, 0.0, 50_000.0, 0.5,
            )),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cloud_shape_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tiled volumetric cloud shape"),
            size: wgpu::Extent3d {
                width: CLOUD_SHAPE_SIZE,
                height: CLOUD_SHAPE_SIZE,
                depth_or_array_layers: CLOUD_SHAPE_SIZE,
            },
            mip_level_count: CLOUD_SHAPE_MIP_LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, pixels) in cloud_shape_mip_chain(build_cloud_shape_volume())
            .iter()
            .enumerate()
        {
            let side = CLOUD_SHAPE_SIZE >> level;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &cloud_shape_texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(CLOUD_SHAPE_BYTES_PER_ROW),
                    rows_per_image: Some(side),
                },
                wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: side,
                },
            );
        }
        let cloud_shape_view = cloud_shape_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("tiled volumetric cloud shape view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        let cloud_shape_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tiled volumetric cloud shape sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let sky_environment = crate::sky_environment::SkyEnvironment::new(
            &device,
            &globals_buf,
            &sky_model_buf,
            &lookdev_buf,
        );
        let cloud_shadows = crate::cloud_shadows::CloudShadows::new(
            &device,
            &globals_buf,
            &cloud_shape_view,
            &cloud_shape_sampler,
        );
        let aerial_lut = crate::aerial_lut::AerialLut::new(&device, &globals_buf, &lookdev_buf);
        let water_prepass = crate::water_prepass::WaterPrepass::new(
            &device,
            &queue,
            ENGINE_RENDER_WIDTH,
            ENGINE_RENDER_HEIGHT,
        );
        let planar_feedback_gate = crate::water_reflection::PlanarFeedbackGate::new();
        let world_hiz_culler = crate::hiz_cull::WorldHizCuller::new(
            &device,
            &queue,
            ENGINE_RENDER_WIDTH,
            ENGINE_RENDER_HEIGHT,
        );
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &globals_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sky_model_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&sky_environment.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&sky_environment.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&cloud_shadows.view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&cloud_shadows.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: cloud_shadows.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: lookdev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&aerial_lut.trans_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&aerial_lut.inscatter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&aerial_lut.sampler),
                },
            ],
        });
        let chunk_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk uniforms"),
            size: TERRAIN_U_SIZE * MAX_DRAWS as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let chunk_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("chunk"),
            layout: &chunk_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: chunk_buf.as_entire_binding(),
            }],
        });
        let landmark_chunk_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibration landmark chunk uniforms"),
            size: LANDMARK_U_SIZE * MAX_DRAWS as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let landmark_chunk_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("calibration landmark chunks"),
            layout: &landmark_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 2,
                resource: landmark_chunk_buf.as_entire_binding(),
            }],
        });
        let light_chunk_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("night-light cell uniforms"),
            size: LIGHT_U_SIZE * MAX_LIGHT_DRAWS as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_chunk_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("night-light cell uniforms"),
            layout: &light_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: light_chunk_buf.as_entire_binding(),
            }],
        });
        let tree_chunk_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("near-tree uniforms"),
            size: TREE_U_SIZE * MAX_TREE_DRAWS as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tree_chunk_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("near-tree uniforms"),
            layout: &tree_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 1,
                resource: tree_chunk_buf.as_entire_binding(),
            }],
        });
        let flora_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("procedural flora instances"),
            size: MAX_FLORA_UPLOAD_BYTES as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let flora_instance_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("procedural flora instances"),
            layout: &flora_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: flora_instance_buf.as_entire_binding(),
            }],
        });
        let flora_indices = flora_index_data();
        let flora_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("procedural flora cuboid indices"),
            contents: bytemuck::cast_slice(&flora_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Physical material families share tone/gradient/roughness tiles.
        // The full mip chain keeps color and relief stable under minification.
        let base_atlas_entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        let bake_atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain bake atlas"),
            entries: &base_atlas_entries,
        });
        let mut full_atlas_entries = base_atlas_entries.to_vec();
        full_atlas_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        });
        full_atlas_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        });
        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atlas"),
            entries: &full_atlas_entries,
        });
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("physical material atlas"),
            size: wgpu::Extent3d {
                width: crate::atlas::TILE as u32,
                height: crate::atlas::TILE as u32,
                depth_or_array_layers: crate::atlas::LAYERS as u32,
            },
            mip_level_count: crate::atlas::MIPS as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let material_atlas = material_atlas.map_or_else(crate::atlas::build, |worker| {
            worker.join().expect("material atlas generation")
        });
        for (mip, layers) in material_atlas.iter().enumerate() {
            let side = (crate::atlas::TILE >> mip) as u32;
            for (layer, data) in layers.iter().enumerate() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &atlas_tex,
                        mip_level: mip as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(side * crate::atlas::CHANNELS as u32),
                        rows_per_image: Some(side),
                    },
                    wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        drop(material_atlas);
        // Linear filtering preserves painted gradients at close range;
        // anisotropy protects slanted road and ground texture footprints.
        let atlas_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("physical material atlas"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let smooth_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("landscape smooth noise"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 1,
            ..Default::default()
        });
        // The app writes the layers once they are decoded off the render
        // thread (`vehicles::DeferredVehicles`); tools call
        // `write_vehicle_textures`.
        let vehicle_tex = crate::vehicles::textures::create(&device);
        let landscape_textures = crate::landscape_textures::build();
        let upload_landscape_2d = |label: &str, mips: &[Vec<u8>]| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: crate::landscape_textures::TILE as u32,
                    height: crate::landscape_textures::TILE as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: crate::landscape_textures::MIPS as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (mip, data) in mips.iter().enumerate() {
                let side = (crate::landscape_textures::TILE >> mip) as u32;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: mip as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(side * crate::landscape_textures::CHANNELS as u32),
                        rows_per_image: Some(side),
                    },
                    wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                );
            }
            tex
        };
        let landscape_noise_tex = upload_landscape_2d(
            "landscape multi-scale noise",
            &landscape_textures.noise_mips,
        );
        let rock_struct_tex = upload_landscape_2d(
            "landscape fractured rock structure",
            &landscape_textures.rock_struct_mips,
        );
        let landscape_slope_tex =
            upload_landscape_2d("landscape smooth slope map", &landscape_textures.slope_mips);
        let landscape_slope_view =
            landscape_slope_tex.create_view(&wgpu::TextureViewDescriptor::default());
        drop(landscape_textures);
        let foliage_mips = crate::foliage_atlas::build();
        let foliage_atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("coverage-preserving foliage atlas"),
            size: wgpu::Extent3d {
                width: crate::foliage_atlas::WIDTH as u32,
                height: crate::foliage_atlas::HEIGHT as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: crate::foliage_atlas::MIPS as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (mip, (mw, mh, data)) in foliage_mips.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &foliage_atlas_tex,
                    mip_level: mip as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw * crate::foliage_atlas::CHANNELS as u32),
                    rows_per_image: Some(*mh),
                },
                wgpu::Extent3d {
                    width: *mw,
                    height: *mh,
                    depth_or_array_layers: 1,
                },
            );
        }
        drop(foliage_mips);
        let landscape_noise_view =
            landscape_noise_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_tex_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let vehicle_tex_view = vehicle_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let rock_struct_view = rock_struct_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let foliage_atlas_view =
            foliage_atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bake_atlas_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain bake atlas"),
            layout: &bake_atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&atlas_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&vehicle_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&landscape_noise_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&rock_struct_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&foliage_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&landscape_slope_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&smooth_samp),
                },
            ],
        });
        let bake_shader_src = format!(
            "{}\n{}",
            world_shader_source(),
            include_str!("terrain_bake_entry.wgsl")
        );
        let terrain_atlas = crate::terrain_atlas::TerrainMaterialAtlas::new(
            &device,
            &globals_bgl,
            &sun_shadow_receiver_bgl,
            &bake_atlas_bgl,
            bake_atlas_bg,
            &bake_shader_src,
        );
        let atlas_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atlas"),
            layout: &atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&atlas_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&vehicle_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&landscape_noise_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&rock_struct_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&foliage_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&landscape_slope_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&smooth_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(terrain_atlas.albedo_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(terrain_atlas.normal_view()),
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("surface"),
            bind_group_layouts: &[
                Some(&globals_bgl),
                Some(&chunk_bgl),
                Some(&atlas_bgl),
                Some(&sun_shadow_receiver_bgl),
            ],
            immediate_size: 0,
        });
        let create_pipeline = |entry, label, rare_surfaces, spec| {
            let compact_world = entry == "fs_opaque" && world_interface != WorldInterface::Original;
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(if compact_world { "vs_world" } else { "vs_main" }),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if compact_world {
                        "fs_world_opaque"
                    } else {
                        entry
                    }),
                    compilation_options: world_fragment_options(rare_surfaces, spec),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: surface_primitive_state(true),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater), // reversed-Z
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: world_aa.state(),
                multiview_mask: None,
                cache: None,
            })
        };
        let unpacked_surfaces = |rare_surfaces| {
            (
                create_pipeline(
                    "fs_main",
                    "surface",
                    rare_surfaces,
                    WorldSurfaceSpec::General,
                ),
                create_pipeline(
                    "fs_opaque",
                    "opaque surface",
                    rare_surfaces,
                    WorldSurfaceSpec::General,
                ),
            )
        };
        let (rare_feedback, rare_opaque) = unpacked_surfaces(true);
        let (common_feedback, common_opaque) = unpacked_surfaces(false);
        let rare_arch_full = create_pipeline(
            "fs_opaque",
            "opaque rare arch-only surface",
            true,
            WorldSurfaceSpec::ArchOnly,
        );
        let common_terrain_full = create_pipeline(
            "fs_opaque",
            "opaque terrain-only surface",
            false,
            WorldSurfaceSpec::TerrainOnly,
        );
        let common_arch_full = create_pipeline(
            "fs_opaque",
            "opaque arch-only surface",
            false,
            WorldSurfaceSpec::ArchOnly,
        );
        // Player meshes are small, separately submitted, and frequently seen
        // from above at oblique angles. Keep the world's backface-culling
        // optimization intact while rendering only these authored shells as
        // two-sided geometry.
        let player_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("authored player surfaces"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_player"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![3 => Float32x2],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: surface_primitive_state(false),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let tree_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("near-tree instances"),
            bind_group_layouts: &[
                Some(&globals_bgl),
                Some(&tree_bgl),
                Some(&atlas_bgl),
                Some(&sun_shadow_receiver_bgl),
            ],
            immediate_size: 0,
        });
        let tree_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("near-tree instances"),
            layout: Some(&tree_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_tree"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Uint32,
                        2 => Uint8x4,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_tree"),
                compilation_options: world_fragment_options(false, WorldSurfaceSpec::General),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // Two-sided rendering lets thin leaf cards and conifer bough
                // sprays stay visible from both faces with bent canopy normals.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: world_aa.state(),
            multiview_mask: None,
            cache: None,
        });
        let tree_impostor_source = tree_impostor_shader_source();
        let tree_impostors = crate::tree_impostor::TreeImpostorSystem::new(
            &device,
            &globals_bgl,
            &atlas_bgl,
            &sun_shadow_receiver_bgl,
            HDR_FORMAT,
            DEPTH_FORMAT,
            world_aa.state(),
            &tree_impostor_source,
        );
        let ground_cover_source = ground_cover_shader_source();
        let ground_cover = crate::ground_cover::GroundCoverSystem::new(
            &device,
            &globals_bgl,
            &sun_shadow_receiver_bgl,
            HDR_FORMAT,
            DEPTH_FORMAT,
            world_aa.state(),
            &ground_cover_source,
        );
        let flora_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("procedural flora"),
            bind_group_layouts: &[
                Some(&globals_bgl),
                Some(&flora_bgl),
                Some(&sun_shadow_receiver_bgl),
                Some(&atlas_bgl),
            ],
            immediate_size: 0,
        });
        let flora_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("procedural flora"),
            layout: Some(&flora_layout),
            vertex: wgpu::VertexState {
                module: &flora_shader,
                entry_point: Some("vs_flora"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &flora_shader,
                entry_point: Some("fs_flora"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            // Double-sided so LOD 0 botanical flower/foliage cards render cleanly from all angles.
            primitive: surface_primitive_state(false),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: world_aa.state(),
            multiview_mask: None,
            cache: None,
        });
        let create_packed_pipeline = |entry, label, rare_surfaces, spec| {
            let compact_world = entry == "fs_opaque" && world_interface != WorldInterface::Original;
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(if compact_world {
                        "vs_world_packed"
                    } else {
                        "vs_packed"
                    }),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PackedSurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Uint32,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if compact_world {
                        "fs_world_opaque"
                    } else {
                        entry
                    }),
                    compilation_options: world_fragment_options(rare_surfaces, spec),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: world_aa.state(),
                multiview_mask: None,
                cache: None,
            })
        };
        let terrain_baked_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain baked atlas shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(
                crate::terrain_atlas::terrain_baked_shader_source(),
            )),
        });
        let common_terrain_baked_full =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("opaque baked terrain full"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &terrain_baked_shader,
                    entry_point: Some("vs_terrain_baked"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &terrain_baked_shader,
                    entry_point: Some("fs_terrain_baked"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: surface_primitive_state(true),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: world_aa.state(),
                multiview_mask: None,
                cache: None,
            });
        let common_terrain_baked_packed =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("opaque baked terrain packed"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &terrain_baked_shader,
                    entry_point: Some("vs_terrain_baked_packed"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PackedSurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Uint32,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &terrain_baked_shader,
                    entry_point: Some("fs_terrain_baked"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: world_aa.state(),
                multiview_mask: None,
                cache: None,
            });
        let packed_surfaces = |feedback,
                               opaque,
                               rare_surfaces,
                               terrain_full,
                               terrain_baked_full,
                               terrain_baked_packed,
                               arch_full| {
            SurfacePipelines {
                feedback,
                opaque,
                packed_feedback: create_packed_pipeline(
                    "fs_main",
                    "packed terrain",
                    rare_surfaces,
                    WorldSurfaceSpec::General,
                ),
                packed_opaque: create_packed_pipeline(
                    "fs_opaque",
                    "opaque packed terrain",
                    rare_surfaces,
                    WorldSurfaceSpec::General,
                ),
                terrain_full,
                terrain_packed: (!rare_surfaces).then(|| {
                    create_packed_pipeline(
                        "fs_opaque",
                        "opaque packed terrain-only",
                        false,
                        WorldSurfaceSpec::TerrainOnly,
                    )
                }),
                terrain_baked_full,
                terrain_baked_packed,
                arch_full,
                arch_packed: Some(create_packed_pipeline(
                    "fs_opaque",
                    if rare_surfaces {
                        "opaque packed rare arch-only"
                    } else {
                        "opaque packed arch-only"
                    },
                    rare_surfaces,
                    WorldSurfaceSpec::ArchOnly,
                )),
            }
        };
        let rare_surfaces = packed_surfaces(
            rare_feedback,
            rare_opaque,
            true,
            None,
            None,
            None,
            Some(rare_arch_full),
        );
        let common_surfaces = packed_surfaces(
            common_feedback,
            common_opaque,
            false,
            Some(common_terrain_full),
            Some(common_terrain_baked_full),
            Some(common_terrain_baked_packed),
            Some(common_arch_full),
        );

        let landmark_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("calibration landmark surfaces"),
            bind_group_layouts: &[
                Some(&globals_bgl),
                Some(&landmark_bgl),
                Some(&atlas_bgl),
                Some(&sun_shadow_receiver_bgl),
            ],
            immediate_size: 0,
        });
        let landmark_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("calibration landmark surfaces"),
            layout: Some(&landmark_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_landmark"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Uint32,
                        2 => Uint8x4,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: world_fragment_options(true, WorldSurfaceSpec::General),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: world_aa.state(),
            multiview_mask: None,
            cache: None,
        });
        let packed_landmark_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("packed calibration landmark surfaces"),
                layout: Some(&landmark_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_packed_landmark"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PackedSurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Uint32,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: world_fragment_options(true, WorldSurfaceSpec::General),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: world_aa.state(),
                multiview_mask: None,
                cache: None,
            });

        let night_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("night lights"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("night_lights.wgsl"))),
        });
        let night_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("night lights"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&light_bgl)],
            immediate_size: 0,
        });
        let night_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("night lights"),
            layout: Some(&night_layout),
            vertex: wgpu::VertexState {
                module: &night_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<NightLightVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32,
                        2 => Float32x2,
                        3 => Unorm8x4,
                        4 => Uint32,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &night_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: world_aa.state(),
            multiview_mask: None,
            cache: None,
        });

        // Quiet polar aurora: procedural triangle-strip curtains generated
        // from vertex/instance indices. They share the main HDR/depth pass so
        // terrain and the globe occlude them correctly at every camera scale.
        let aurora_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("aurora curtains"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("aurora.wgsl"))),
        });
        let aurora_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aurora curtains"),
            bind_group_layouts: &[Some(&globals_bgl)],
            immediate_size: 0,
        });
        let aurora_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aurora curtains"),
            layout: Some(&aurora_layout),
            vertex: wgpu::VertexState {
                module: &aurora_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &aurora_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: world_aa.state(),
            multiview_mask: None,
            cache: None,
        });

        // ESO/S. Brunier all-sky panorama, prepared offline into a compact
        // diffuse sRGB texture. Longitude repeats; latitude clamps at the
        // celestial poles.
        let (milky_way_width, milky_way_height, milky_way_pixels) = crate::sky::milky_way_texture();
        let milky_way_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Milky Way diffuse all-sky map"),
            size: wgpu::Extent3d {
                width: milky_way_width,
                height: milky_way_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &milky_way_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            milky_way_pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(milky_way_width * 4),
                rows_per_image: Some(milky_way_height),
            },
            wgpu::Extent3d {
                width: milky_way_width,
                height: milky_way_height,
                depth_or_array_layers: 1,
            },
        );
        let milky_way_view = milky_way_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let milky_way_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Milky Way sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Atmosphere pass: fullscreen additive, reads depth and the all-sky
        // Milky Way map.
        let atmo_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atmosphere"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(atmosphere_shader_source())),
        });
        let atmo_lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bounded clear-sky lookup"),
            size: wgpu::Extent3d {
                width: ATMO_LUT_WIDTH,
                height: ATMO_LUT_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &atmo_lut_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &build_atmosphere_lut(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATMO_LUT_WIDTH * 4),
                rows_per_image: Some(ATMO_LUT_HEIGHT),
            },
            wgpu::Extent3d {
                width: ATMO_LUT_WIDTH,
                height: ATMO_LUT_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        let atmo_lut_view = atmo_lut_texture.create_view(&Default::default());
        let atmo_lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bounded clear-sky lookup sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (climate_width, climate_height, climate_layers, climate_pixels) =
            ClimateAtlas::bundled().gpu_texture();
        let climate_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("observed monthly climate atlas"),
            size: wgpu::Extent3d {
                width: climate_width,
                height: climate_height,
                depth_or_array_layers: climate_layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &climate_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &climate_pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(climate_width * 4),
                rows_per_image: Some(climate_height),
            },
            wgpu::Extent3d {
                width: climate_width,
                height: climate_height,
                depth_or_array_layers: climate_layers,
            },
        );
        let climate_view = climate_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("observed monthly climate atlas array view"),
            format: None,
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            usage: None,
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: Some(climate_layers),
        });
        let climate_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("climate atlas sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let atmo_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmo depth"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<SkyModelUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let cloud_sample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("temporal cloud history"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let cloud_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("temporal cloud linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let atmo_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("atmosphere"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&atmo_depth_bgl)],
            immediate_size: 0,
        });
        let atmo_ms_layout = (world_aa.samples > 1).then(|| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("multisample atmosphere"),
                bind_group_layouts: &[
                    Some(&globals_bgl),
                    Some(&atmo_depth_bgl),
                    Some(&world_aa.layout),
                ],
                immediate_size: 0,
            })
        });
        let atmo_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("atmosphere"),
            layout: Some(atmo_ms_layout.as_ref().unwrap_or(&atmo_layout)),
            vertex: wgpu::VertexState {
                module: &atmo_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &atmo_shader,
                entry_point: Some(if world_aa.samples > 1 {
                    "fs_main_ms"
                } else {
                    "fs_main"
                }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let cloud_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("half-resolution temporal clouds"),
            bind_group_layouts: &[
                Some(&globals_bgl),
                Some(&atmo_depth_bgl),
                Some(&cloud_sample_bgl),
            ],
            immediate_size: 0,
        });
        let cloud_resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("interleaved cloud history resolve"),
            bind_group_layouts: &[
                Some(&globals_bgl),
                Some(&atmo_depth_bgl),
                Some(&cloud_sample_bgl),
                Some(&cloud_sample_bgl),
            ],
            immediate_size: 0,
        });
        let cloud_integrate_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("interleaved temporal cloud integration"),
                layout: Some(&cloud_layout),
                vertex: wgpu::VertexState {
                    module: &atmo_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &atmo_shader,
                    entry_point: Some("fs_cloud_march_interleaved"),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: CLOUD_COLOR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: CLOUD_META_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let cloud_resolve_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("half-resolution interleaved cloud history resolve"),
                layout: Some(&cloud_resolve_layout),
                vertex: wgpu::VertexState {
                    module: &atmo_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &atmo_shader,
                    entry_point: Some("fs_cloud_resolve_interleaved"),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: CLOUD_COLOR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: CLOUD_META_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let cloud_composite_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("full-resolution depth-aware cloud upscale"),
                layout: Some(&cloud_layout),
                vertex: wgpu::VertexState {
                    module: &atmo_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &atmo_shader,
                    entry_point: Some("fs_cloud_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let precipitation_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("near precipitation"),
                layout: Some(&atmo_layout),
                vertex: wgpu::VertexState {
                    module: &atmo_shader,
                    entry_point: Some("vs_precipitation"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &atmo_shader,
                    entry_point: Some("fs_precipitation_world"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });

        // Real stars: one six-vertex screen-space billboard per Hipparcos
        // entry. The fragment pass shares atmosphere depth, so loaded terrain
        // occludes stars without requiring a far-depth approximation.
        let star_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stars"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("stars.wgsl"))),
        });
        let star_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stars"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&atmo_depth_bgl)],
            immediate_size: 0,
        });
        let star_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stars"),
            layout: Some(&star_layout),
            vertex: wgpu::VertexState {
                module: &star_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<StarInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32,
                        2 => Float32,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &star_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let stars: Vec<StarInstance> = crate::sky::bright_stars()
            .into_iter()
            .map(|star| StarInstance {
                direction_icrs: star.direction_icrs,
                magnitude: star.magnitude,
                bv: star.bv,
            })
            .collect();
        let star_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Hipparcos bright stars"),
            contents: bytemuck::cast_slice(&stars),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let star_magnitudes = stars.iter().map(|star| star.magnitude).collect();

        // Color grading and perceptual saturation remain presentation choices
        // inside the existing tone-map pass; neither needs an intermediate
        // render target.
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-process settings"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<PostProcessUniform>() as u64,
                    ),
                },
                count: None,
            }],
        });
        let post_process_settings = PostProcessSettings::default();
        let post_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("post-process settings"),
            contents: bytemuck::bytes_of(&PostProcessUniform::new(post_process_settings)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let post_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post-process settings"),
            layout: &post_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: post_buf.as_entire_binding(),
            }],
        });
        let grade_lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("creative color-grade LUT"),
            size: wgpu::Extent3d {
                width: COLOR_GRADE_LUT_SIZE,
                height: COLOR_GRADE_LUT_SIZE,
                depth_or_array_layers: COLOR_GRADE_LUT_SIZE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &grade_lut_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &build_color_grade_lut(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(COLOR_GRADE_LUT_SIZE * 4),
                rows_per_image: Some(COLOR_GRADE_LUT_SIZE),
            },
            wgpu::Extent3d {
                width: COLOR_GRADE_LUT_SIZE,
                height: COLOR_GRADE_LUT_SIZE,
                depth_or_array_layers: COLOR_GRADE_LUT_SIZE,
            },
        );
        let grade_lut_view = grade_lut_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("creative color-grade LUT"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        let grade_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("creative color-grade LUT sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let tone_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tone map"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("tonemap.wgsl"))),
        });
        let tone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tone-map post-process resources"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let tone_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tone map"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&tone_bgl), Some(&post_bgl)],
            immediate_size: 0,
        });
        let tone_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tone map"),
            layout: Some(&tone_layout),
            vertex: wgpu::VertexState {
                module: &tone_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &tone_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hdr bloom"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("bloom.wgsl"))),
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom source"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bloom_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hdr bloom"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });
        let make_bloom_pipeline = |label: &str, entry: &str, additive: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&bloom_layout),
                vertex: wgpu::VertexState {
                    module: &bloom_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &bloom_shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: additive.then_some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::OVER,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let bloom_prefilter_pipeline =
            make_bloom_pipeline("bloom prefilter", "fs_prefilter", false);
        let bloom_downsample_pipeline =
            make_bloom_pipeline("bloom downsample", "fs_downsample", false);
        let bloom_upsample_pipeline = make_bloom_pipeline("bloom upsample", "fs_upsample", true);

        let gtao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("half-res GTAO and contact shadows"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("gtao.wgsl"))),
        });
        let gtao_compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gtao compute"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let gtao_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gtao bilateral blur"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let gtao_apply_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gtao apply"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let gtao_compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gtao compute"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&gtao_compute_bgl)],
            immediate_size: 0,
        });
        let gtao_blur_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gtao blur"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&gtao_blur_bgl)],
            immediate_size: 0,
        });
        let gtao_apply_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gtao apply"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&gtao_apply_bgl)],
            immediate_size: 0,
        });
        let gtao_compute_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gtao compute"),
                layout: Some(&gtao_compute_layout),
                module: &gtao_shader,
                entry_point: Some("cs_gtao"),
                compilation_options: Default::default(),
                cache: None,
            });
        let gtao_blur_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gtao bilateral blur"),
            layout: Some(&gtao_blur_layout),
            module: &gtao_shader,
            entry_point: Some("cs_gtao_blur"),
            compilation_options: Default::default(),
            cache: None,
        });
        let gtao_apply_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gtao multiplicative apply"),
            layout: Some(&gtao_apply_layout),
            vertex: wgpu::VertexState {
                module: &gtao_shader,
                entry_point: Some("vs_gtao_apply"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &gtao_shader,
                entry_point: Some("fs_gtao_apply"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Dst,
                            dst_factor: wgpu::BlendFactor::Zero,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let volumetric_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quarter-res volumetric god-rays"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(volumetric_light_shader_source())),
        });
        let volumetric_rays_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volumetric rays"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let volumetric_blur_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volumetric blur"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let volumetric_apply_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volumetric apply"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let volumetric_rays_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("volumetric rays"),
                bind_group_layouts: &[
                    Some(&globals_bgl),
                    Some(&sun_shadow_receiver_bgl),
                    Some(&volumetric_rays_bgl),
                ],
                immediate_size: 0,
            });
        let volumetric_blur_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("volumetric blur"),
                bind_group_layouts: &[
                    Some(&globals_bgl),
                    Some(&sun_shadow_receiver_bgl),
                    Some(&volumetric_blur_bgl),
                ],
                immediate_size: 0,
            });
        let volumetric_apply_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("volumetric apply"),
                bind_group_layouts: &[
                    Some(&globals_bgl),
                    Some(&sun_shadow_receiver_bgl),
                    Some(&volumetric_apply_bgl),
                ],
                immediate_size: 0,
            });
        let volumetric_rays_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("volumetric god-rays"),
                layout: Some(&volumetric_rays_layout),
                module: &volumetric_shader,
                entry_point: Some("cs_volumetric_rays"),
                compilation_options: Default::default(),
                cache: None,
            });
        let volumetric_blur_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("volumetric bilateral blur"),
                layout: Some(&volumetric_blur_layout),
                module: &volumetric_shader,
                entry_point: Some("cs_volumetric_blur"),
                compilation_options: Default::default(),
                cache: None,
            });
        let volumetric_apply_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("volumetric additive composite"),
                layout: Some(&volumetric_apply_layout),
                vertex: wgpu::VertexState {
                    module: &volumetric_shader,
                    entry_point: Some("vs_volumetric_apply"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &volumetric_shader,
                    entry_point: Some("fs_volumetric_apply"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });

        let taa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa resolve"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("taa.wgsl"))),
        });
        let taa_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa uniform"),
            size: std::mem::size_of::<TaaUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let taa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa resolve"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let taa_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("taa resolve"),
            bind_group_layouts: &[Some(&taa_bgl)],
            immediate_size: 0,
        });
        let taa_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("taa resolve"),
            layout: Some(&taa_layout),
            module: &taa_shader,
            entry_point: Some("cs_taa"),
            compilation_options: Default::default(),
            cache: None,
        });

        let ambient_life_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ambient micro-life"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("ambient_life.wgsl"))),
        });
        let ambient_life_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ambient micro-life uniform"),
            size: std::mem::size_of::<AmbientLifeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ambient_life_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ambient micro-life"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let ambient_life_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ambient micro-life"),
            layout: &ambient_life_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ambient_life_buf.as_entire_binding(),
            }],
        });
        let ambient_life_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ambient micro-life"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&ambient_life_bgl)],
            immediate_size: 0,
        });
        let make_ambient_life_pipeline = |label: &str, vs_entry: &str, fs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&ambient_life_layout),
                vertex: wgpu::VertexState {
                    module: &ambient_life_shader,
                    entry_point: Some(vs_entry),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &ambient_life_shader,
                    entry_point: Some(fs_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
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
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let ambient_motes_pipeline =
            make_ambient_life_pipeline("ambient motes", "vs_mote", "fs_mote");
        let ambient_birds_pipeline =
            make_ambient_life_pipeline("ambient soaring birds", "vs_bird", "fs_bird");

        let (water_ripples_tex, water_ripples_view) =
            crate::water_textures::create_water_ripples_texture(&device, &queue);
        let (water_foam_tex, water_foam_view) =
            crate::water_textures::build_foam_noise_texture(&device, &queue);
        let water_dummy_cloud_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water dummy cloud snapshot"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &water_dummy_cloud_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let water_dummy_cloud_view =
            water_dummy_cloud_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let water_linear_clamp_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water linear clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let water_linear_repeat_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water LEAN ripples repeat sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 1,
            ..Default::default()
        });
        let water_frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water frame uniform"),
            contents: bytemuck::bytes_of(&crate::water_reflection::WaterFrameUniform::disabled(
                1920, 1080, 960, 540, 7, 1.732,
            )),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let water_inv_planar_vp_buf =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("water inverse planar view-proj"),
                contents: bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let water_depth_copy_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water scene depth copy"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let water_depth_copy_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water scene depth copy"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WATER_DEPTH_COPY_WGSL)),
        });
        let water_depth_copy_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water scene depth copy"),
                bind_group_layouts: &[Some(&water_depth_copy_bgl)],
                immediate_size: 0,
            });
        let water_depth_copy_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("water scene depth copy"),
                layout: Some(&water_depth_copy_layout),
                vertex: wgpu::VertexState {
                    module: &water_depth_copy_shader,
                    entry_point: Some("vs_depth_copy"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &water_depth_copy_shader,
                    entry_point: Some("fs_depth_copy"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let water_hiz_base_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water hiz base"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let water_hiz_down_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water hiz downsample"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let water_hiz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water hiz pyramid"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("water_hiz.wgsl"))),
        });
        let water_hiz_base_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water hiz base"),
                bind_group_layouts: &[Some(&water_hiz_base_bgl)],
                immediate_size: 0,
            });
        let water_hiz_base_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("water hiz base"),
                layout: Some(&water_hiz_base_layout),
                module: &water_hiz_shader,
                entry_point: Some("cs_hiz_base"),
                compilation_options: Default::default(),
                cache: None,
            });
        let water_hiz_down_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water hiz downsample"),
                bind_group_layouts: &[Some(&water_hiz_down_bgl)],
                immediate_size: 0,
            });
        let water_hiz_down_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("water hiz downsample"),
                layout: Some(&water_hiz_down_layout),
                module: &water_hiz_shader,
                entry_point: Some("cs_hiz_downsample"),
                compilation_options: Default::default(),
                cache: None,
            });
        const WATER_PLANAR_DOWNSAMPLE_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;

fn karis_weight(c: vec3<f32>) -> f32 {
    let luma = dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + luma);
}

// Karis-weighted 3x3 tent downsample for planar water reflections: suppresses
// 1x-MSAA geometric aliasing and single-texel HDR fireflies across bridge
// trusses and sunlit facades before trilinear mip sampling in water_surface.wgsl.
@compute @workgroup_size(8, 8, 1)
fn cs_planar_downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_dims = textureDimensions(dst_tex);
    if (id.x >= dst_dims.x || id.y >= dst_dims.y) {
        return;
    }
    let src_dims = vec2<i32>(textureDimensions(src_tex));
    let max_src = src_dims - vec2<i32>(1);
    let base = vec2<i32>(id.xy) * 2;

    var acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var dy = -1; dy <= 2; dy += 1) {
        let wy = select(0.5, 1.0, dy == 0 || dy == 1);
        for (var dx = -1; dx <= 2; dx += 1) {
            let wx = select(0.5, 1.0, dx == 0 || dx == 1);
            let p = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), max_src);
            let c = max(textureLoad(src_tex, p, 0).rgb, vec3<f32>(0.0));
            let w = wx * wy * karis_weight(c);
            acc += c * w;
            w_sum += w;
        }
    }
    textureStore(dst_tex, vec2<i32>(id.xy), vec4<f32>(acc / max(w_sum, 1e-5), 1.0));
}
"#;
        let water_planar_down_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water planar reflection downsample"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let water_planar_down_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water planar reflection downsample"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WATER_PLANAR_DOWNSAMPLE_WGSL)),
        });
        let water_planar_down_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water planar reflection downsample"),
                bind_group_layouts: &[Some(&water_planar_down_bgl)],
                immediate_size: 0,
            });
        let water_planar_down_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("water planar reflection downsample"),
                layout: Some(&water_planar_down_layout),
                module: &water_planar_down_shader,
                entry_point: Some("cs_planar_downsample"),
                compilation_options: Default::default(),
                cache: None,
            });

        let water_planar_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water planar reflection uniform"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            crate::water_reflection::WaterFrameUniform,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(64),
                    },
                    count: None,
                },
            ],
        });
        let water_planar_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water planar reflection uniform"),
            layout: &water_planar_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: water_frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: water_inv_planar_vp_buf.as_entire_binding(),
                },
            ],
        });
        let water_planar_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water planar reflection"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(water_planar_shader_source())),
        });
        let water_planar_chunk_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water planar chunk"),
                bind_group_layouts: &[
                    Some(&globals_bgl),
                    Some(&chunk_bgl),
                    Some(&water_planar_bgl),
                    Some(&sun_shadow_receiver_bgl),
                ],
                immediate_size: 0,
            });
        let water_planar_sky_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("water planar sky"),
                layout: Some(&water_planar_chunk_layout),
                vertex: wgpu::VertexState {
                    module: &water_planar_shader,
                    entry_point: Some("vs_planar_sky"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &water_planar_shader,
                    entry_point: Some("fs_planar_sky"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Equal),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let planar_full_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Uint32,
                2 => Uint8x4,
            ],
        };
        let planar_packed_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PackedSurfaceVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Uint32,
                1 => Uint32,
                2 => Uint8x4,
            ],
        };
        let make_water_planar_pipeline =
            |label: &'static str,
             vs_entry: &'static str,
             fs_entry: &'static str,
             vertex_layout: wgpu::VertexBufferLayout<'_>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&water_planar_chunk_layout),
                    vertex: wgpu::VertexState {
                        module: &water_planar_shader,
                        entry_point: Some(vs_entry),
                        compilation_options: Default::default(),
                        buffers: &[Some(vertex_layout)],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &water_planar_shader,
                        entry_point: Some(fs_entry),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: surface_primitive_state(true),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Greater),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let water_planar_full_pipeline = make_water_planar_pipeline(
            "water planar terrain full",
            "vs_planar_full",
            "fs_planar",
            planar_full_vertex_layout.clone(),
        );
        let water_planar_packed_pipeline = make_water_planar_pipeline(
            "water planar terrain packed",
            "vs_planar_packed",
            "fs_planar",
            planar_packed_vertex_layout.clone(),
        );
        let water_planar_opaque_full_pipeline = make_water_planar_pipeline(
            "water planar terrain full opaque",
            "vs_planar_full",
            "fs_planar_opaque",
            planar_full_vertex_layout,
        );
        let water_planar_opaque_packed_pipeline = make_water_planar_pipeline(
            "water planar terrain packed opaque",
            "vs_planar_packed",
            "fs_planar_opaque",
            planar_packed_vertex_layout,
        );

        let water_scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water surface scene snapshots"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            crate::water_reflection::WaterFrameUniform,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let water_surface_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dedicated physical water surface"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(water_surface_shader_source())),
        });
        let water_surface_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dedicated physical water surface"),
            bind_group_layouts: &[
                Some(&globals_bgl),
                Some(&chunk_bgl),
                Some(&water_scene_bgl),
                Some(&sun_shadow_receiver_bgl),
            ],
            immediate_size: 0,
        });
        let create_water_full_pipeline = |label, allow_discard: bool, ocean_fast: bool| {
            const OPAQUE_WATER: &[(&str, f64)] = &[("WATER_ALLOW_DISCARD", 0.0)];
            const OCEAN_FAST_WATER: &[(&str, f64)] =
                &[("WATER_ALLOW_DISCARD", 0.0), ("OPEN_OCEAN_FAST", 1.0)];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&water_surface_layout),
                vertex: wgpu::VertexState {
                    module: &water_surface_shader,
                    entry_point: Some("vs_water_full"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &water_surface_shader,
                    entry_point: Some("fs_water"),
                    compilation_options: if allow_discard {
                        Default::default()
                    } else if ocean_fast {
                        wgpu::PipelineCompilationOptions {
                            constants: OCEAN_FAST_WATER,
                            ..Default::default()
                        }
                    } else {
                        wgpu::PipelineCompilationOptions {
                            constants: OPAQUE_WATER,
                            ..Default::default()
                        }
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: surface_primitive_state(true),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 4,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let create_water_packed_pipeline = |label, allow_discard: bool, ocean_fast: bool| {
            const OPAQUE_WATER: &[(&str, f64)] = &[("WATER_ALLOW_DISCARD", 0.0)];
            const OCEAN_FAST_WATER: &[(&str, f64)] =
                &[("WATER_ALLOW_DISCARD", 0.0), ("OPEN_OCEAN_FAST", 1.0)];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&water_surface_layout),
                vertex: wgpu::VertexState {
                    module: &water_surface_shader,
                    entry_point: Some("vs_water_packed"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PackedSurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Uint32,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &water_surface_shader,
                    entry_point: Some("fs_water"),
                    compilation_options: if allow_discard {
                        Default::default()
                    } else if ocean_fast {
                        wgpu::PipelineCompilationOptions {
                            constants: OCEAN_FAST_WATER,
                            ..Default::default()
                        }
                    } else {
                        wgpu::PipelineCompilationOptions {
                            constants: OPAQUE_WATER,
                            ..Default::default()
                        }
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: surface_primitive_state(true),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 4,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let water_full_pipeline =
            create_water_full_pipeline("dedicated physical water full", true, false);
        let water_packed_pipeline =
            create_water_packed_pipeline("dedicated physical water packed", true, false);
        let water_opaque_full_pipeline =
            create_water_full_pipeline("dedicated physical water opaque full", false, false);
        let water_opaque_packed_pipeline =
            create_water_packed_pipeline("dedicated physical water opaque packed", false, false);
        let water_ocean_fast_full_pipeline =
            create_water_full_pipeline("dedicated open-ocean fast water full", false, true);
        let water_ocean_fast_packed_pipeline =
            create_water_packed_pipeline("dedicated open-ocean fast water packed", false, true);

        let waterfall_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("animated 3D waterfalls"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(waterfall_shader_source())),
        });
        let waterfall_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("animated 3D waterfalls"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&chunk_bgl), Some(&water_scene_bgl)],
            immediate_size: 0,
        });
        let waterfall_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let waterfall_full_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("animated 3D waterfalls full"),
                layout: Some(&waterfall_layout),
                vertex: wgpu::VertexState {
                    module: &waterfall_shader,
                    entry_point: Some("vs_waterfall_full"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &waterfall_shader,
                    entry_point: Some("fs_waterfall"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(waterfall_blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: surface_primitive_state(false),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let waterfall_packed_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("animated 3D waterfalls packed"),
                layout: Some(&waterfall_layout),
                vertex: wgpu::VertexState {
                    module: &waterfall_shader,
                    entry_point: Some("vs_waterfall_packed"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PackedSurfaceVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Uint32,
                            1 => Uint32,
                            2 => Uint8x4,
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &waterfall_shader,
                    entry_point: Some("fs_waterfall"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(waterfall_blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: surface_primitive_state(false),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });

        let gpu_timing = GpuTiming::new(&device, &queue);
        let indirect_supported = device
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        let force_direct_draws = vearth_platform::env::var("VEARTH_FORCE_DIRECT_DRAWS")
            .is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "on"));
        let rollout = FinalPipelinePolicy::for_gpu(GpuCapabilities {
            indirect_first_instance: indirect_supported && !force_direct_draws,
            timestamp_queries: device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
        });
        let indirect_first_instance = matches!(
            rollout.terrain_submission,
            TerrainSubmission::IndirectFirstInstance
        );
        log::info!(
            "terrain GPU arenas enabled; rollout class {} (indirect multi-draw {})",
            rollout.capability_class(),
            if indirect_first_instance {
                "enabled"
            } else if force_direct_draws {
                "disabled by VEARTH_FORCE_DIRECT_DRAWS"
            } else {
                "unavailable (direct arena fallback)"
            },
        );
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain indirect draws"),
            size: (MAX_WORLD_COMMANDS * std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>())
                as u64,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("night-light indirect draws"),
            size: (MAX_LIGHT_DRAWS * std::mem::size_of::<wgpu::util::DrawIndirectArgs>()) as u64,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (tree_asset_requests, tree_request_rx) = mpsc::channel::<TreeProfileId>();
        let (tree_result_tx, tree_asset_results) = mpsc::channel::<BuiltTreeAsset>();
        vearth_platform::thread::Builder::new()
            .name("vearth-tree-assets".into())
            .spawn(move || {
                while let Ok(profile) = tree_request_rx.recv() {
                    if tree_result_tx.send(build_tree_asset(profile)).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn near-tree asset worker");
        let buffer_uploads = BufferUploadStaging::new(&device);

        let vehicle_effects = crate::vehicle_effects::VehicleEffectRenderer::new(
            &device,
            &globals_bgl,
            &atmo_depth_bgl,
            HDR_FORMAT,
        );

        Renderer {
            device,
            queue,
            rare_surfaces,
            common_surfaces,
            player_pipeline,
            vehicle_effects,
            landmark_pipeline,
            packed_landmark_pipeline,
            tree_pipeline,
            tree_impostors,
            ground_cover,
            flora_pipeline,
            sun_shadows,
            night_pipeline,
            aurora_pipeline,
            atmo_pipeline,
            cloud_integrate_pipeline,
            cloud_resolve_pipeline,
            cloud_composite_pipeline,
            precipitation_pipeline,
            star_pipeline,
            tone_pipeline,
            tone_bgl,
            post_buf,
            post_bg,
            world_aa,
            hdr: None,
            bloom_bgl,
            bloom_prefilter_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            gtao_compute_bgl,
            gtao_blur_bgl,
            gtao_apply_bgl,
            gtao_compute_pipeline,
            gtao_blur_pipeline,
            gtao_apply_pipeline,
            volumetric_rays_bgl,
            volumetric_blur_bgl,
            volumetric_apply_bgl,
            volumetric_rays_pipeline,
            volumetric_blur_pipeline,
            volumetric_apply_pipeline,
            taa_buf,
            taa_bgl,
            taa_pipeline,
            taa_history: None,
            taa_frame_index: 0,
            taa_jitter_enabled: true,
            ambient_life_buf,
            ambient_life_bg,
            ambient_motes_pipeline,
            ambient_birds_pipeline,
            _water_ripples_tex: water_ripples_tex,
            water_ripples_view,
            _water_foam_tex: water_foam_tex,
            water_foam_view,
            _water_dummy_cloud_tex: water_dummy_cloud_tex,
            water_dummy_cloud_view,
            water_linear_clamp_samp,
            water_linear_repeat_samp,
            water_frame_buf,
            water_inv_planar_vp_buf,
            water_depth_copy_bgl,
            water_depth_copy_pipeline,
            water_hiz_base_bgl,
            water_hiz_down_bgl,
            water_hiz_base_pipeline,
            water_hiz_down_pipeline,
            water_planar_down_bgl,
            water_planar_down_pipeline,
            water_planar_bg,
            water_planar_sky_pipeline,
            water_planar_full_pipeline,
            water_planar_packed_pipeline,
            water_planar_opaque_full_pipeline,
            water_planar_opaque_packed_pipeline,
            water_scene_bgl,
            water_full_pipeline,
            water_packed_pipeline,
            water_opaque_full_pipeline,
            water_opaque_packed_pipeline,
            water_ocean_fast_full_pipeline,
            water_ocean_fast_packed_pipeline,
            waterfall_full_pipeline,
            waterfall_packed_pipeline,
            _grade_lut_texture: grade_lut_texture,
            grade_lut_view,
            grade_sampler,
            cloud_sample_bgl,
            cloud_sampler,
            cloud_targets: None,
            cloud_history: None,
            cloud_frame_index: 0,
            cloud_drift: DVec3::ZERO,
            cloud_drift_utc: None,
            atmo_depth_bgl,
            atmo_depth_bg: None,
            _atmo_lut_texture: atmo_lut_texture,
            atmo_lut_view,
            atmo_lut_sampler,
            sky_model_buf,
            lookdev_buf,
            sky_environment,
            cloud_shadows,
            aerial_lut,
            water_prepass,
            planar_feedback_gate,
            world_hiz_culler,
            terrain_atlas,
            next_chunk_uid: 1,
            hiz_depth_gen: 1,
            hiz_scene_dirty: true,
            _climate_texture: climate_texture,
            climate_view,
            climate_sampler,
            _cloud_shape_texture: cloud_shape_texture,
            cloud_shape_view,
            cloud_shape_sampler,
            milky_way_view,
            milky_way_sampler,
            star_buf,
            star_magnitudes,
            globals_buf,
            globals_bg,
            chunk_buf,
            chunk_bg,
            landmark_chunk_buf,
            landmark_chunk_bg,
            light_chunk_buf,
            light_chunk_bg,
            tree_chunk_buf,
            tree_chunk_bg,
            flora_instance_buf,
            flora_instance_bg,
            flora_index_buf,
            atlas_bg,
            vehicle_tex,
            packed_arena: MeshArena::new(
                "packed terrain vertex/index arena",
                std::mem::size_of::<PackedSurfaceVertex>() as u64,
            ),
            full_arena: MeshArena::new(
                "full-float terrain vertex/index arena",
                std::mem::size_of::<SurfaceVertex>() as u64,
            ),
            light_arena: VertexArena::new(
                "night-light vertex arena",
                std::mem::size_of::<NightLightVertex>() as u64,
            ),
            buffer_uploads,
            indirect_buf,
            light_indirect_buf,
            planar_indirect_buf: None,
            indirect_first_instance,
            resident: ResidentGpuStore::default(),
            tree_assets: std::array::from_fn(|_| None),
            tree_asset_users: [0; vearth_gen::vegetation::TREE_PROFILE_COUNT],
            tree_asset_requests,
            tree_asset_results,
            uniforms_scratch: Vec::new(),
            tree_uniforms_scratch: Vec::new(),
            shadow_models_scratch: Vec::new(),
            planar_main_visible_scratch: HashSet::new(),
            planar_grouped_scratch: BTreeMap::new(),
            planar_indirect_commands_scratch: Vec::new(),
            player_parts: Vec::new(),
            mesh_stats: GpuMeshStats::default(),
            pending_uploads: GpuUploadStats::default(),
            material_stats_enabled: vearth_platform::env::var("VEARTH_RENDER_MATERIAL_STATS")
                .is_ok_and(|value| value == "1"),
            draw_overflow_total: 0,
            draw_overflow_active: false,
            sun_shadow_overflow_active: false,
            building_night_lights_enabled: true,
            shadows: ShadowPreference::default(),
            clouds_visible: true,
            precipitation_visible: true,
            post_process_settings,
            landmark_delta_ecef: None,
            gpu_timing,
        }
    }

    pub fn set_building_night_lights_enabled(&mut self, enabled: bool) {
        self.building_night_lights_enabled = enabled;
    }

    pub fn building_night_lights_enabled(&self) -> bool {
        self.building_night_lights_enabled
    }

    pub fn shadows(&self) -> ShadowPreference {
        self.shadows
    }

    pub fn set_shadows(&mut self, shadows: ShadowPreference) {
        self.shadows = shadows;
    }

    /// Show or hide cloud geometry without changing the authoritative weather
    /// sampled by the atmosphere, surface, wind, or precipitation systems.
    pub fn set_clouds_visible(&mut self, visible: bool) {
        self.clouds_visible = visible;
    }

    pub fn clouds_visible(&self) -> bool {
        self.clouds_visible
    }

    /// Show or hide near-camera rain, snow, mixed precipitation, and hail.
    /// The sampled precipitation and all of its non-visual effects remain live.
    pub fn set_precipitation_visible(&mut self, visible: bool) {
        self.precipitation_visible = visible;
    }

    pub fn precipitation_visible(&self) -> bool {
        self.precipitation_visible
    }

    pub fn post_process_settings(&self) -> PostProcessSettings {
        self.post_process_settings
    }

    /// Enable or disable sub-pixel Halton(2, 3) TAA projection jitter.
    pub fn set_taa_jitter_enabled(&mut self, enabled: bool) {
        if self.taa_jitter_enabled != enabled {
            self.taa_jitter_enabled = enabled;
            self.taa_history = None;
            self.taa_frame_index = 0;
        }
    }

    pub fn set_post_process_settings(&mut self, settings: PostProcessSettings) {
        self.post_process_settings = settings;
        self.queue.write_buffer(
            &self.post_buf,
            0,
            bytemuck::bytes_of(&PostProcessUniform::new(self.post_process_settings)),
        );
    }

    fn update_post_process_settings(&mut self, update: impl FnOnce(&mut PostProcessSettings)) {
        let mut settings = self.post_process_settings;
        update(&mut settings);
        self.set_post_process_settings(settings);
    }

    pub fn set_color_grading_enabled(&mut self, enabled: bool) {
        self.update_post_process_settings(|settings| settings.color_grading = enabled);
    }

    pub fn set_filmic_saturation_enabled(&mut self, enabled: bool) {
        self.update_post_process_settings(|settings| settings.filmic_saturation = enabled);
    }

    /// Update the calibrator's landmark transform without touching resident
    /// terrain, vector data, GPU mesh buffers or the generation queue.
    pub fn set_landmark_calibration(
        &mut self,
        value: Option<vearth_gen::landmarks::CalibrationOverride>,
    ) {
        self.landmark_delta_ecef = value.map(landmark_delta_ecef);
    }

    /// Exact logical GPU-buffer residency for world and player meshes.
    pub fn mesh_stats(&self) -> GpuMeshStats {
        self.mesh_stats
    }

    /// Upload the player-model meshes once; `PlayerDraw::parts` indexes
    /// into this list in upload order.
    pub fn upload_player_parts(&mut self, parts: &[vearth_core::mesh::MeshBuffers]) {
        let uvs: Vec<_> = parts
            .iter()
            .map(|mesh| vec![[0.0; 2]; mesh.vertices.len()])
            .collect();
        self.upload_player_parts_with_uv(parts, &uvs);
    }

    pub fn write_vehicle_texture_layer(&self, layer: u32, levels: &[Vec<u8>]) {
        crate::vehicles::textures::write_layer(&self.queue, &self.vehicle_tex, layer, levels);
    }

    /// Decodes and writes every vehicle texture layer on this thread.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_vehicle_textures(&self) {
        for layer in 0..crate::vehicles::textures::LAYERS {
            self.write_vehicle_texture_layer(
                layer,
                &crate::vehicles::textures::decode_layer(layer),
            );
        }
    }

    pub fn upload_player_parts_with_uv(
        &mut self,
        parts: &[vearth_core::mesh::MeshBuffers],
        uvs: &[Vec<[f32; 2]>],
    ) {
        assert_eq!(parts.len(), uvs.len(), "one UV stream per player part");
        let old = MeshFootprint::from_player_parts(&self.player_parts);
        self.mesh_stats.remove_player_parts(old);
        let uploaded: Vec<PlayerPartGpu> = parts
            .iter()
            .zip(uvs)
            .map(|(mb, uv)| {
                assert_eq!(mb.vertices.len(), uv.len(), "one UV per mesh vertex");
                let vbuf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("player vb"),
                        contents: bytemuck::cast_slice(&mb.vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                let uvbuf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("player UVs"),
                        contents: bytemuck::cast_slice(uv),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                let ibuf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("player ib"),
                        contents: bytemuck::cast_slice(&mb.indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });
                PlayerPartGpu {
                    vertex_bytes: vbuf.size() + uvbuf.size(),
                    index_bytes: ibuf.size(),
                    vbuf,
                    ibuf,
                    uvbuf: Some(uvbuf),
                    index_count: mb.indices.len() as u32,
                }
            })
            .collect();
        let footprint = MeshFootprint::from_player_parts(&uploaded);
        self.mesh_stats.add_player_parts(footprint);
        self.pending_uploads.record_player_parts(footprint);
        self.player_parts = uploaded;
    }

    fn retain_tree_profiles(&mut self, trees: &[TreeInstanceGpu]) {
        let mut seen = [false; vearth_gen::vegetation::TREE_PROFILE_COUNT];
        for tree in trees {
            let idx = tree.profile as usize;
            if idx < seen.len() && !seen[idx] {
                seen[idx] = true;
                self.tree_asset_users[idx] += 1;
            }
        }
    }

    fn request_tree_profile(&mut self, profile: TreeProfileId) {
        let idx = profile as usize;
        if idx >= self.tree_assets.len() || self.tree_assets[idx].is_some() {
            return;
        }
        self.tree_assets[idx] = Some(TreeAssetState::Pending);
        if self.tree_asset_requests.send(profile).is_err() {
            self.tree_assets[idx] = None;
            log::warn!("near-tree asset worker stopped before {profile:?} could be built");
        }
    }

    fn release_tree_profiles(&mut self, trees: &[TreeInstanceGpu]) {
        let mut seen = [false; vearth_gen::vegetation::TREE_PROFILE_COUNT];
        for tree in trees {
            let idx = tree.profile as usize;
            if idx < seen.len() && !seen[idx] {
                seen[idx] = true;
                let users = &mut self.tree_asset_users[idx];
                *users = users.saturating_sub(1);
                if *users == 0 {
                    self.tree_assets[idx] = None;
                }
            }
        }
    }

    fn collect_tree_assets(&mut self) {
        while let Ok(built) = self.tree_asset_results.try_recv() {
            let idx = built.profile as usize;
            if idx >= self.tree_assets.len() || self.tree_asset_users[idx] == 0 {
                if idx < self.tree_assets.len() {
                    self.tree_assets[idx] = None;
                }
                continue;
            }
            let vbuf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tree surface vertices"),
                    contents: bytemuck::cast_slice(&built.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let (ibuf, index_format) = match built.indices {
                BuiltTreeIndices::U16(indices) => (
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("16-bit near-tree ib"),
                            contents: bytemuck::cast_slice(&indices),
                            usage: wgpu::BufferUsages::INDEX,
                        }),
                    wgpu::IndexFormat::Uint16,
                ),
                BuiltTreeIndices::U32(indices) => (
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("32-bit near-tree ib"),
                            contents: bytemuck::cast_slice(&indices),
                            usage: wgpu::BufferUsages::INDEX,
                        }),
                    wgpu::IndexFormat::Uint32,
                ),
            };
            let ready_at = match &self.tree_assets[idx] {
                Some(TreeAssetState::Ready(asset)) => asset.ready_at,
                _ => Instant::now(),
            };
            self.tree_assets[idx] = Some(TreeAssetState::Ready(TreeAssetGpu {
                vbuf,
                ibuf,
                lod_indices: built.lod_indices,
                index_format,
                height_m: built.height_m,
                radius_m: built.radius_m,
                ready_at,
            }));
        }
    }

    /// Poll completed near-tree builds and count locally referenced species
    /// still waiting for an uploaded asset; ready assets fade in separately.
    pub fn pending_tree_assets(&mut self) -> usize {
        self.collect_tree_assets();
        self.tree_assets
            .iter()
            .filter(|state| matches!(state, Some(TreeAssetState::Pending)))
            .count()
    }

    /// Remaining wall-clock fade for ready trees that can be instanced in
    /// this view. Offline captures wait before collecting render samples so
    /// device speed cannot change their geometry mix or timing distribution.
    pub fn near_tree_readiness_delay(
        &self,
        cam_pos: DVec3,
        draw_cells: &[DrawCell],
    ) -> vearth_platform::time::Duration {
        let now = Instant::now();
        draw_cells
            .iter()
            .filter_map(|draw| self.resident.get(draw.resident))
            .filter(|cell| {
                cell.trees_bound.is_some_and(|(center, radius)| {
                    center.distance(cam_pos) - radius < NEAR_TREE_FADE_OUTER_M
                }) && cell
                    .trees
                    .iter()
                    .all(|tree| tree.origin.distance(cam_pos) < NEAR_TREE_FADE_OUTER_M)
            })
            .flat_map(|cell| &cell.trees)
            .filter_map(|tree| match &self.tree_assets[tree.profile as usize] {
                Some(TreeAssetState::Ready(asset)) => Some(
                    TREE_READINESS_FADE
                        .saturating_sub(now.saturating_duration_since(asset.ready_at)),
                ),
                _ => None,
            })
            .max()
            .unwrap_or_default()
    }

    /// Queue only species that can enter the near-tree transition band.
    /// Streaming may retain many distant cells; they must not create
    /// background asset work merely by becoming resident.
    pub fn prepare_near_tree_assets(&mut self, cam_pos: DVec3, draw_cells: &[DrawCell]) {
        let mut needed = [false; vearth_gen::vegetation::TREE_PROFILE_COUNT];
        let mut to_request = Vec::new();
        let outer_sq = NEAR_TREE_FADE_OUTER_M * NEAR_TREE_FADE_OUTER_M;
        for draw in draw_cells {
            let Some(cell) = self.resident.get(draw.resident) else {
                continue;
            };
            let Some((center, radius)) = cell.trees_bound else {
                continue;
            };
            let max_dist = NEAR_TREE_FADE_OUTER_M + radius;
            if center.distance_squared(cam_pos) > max_dist * max_dist {
                continue;
            }
            for tree in &cell.trees {
                if tree.origin.distance_squared(cam_pos) <= outer_sq {
                    let idx = tree.profile as usize;
                    if idx < needed.len() && !needed[idx] {
                        needed[idx] = true;
                        to_request.push(tree.profile);
                    }
                }
            }
        }
        for profile in to_request {
            self.request_tree_profile(profile);
        }
        self.collect_tree_assets();
    }

    /// Upload one cell and return its exact logical vertex+index buffer bytes.
    pub fn upload_prepared_cell(
        &mut self,
        resident: ResidentId,
        prepared: &PreparedRenderCell,
    ) -> u64 {
        self.upload_packed_cell(resident, prepared)
    }

    /// Upload a worker-validated artifact. This path performs only bounded
    /// metadata checks, arena allocation, byte copies, and registration: it
    /// never scans vertices, generates meshes, packs vertices, or narrows
    /// indices.
    pub fn upload_packed_cell(&mut self, resident: ResidentId, packed: &PackedRenderCell) -> u64 {
        self.hiz_scene_dirty = true;
        let upload_started = Instant::now();
        let arena_pages_before = self.packed_arena.pages.len() + self.full_arena.pages.len();
        let light_pages_before = self.light_arena.pages.len();
        let mut chunks = Vec::with_capacity(packed.chunks.len());
        for chunk in &packed.chunks {
            assert!(chunk.ranges.len() <= MAX_RENDER_INDEX_RANGES);
            debug_assert!(chunk.ranges.is_empty() || !chunk.has_calibration_landmark);
            let vertex_data = chunk.vertex_bytes();
            let index_data = chunk.index_bytes();
            let dummy_vertex = [0u8; std::mem::size_of::<PackedSurfaceVertex>()];
            let dummy_index = [0u8; 4];
            let vertex_data = if vertex_data.is_empty() {
                &dummy_vertex[..]
            } else {
                vertex_data
            };
            let index_data = if index_data.is_empty() {
                &dummy_index[..]
            } else {
                index_data
            };
            let shadow_data = chunk.shadow.as_ref().map_or(&[][..], |shadow| {
                assert_eq!(shadow.indices.format(), chunk.indices.format());
                assert!(shadow.ranges.len() <= MAX_RENDER_INDEX_RANGES);
                shadow.indices.bytes()
            });
            let indices_u16 = chunk.indices.format() == TerrainIndexFormat::Uint16;
            let packed_vertices = chunk.vertices.format() == TerrainVertexFormat::Packed12;
            let index_alignment = if indices_u16 { 2 } else { 4 };
            let allocation = if packed_vertices {
                self.packed_arena.allocate_and_upload(
                    &self.device,
                    &mut self.buffer_uploads,
                    vertex_data,
                    index_data,
                    shadow_data,
                    index_alignment,
                )
            } else {
                self.full_arena.allocate_and_upload(
                    &self.device,
                    &mut self.buffer_uploads,
                    vertex_data,
                    index_data,
                    shadow_data,
                    index_alignment,
                )
            };
            let frame = ChunkFrame::of(chunk.addr);
            let model_mat = frame.model_matrix();
            let axes = frame.face_normals();
            let normal_parameters =
                world_normal_parameters(model_mat.to_cols_array().map(|value| value as f32));
            let is_water_batch =
                is_water_surface_batch(&chunk.vertices, chunk.has_calibration_landmark);
            let is_deep_open_ocean_batch = is_deep_open_ocean_batch(
                &chunk.vertices,
                chunk.has_calibration_landmark,
                is_water_batch,
            );
            let terrain_atlas_disabled = vearth_platform::env::var("VEARTH_TERRAIN_ATLAS")
                .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
            let horiz_half_m = chunk.local_bounds.half_extents[0]
                .max(chunk.local_bounds.half_extents[2])
                .max(1.0);
            // Near-vertical cliff walls (> ~51 deg sustained relief across the
            // tile) compress vertically under top-down XZ planar projection;
            // route only those sheer walls to live triplanar terrain_only.
            let has_sheer_cliff = chunk.local_bounds.half_extents[1] > 1.25 * horiz_half_m;
            let terrain_atlas_eligible = !terrain_atlas_disabled
                && chunk.is_terrain_only
                && !chunk.has_rare_surface
                && !chunk.has_calibration_landmark
                && !chunk.has_fragment_feedback
                && !is_water_batch
                && !has_sheer_cliff
                && packed.cell().level >= 11
                && vertices_within_unit_tile_xz(&chunk.vertices);
            let chunk_uid = self.next_chunk_uid;
            self.next_chunk_uid = self.next_chunk_uid.wrapping_add(1).max(1);
            chunks.push(ChunkGpu {
                detail: chunk.detail.map(|detail| {
                    (
                        model_mat.transform_point3(DVec3::from_array(detail.center.map(f64::from))),
                        f64::from(detail.radius_m),
                        f64::from(detail.min_screen_px),
                    )
                }),
                detail_visible: std::cell::Cell::new(false),
                allocation,
                vertex_bytes: allocation.vertex_bytes,
                index_bytes: allocation.index_bytes,
                index_count: chunk.indices.len() as u32,
                ranges: chunk.ranges.clone(),
                material_ranges: if self.material_stats_enabled {
                    material_range_counts(&chunk.vertices, &chunk.indices, &chunk.ranges)
                } else {
                    Vec::new()
                },
                shadow: chunk.shadow.as_ref().map(|shadow| {
                    if let Some(prefix_count) = chunk.shadow_index_prefix_count {
                        ShadowIndexGpu {
                            first_index: 0,
                            index_count: prefix_count,
                            ranges: Vec::new(),
                            max_deviation_m: shadow.max_deviation_m,
                        }
                    } else {
                        ShadowIndexGpu {
                            first_index: (index_stream_layout(
                                index_data.len() as u64,
                                shadow_data.len() as u64,
                            )
                            .0 / index_alignment) as u32,
                            index_count: shadow.indices.len() as u32,
                            ranges: shadow.ranges.clone(),
                            max_deviation_m: shadow.max_deviation_m,
                        }
                    }
                }),
                indices_u16,
                packed_vertices,
                model: model_mat,
                construction_height_phase: construction_material_origin(
                    model_mat.w_axis.truncate(),
                )[1],
                axes,
                normal_parameters,
                bound_center: DVec3::from_array(chunk.bounds.center_ecef),
                bound_radius: chunk.bounds.radius_m,
                bound_box: (!chunk.has_calibration_landmark)
                    .then(|| RenderBoxGpu::new(&frame, chunk.local_bounds)),
                has_calibration_landmark: chunk.has_calibration_landmark,
                has_fragment_feedback: chunk.has_fragment_feedback,
                has_rare_surface: chunk.has_rare_surface,
                is_terrain_only: chunk.is_terrain_only,
                arch_only: chunk.arch_only,
                chunk_uid,
                terrain_atlas_eligible,
                is_water_batch,
                is_deep_open_ocean_batch,
                is_waterfall_batch: is_waterfall_surface_batch(
                    &chunk.vertices,
                    chunk.has_calibration_landmark,
                ),
                water_altitude_m: if is_water_batch {
                    sample_water_surface_altitude_m(&chunk.vertices, model_mat)
                } else {
                    0.0
                },
                water_area_m2: chunk.water_area_m2,
            });
        }
        let new_arena_pages =
            self.packed_arena.pages.len() + self.full_arena.pages.len() - arena_pages_before;
        let lights = packed.night_lights.as_ref().map(|lights| {
            let allocation = self.light_arena.allocate_and_upload(
                &self.device,
                &mut self.buffer_uploads,
                bytemuck::cast_slice(&lights.vertices),
            );
            let frame = ChunkFrame::of(ChunkAddr {
                cell: packed.cell(),
                k: 0,
            });
            NightLightGpu {
                allocation,
                vertex_count: lights.vertices.len() as u32,
                model: frame.model_matrix(),
                axes: frame.face_normals(),
                bound_center: DVec3::from_array(lights.bounds.center_ecef),
                bound_radius: lights.bounds.radius_m,
            }
        });
        let new_light_pages = self.light_arena.pages.len() - light_pages_before;
        let trees: Vec<TreeInstanceGpu> = packed
            .tree_instances
            .iter()
            .copied()
            .map(live_tree_instance)
            .collect();
        let trees_bound = if trees.is_empty() {
            None
        } else {
            let mut lo = DVec3::splat(f64::INFINITY);
            let mut hi = DVec3::splat(f64::NEG_INFINITY);
            let mut max_h = 0.0_f64;
            for tree in &trees {
                lo = lo.min(tree.origin);
                hi = hi.max(tree.origin);
                max_h = max_h.max(f64::from(tree.height_m));
            }
            let center = (lo + hi) * 0.5;
            let mut radius_sq = 0.0_f64;
            for tree in &trees {
                radius_sq = radius_sq.max(tree.origin.distance_squared(center));
            }
            Some((center, radius_sq.sqrt() + max_h * 1.2))
        };
        let flora_frame = packed.flora_bounds.map(|bounds| {
            let frame = ChunkFrame::of(ChunkAddr {
                cell: packed.cell(),
                k: 0,
            });
            FloraFrameGpu {
                model: frame.model_matrix(),
                bound_center: DVec3::from_array(bounds.center_ecef),
                bound_radius: bounds.radius_m,
                local_y_min: bounds.local_y_min,
                local_y_max: bounds.local_y_max,
            }
        });
        let (impostor_handle, impostor_profiles_mask) =
            if let (Some((trees_center, _)), false) = (trees_bound, trees.is_empty()) {
                let mut mask = 0u64;
                let mut records = Vec::with_capacity(trees.len());
                for tree in &trees {
                    let pid = tree.profile as usize;
                    if pid < 64 {
                        mask |= 1u64 << pid;
                    }
                    let canonical_h = self.tree_impostors.canonical_height(tree.profile);
                    let scale = (f64::from(tree.height_m) / f64::from(canonical_h.max(0.1)))
                        .clamp(0.35, 2.2) as f32;
                    let local = tree.origin - trees_center;
                    records.push(crate::tree_impostor::CompactTreeImpostorGpu {
                        local_pos_scale: [local.x as f32, local.y as f32, local.z as f32, scale],
                        axis_x_rnd: [
                            tree.basis.x_axis.x as f32,
                            tree.basis.x_axis.y as f32,
                            tree.basis.x_axis.z as f32,
                            tree.rnd,
                        ],
                        axis_y_color: [
                            tree.basis.y_axis.x as f32,
                            tree.basis.y_axis.y as f32,
                            tree.basis.y_axis.z as f32,
                            tree.color_scale,
                        ],
                        axis_z_meta: [
                            tree.basis.z_axis.x as f32,
                            tree.basis.z_axis.y as f32,
                            tree.basis.z_axis.z as f32,
                            crate::tree_impostor::TreeImpostorSystem::pack_meta(tree.profile),
                        ],
                    });
                }
                let handle = self
                    .tree_impostors
                    .allocate_cell(&self.device, &self.queue, &records);
                (handle, mask)
            } else {
                (None, 0u64)
            };
        let ground_cover_bound = packed
            .ground_cover_bound
            .map(|(center, radius)| (center, f64::from(radius)));
        let ground_cover_handle = if let (Some((gc_center, _)), false) =
            (ground_cover_bound, packed.ground_cover.is_empty())
        {
            let gc_records =
                crate::ground_cover::pack_compact_ground_cover(&packed.ground_cover, gc_center);
            self.ground_cover
                .allocate_cell(&self.device, &self.queue, &gc_records)
        } else {
            None
        };
        let planar_extra_bound = {
            let mut lo = DVec3::splat(f64::INFINITY);
            let mut hi = DVec3::splat(f64::NEG_INFINITY);
            let mut count = 0usize;
            for ch in &chunks {
                if ch.index_count == 0
                    || ch.is_water_batch
                    || ch.is_waterfall_batch
                    || ch.has_calibration_landmark
                    || ch.detail.is_some()
                {
                    continue;
                }
                lo = lo.min(ch.bound_center);
                hi = hi.max(ch.bound_center);
                count += 1;
            }
            if count == 0 {
                None
            } else {
                let center = (lo + hi) * 0.5;
                let mut radius = 0.0_f64;
                for ch in &chunks {
                    if ch.index_count == 0
                        || ch.is_water_batch
                        || ch.is_waterfall_batch
                        || ch.has_calibration_landmark
                        || ch.detail.is_some()
                    {
                        continue;
                    }
                    radius = radius.max(center.distance(ch.bound_center) + ch.bound_radius);
                }
                Some((center, radius))
            }
        };
        let cell_gpu = CellGpu {
            upload_generation: 0,
            horizon: vearth_core::lod::CellHorizon::new(packed.cell()),
            chunks,
            lights,
            trees,
            trees_bound,
            impostor_handle,
            impostor_profiles_mask,
            ground_cover_handle,
            ground_cover_bound,
            flora: packed.flora.clone(),
            flora_frame,
            planar_extra_bound,
        };
        let footprint = MeshFootprint::from_cell(&cell_gpu);
        self.retain_tree_profiles(&cell_gpu.trees);
        if let Some(old) = self.resident.insert(resident, cell_gpu) {
            self.release_cell(old);
        }
        self.mesh_stats.add_world_cell(footprint);
        self.refresh_arena_capacity();
        self.mesh_stats.vertex_buffers += new_arena_pages;
        self.mesh_stats.index_buffers += new_arena_pages;
        self.mesh_stats.vertex_buffers += new_light_pages;
        self.pending_uploads.record_world_cell(footprint);
        self.pending_uploads.vertex_buffers += new_arena_pages;
        self.pending_uploads.index_buffers += new_arena_pages;
        self.pending_uploads.vertex_buffers += new_light_pages;
        let queue_upload_ns = self.buffer_uploads.take_cpu_write_ns();
        let total_ns = upload_started.elapsed().as_nanos() as u64;
        self.pending_uploads.queue_upload_ns = self
            .pending_uploads
            .queue_upload_ns
            .saturating_add(queue_upload_ns);
        self.pending_uploads.preparation_ns = self
            .pending_uploads
            .preparation_ns
            .saturating_add(total_ns.saturating_sub(queue_upload_ns));
        footprint.total_bytes()
    }

    fn refresh_arena_capacity(&mut self) {
        self.mesh_stats.arena_capacity_bytes = self.packed_arena.pages.capacity_bytes
            + self.full_arena.pages.capacity_bytes
            + self.light_arena.pages.capacity_bytes;
    }

    fn release_cell(&mut self, cell: CellGpu) {
        let footprint = MeshFootprint::from_cell(&cell);
        for chunk in &cell.chunks {
            if chunk.terrain_atlas_eligible {
                self.terrain_atlas.release_chunk(chunk.chunk_uid);
            }
            let released = if chunk.packed_vertices {
                self.packed_arena.free(chunk.allocation)
            } else {
                self.full_arena.free(chunk.allocation)
            };
            if released {
                self.mesh_stats.vertex_buffers -= 1;
                self.mesh_stats.index_buffers -= 1;
            }
        }
        if let Some(light) = &cell.lights
            && self.light_arena.free(light.allocation)
        {
            self.mesh_stats.vertex_buffers -= 1;
        }
        if let Some(handle) = cell.impostor_handle {
            self.tree_impostors.free_cell(handle);
        }
        if let Some(handle) = cell.ground_cover_handle {
            self.ground_cover.free_cell(handle);
        }
        self.release_tree_profiles(&cell.trees);
        self.mesh_stats.remove_world_cell(footprint);
        self.refresh_arena_capacity();
    }

    pub fn evict(&mut self, residents: &[ResidentId]) {
        if !residents.is_empty() {
            self.hiz_scene_dirty = true;
        }
        for &resident in residents {
            if let Some(old) = self.resident.remove(resident) {
                self.release_cell(old);
            }
        }
    }

    /// Enable fixed-size completion batches for replay attribution. This does
    /// not change query issue cadence, slot reuse, or nonblocking collection.
    pub(crate) fn set_gpu_timing_capture(&mut self, enabled: bool) {
        if let Some(timing) = self.gpu_timing.as_mut() {
            timing.capture_completed = enabled;
            if !enabled {
                timing.completed = None;
            }
        }
    }

    pub fn contains_resident(&self, resident: ResidentId) -> bool {
        self.resident.contains(resident)
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Encode one frame into `target`. `draw_cells` must be resident.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        width: u32,
        height: u32,
        cam_pos: DVec3,
        view_rot: DMat4,
        fov_y: f64,
        draw_cells: &[DrawCell],
        lighting: Lighting,
        weather: WeatherRenderState,
        player: Option<&PlayerDraw>,
    ) -> FrameStats {
        self.render_with_display_size(
            target, depth, width, height, width, height, cam_pos, view_rot, fov_y, draw_cells,
            lighting, weather, player,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_with_display_size(
        &mut self,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        width: u32,
        height: u32,
        display_width: u32,
        display_height: u32,
        cam_pos: DVec3,
        view_rot: DMat4,
        fov_y: f64,
        draw_cells: &[DrawCell],
        lighting: Lighting,
        weather: WeatherRenderState,
        player: Option<&PlayerDraw>,
    ) -> FrameStats {
        self.water_prepass.poll_readback(&self.device);
        self.prepare_near_tree_assets(cam_pos, draw_cells);
        let timing_slot = self
            .gpu_timing
            .as_mut()
            .and_then(|timing| timing.prepare_frame(&self.device));
        let gpu_timings = self.gpu_timing.as_ref().and_then(|timing| timing.latest);
        let gpu_timing_sample_id = self
            .gpu_timing
            .as_ref()
            .and_then(|timing| timing.latest.map(|_| timing.latest_frame_id));
        let cloud_active = self.clouds_visible && weather.surface[3] >= 0.0;
        let disp_w = display_width.max(1);
        let disp_h = display_height.max(1);

        let hdr_rebuilt = self.hdr.as_ref().is_none_or(|hdr| {
            hdr.width != width
                || hdr.height != height
                || hdr.display_width != disp_w
                || hdr.display_height != disp_h
                || hdr.depth != *depth
        });
        if hdr_rebuilt {
            self.hiz_depth_gen = self.hiz_depth_gen.wrapping_add(1);
            self.water_prepass
                .resize(&self.device, width.max(1), height.max(1));
            self.world_hiz_culler
                .resize(&self.device, &self.queue, width.max(1), height.max(1));
            self.world_hiz_culler.invalidate_depth_views();
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("HDR scene"),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let scene_w = width.max(1);
            let scene_h = height.max(1);
            let hiz_width = (scene_w / 2).max(1);
            let hiz_height = (scene_h / 2).max(1);
            let hiz_mip_count = 7u32.min(hiz_width.max(hiz_height).ilog2() + 1);
            let scene_color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("water opaque scene color snapshot"),
                size: wgpu::Extent3d {
                    width: scene_w,
                    height: scene_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let scene_color_view =
                scene_color_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let scene_depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("water opaque scene depth snapshot"),
                size: wgpu::Extent3d {
                    width: scene_w,
                    height: scene_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let scene_depth_view =
                scene_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_copy_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water scene depth copy"),
                layout: &self.water_depth_copy_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth),
                }],
            });
            let scene_hiz_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("water 7-mip conservative Hi-Z"),
                size: wgpu::Extent3d {
                    width: hiz_width,
                    height: hiz_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: hiz_mip_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let scene_hiz_view = scene_hiz_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let hiz_mip_views: Vec<wgpu::TextureView> = (0..hiz_mip_count)
                .map(|mip| {
                    scene_hiz_tex.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("water Hi-Z mip view"),
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            let hiz_base_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water Hi-Z base"),
                layout: &self.water_hiz_base_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&scene_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&hiz_mip_views[0]),
                    },
                ],
            });
            let mut hiz_down_bgs = Vec::with_capacity(hiz_mip_count.saturating_sub(1) as usize);
            for mip in 1..hiz_mip_count {
                let mw = (hiz_width >> mip).max(1);
                let mh = (hiz_height >> mip).max(1);
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("water Hi-Z downsample"),
                    layout: &self.water_hiz_down_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &hiz_mip_views[mip as usize],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &hiz_mip_views[(mip - 1) as usize],
                            ),
                        },
                    ],
                });
                hiz_down_bgs.push((mw, mh, bg));
            }
            let planar_w = (scene_w / 3).max(1);
            let planar_h = (scene_h / 3).max(1);
            let planar_mip_count = (planar_w.min(planar_h).ilog2().min(4) + 1).max(1);
            let planar_refl_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("water third-res planar reflection"),
                size: wgpu::Extent3d {
                    width: planar_w,
                    height: planar_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: planar_mip_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let planar_refl_view =
                planar_refl_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let planar_mip_views: Vec<wgpu::TextureView> = (0..planar_mip_count)
                .map(|mip| {
                    planar_refl_tex.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("water planar reflection mip"),
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            let planar_refl_mip0_view = planar_mip_views[0].clone();
            let mut planar_down_bgs =
                Vec::with_capacity(planar_mip_count.saturating_sub(1) as usize);
            for mip in 1..planar_mip_count {
                let mw = (planar_w >> mip).max(1);
                let mh = (planar_h >> mip).max(1);
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("water planar reflection downsample"),
                    layout: &self.water_planar_down_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &planar_mip_views[(mip - 1) as usize],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &planar_mip_views[mip as usize],
                            ),
                        },
                    ],
                });
                planar_down_bgs.push((mw, mh, bg));
            }
            let planar_refl_depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("water fifth-res planar reflection depth"),
                size: wgpu::Extent3d {
                    width: planar_w,
                    height: planar_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let planar_refl_depth_view =
                planar_refl_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let dummy_scene_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water surface scene (no clouds)"),
                layout: &self.water_scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.water_frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&scene_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&scene_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&scene_hiz_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&planar_refl_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.water_dummy_cloud_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&self.water_ripples_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(&self.water_linear_clamp_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::Sampler(&self.water_linear_repeat_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&self.water_foam_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(
                            self.water_prepass.shore_sdf_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(self.water_prepass.ssr_view()),
                    },
                ],
            });
            let water = WaterTargets {
                scene_color_tex,
                scene_color_view,
                _scene_depth_tex: scene_depth_tex,
                scene_depth_view,
                depth_copy_bg,
                _scene_hiz_tex: scene_hiz_tex,
                scene_hiz_view,
                hiz_width,
                hiz_height,
                hiz_mip_count,
                hiz_base_bg,
                hiz_down_bgs,
                _planar_refl_tex: planar_refl_tex,
                planar_refl_view,
                planar_refl_mip0_view,
                planar_down_bgs,
                _planar_refl_depth_tex: planar_refl_depth_tex,
                planar_refl_depth_view,
                dummy_scene_bg,
                cloud_scene_bgs: [None, None],
            };
            let gtao_w = (scene_w / 2).max(1);
            let gtao_h = (scene_h / 2).max(1);
            let gtao_raw_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("half-res GTAO raw"),
                size: wgpu::Extent3d {
                    width: gtao_w,
                    height: gtao_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let gtao_raw_view = gtao_raw_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gtao_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("half-res GTAO blurred"),
                size: wgpu::Extent3d {
                    width: gtao_w,
                    height: gtao_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let gtao_view = gtao_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gtao_compute_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gtao compute"),
                layout: &self.gtao_compute_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&gtao_raw_view),
                    },
                ],
            });
            let gtao_blur_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gtao blur"),
                layout: &self.gtao_blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&gtao_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&gtao_raw_view),
                    },
                ],
            });
            let gtao_apply_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gtao apply"),
                layout: &self.gtao_apply_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&gtao_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.water_linear_clamp_samp),
                    },
                ],
            });
            let gtao = GtaoTargets {
                _raw_tex: gtao_raw_tex,
                _tex: gtao_tex,
                width: gtao_w,
                height: gtao_h,
                compute_bg: gtao_compute_bg,
                blur_bg: gtao_blur_bg,
                apply_bg: gtao_apply_bg,
            };

            let vol_w = (scene_w / 4).max(1);
            let vol_h = (scene_h / 4).max(1);
            let vol_raw_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("quarter-res volumetric rays raw"),
                size: wgpu::Extent3d {
                    width: vol_w,
                    height: vol_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let vol_raw_view = vol_raw_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let vol_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("quarter-res volumetric rays blurred"),
                size: wgpu::Extent3d {
                    width: vol_w,
                    height: vol_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let vol_view = vol_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let vol_rays_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("volumetric rays"),
                layout: &self.volumetric_rays_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&vol_raw_view),
                    },
                ],
            });
            let vol_blur_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("volumetric blur"),
                layout: &self.volumetric_blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&vol_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&vol_raw_view),
                    },
                ],
            });
            let vol_apply_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("volumetric apply"),
                layout: &self.volumetric_apply_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&vol_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.water_linear_clamp_samp),
                    },
                ],
            });
            let volumetric = VolumetricTargets {
                _raw_tex: vol_raw_tex,
                _tex: vol_tex,
                width: vol_w,
                height: vol_h,
                rays_bg: vol_rays_bg,
                blur_bg: vol_blur_bg,
                apply_bg: vol_apply_bg,
            };

            let taa_history_textures: [wgpu::Texture; 2] = std::array::from_fn(|idx| {
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(if idx == 0 {
                        "taa history 0"
                    } else {
                        "taa history 1"
                    }),
                    size: wgpu::Extent3d {
                        width: disp_w,
                        height: disp_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
            });
            let taa_history_views: [wgpu::TextureView; 2] = std::array::from_fn(|idx| {
                taa_history_textures[idx].create_view(&wgpu::TextureViewDescriptor::default())
            });
            let taa_resolve_bgs: [wgpu::BindGroup; 2] = std::array::from_fn(|read_idx| {
                let write_idx = 1 - read_idx;
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("taa resolve"),
                    layout: &self.taa_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &taa_history_views[read_idx],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &taa_history_views[write_idx],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.water_linear_clamp_samp),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.taa_buf.as_entire_binding(),
                        },
                    ],
                })
            });

            let bloom_textures: [wgpu::Texture; BLOOM_MIPS] = std::array::from_fn(|mip| {
                let bw = (width >> (mip + 1)).max(1);
                let bh = (height >> (mip + 1)).max(1);
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("hdr bloom mip"),
                    size: wgpu::Extent3d {
                        width: bw,
                        height: bh,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            });
            let bloom_views: [wgpu::TextureView; BLOOM_MIPS] = std::array::from_fn(|mip| {
                bloom_textures[mip].create_view(&wgpu::TextureViewDescriptor::default())
            });
            let make_bloom_bg = |src: &wgpu::TextureView| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bloom source"),
                    layout: &self.bloom_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(src),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.grade_sampler),
                        },
                    ],
                })
            };
            let prefilter_bgs: [wgpu::BindGroup; 2] =
                std::array::from_fn(|idx| make_bloom_bg(&taa_history_views[idx]));
            let mip_bgs: [wgpu::BindGroup; BLOOM_MIPS] =
                std::array::from_fn(|mip| make_bloom_bg(&bloom_views[mip]));
            let tone_bgs: [wgpu::BindGroup; 2] = std::array::from_fn(|idx| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tone-map resources"),
                    layout: &self.tone_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&taa_history_views[idx]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.grade_lut_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.grade_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&bloom_views[0]),
                        },
                    ],
                })
            });
            let taa = TaaTargets {
                _history_textures: taa_history_textures,
                history_views: taa_history_views,
                resolve_bgs: taa_resolve_bgs,
                read_index: 0,
            };
            self.hdr = Some(HdrTarget {
                multisample: self.world_aa.targets(
                    &self.device,
                    width,
                    height,
                    HDR_FORMAT,
                    DEPTH_FORMAT,
                ),
                width,
                height,
                display_width: disp_w,
                display_height: disp_h,
                texture,
                view,
                water,
                gtao,
                volumetric,
                taa,
                bloom: BloomTargets {
                    _textures: bloom_textures,
                    views: bloom_views,
                    prefilter_bgs,
                    mip_bgs,
                },
                tone_bgs,
                depth: depth.clone(),
            });
        }
        let hdr_view = self
            .hdr
            .as_ref()
            .expect("HDR target initialized")
            .view
            .clone();

        let (cloud_width, cloud_height) = cloud_target_dimensions(width, height);
        let cloud_targets_rebuilt = cloud_active
            && self.cloud_targets.as_ref().is_none_or(|targets| {
                targets.width != cloud_width || targets.height != cloud_height
            });
        if cloud_targets_rebuilt {
            self.cloud_targets = Some(create_cloud_targets(
                &self.device,
                &self.cloud_sample_bgl,
                &self.cloud_sampler,
                width,
                height,
            ));
            self.cloud_history = None;
            self.cloud_frame_index = 0;
        }

        let atmo_bind_group_rebuilt = self
            .atmo_depth_bg
            .as_ref()
            .is_none_or(|(cached_depth, _)| cached_depth != depth);
        if atmo_bind_group_rebuilt {
            let depth_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("atmosphere sky resources"),
                layout: &self.atmo_depth_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.milky_way_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.milky_way_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.atmo_lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.atmo_lut_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.climate_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.climate_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.sky_model_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.cloud_shape_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::Sampler(&self.cloud_shape_sampler),
                    },
                ],
            });
            self.atmo_depth_bg = Some((depth.clone(), depth_bg));
        }

        let aspect = width as f64 / height as f64;
        let proj =
            glam::dcamera::rh::proj::directx::perspective_infinite_reverse(fov_y, aspect, 0.05);
        let unjittered_view_proj = proj * view_rot;
        let taa_history_valid = !hdr_rebuilt
            && self.taa_history.is_some_and(|prev| {
                let moved_m = cam_pos.distance(prev.camera_ecef);
                let prev_fwd = prev.view_rot.row(2).truncate();
                let cur_fwd = view_rot.row(2).truncate();
                moved_m < 500.0 && prev_fwd.dot(cur_fwd) > 0.5
            });
        // Scale Halton(2, 3) jitter sequence to 16 phases when temporally
        // upscaling so sub-pixel display coverage converges crisply.
        let upscaling = disp_w != width.max(1) || disp_h != height.max(1);
        let [taa_ndc_jitter_x, taa_ndc_jitter_y] = if self.taa_jitter_enabled && taa_history_valid {
            let sample = (self.taa_frame_index
                % if upscaling {
                    16
                } else {
                    TAA_HALTON_SAMPLES as u32
                })
                + 1;
            let jx = halton_radical_inverse(sample, 2) - 0.5;
            let jy = halton_radical_inverse(sample, 3) - 0.5;
            [
                jx * 2.0 / width.max(1) as f64,
                -jy * 2.0 / height.max(1) as f64,
            ]
        } else {
            [0.0, 0.0]
        };
        let view_proj =
            DMat4::from_translation(DVec3::new(taa_ndc_jitter_x, taa_ndc_jitter_y, 0.0))
                * unjittered_view_proj;
        let vp32 = Mat4::from_cols_array(&view_proj.to_cols_array().map(|v| v as f32));

        let previous_cloud_state = self.cloud_history;
        let cloud_history_valid = cloud_active
            && !cloud_targets_rebuilt
            && previous_cloud_state.is_some_and(|previous| {
                cloud_history_compatible(previous, cam_pos, weather, lighting)
            });
        let previous_view_proj =
            previous_cloud_state.map_or(unjittered_view_proj, |previous| previous.view_proj);
        let camera_to_previous =
            previous_cloud_state.map_or(DVec3::ZERO, |previous| cam_pos - previous.camera_ecef);
        let drift_elapsed = self
            .cloud_drift_utc
            .map_or(0.0, |previous| lighting.utc_seconds - previous);
        self.cloud_drift = advance_cloud_drift(
            self.cloud_drift,
            cloud_wind_ecef(cam_pos, weather.wind_low),
            drift_elapsed,
        );
        self.cloud_drift_utc = Some(lighting.utc_seconds);
        let history_sample_cap = previous_cloud_state.map_or(32.0, |previous| {
            cloud_history_sample_cap(cloud_appearance_step(
                previous.weather,
                weather,
                previous.lighting,
                lighting,
            ))
        });

        let inv_vp = view_proj.inverse();
        let ground_r = vearth_core::ellipsoid::surface_point_along(cam_pos).length();
        let surface_point = vearth_core::ellipsoid::surface_point_along(cam_pos);
        let observer_up = vearth_core::ellipsoid::geodetic_normal(surface_point);
        let solar_sine = observer_up.dot(lighting.direction_ecef) as f32;
        let sun_shadow_preparation_started = Instant::now();
        let camera_altitude_m = cam_pos.distance(surface_point);
        let shadow_policy_active = sun_shadow_policy_enabled(
            self.sun_shadows.configured,
            self.shadows,
            f64::from(solar_sine),
            camera_altitude_m,
            weather.weather5[3],
        );
        let desired_sun_shadow_cascades = if shadow_policy_active {
            if self
                .sun_shadows
                .snap_anchors_ecef
                .iter()
                .any(Option::is_none)
            {
                self.sun_shadows.snap_anchors_ecef = [Some(cam_pos); SUN_SHADOW_CASCADES];
            }
            let mut shadow_snap_anchors = self
                .sun_shadows
                .snap_anchors_ecef
                .map(|anchor| anchor.expect("Sun shadow snap anchors initialized"));
            let mut desired = build_sun_shadow_cascades(
                cam_pos,
                view_rot,
                fov_y,
                aspect,
                lighting.direction_ecef,
                camera_altitude_m,
                shadow_snap_anchors,
            );
            if let Some(provisional) = desired
                && shadow_snap_anchors
                    .iter()
                    .zip(provisional)
                    .any(|(anchor, cascade)| anchor.distance(cam_pos) > cascade.radius_m)
            {
                for index in 0..SUN_SHADOW_CASCADES {
                    let cascade = provisional[index];
                    if shadow_snap_anchors[index].distance(cam_pos) > cascade.radius_m {
                        let texel_m = 2.0 * cascade.radius_m / f64::from(SUN_SHADOW_RESOLUTION);
                        // Keep the anchor within one cascade footprint, which
                        // bounds basis-rotation error in texels independently of
                        // physical cascade size. Moving by integer light-space
                        // texels preserves the existing grid phase at the rebase.
                        shadow_snap_anchors[index] = snap_sun_shadow_center(
                            cam_pos,
                            shadow_snap_anchors[index],
                            cascade.right,
                            cascade.up,
                            texel_m,
                        );
                    }
                }
                self.sun_shadows.snap_anchors_ecef = shadow_snap_anchors.map(Some);
                desired = build_sun_shadow_cascades(
                    cam_pos,
                    view_rot,
                    fov_y,
                    aspect,
                    lighting.direction_ecef,
                    camera_altitude_m,
                    shadow_snap_anchors,
                );
            }
            desired
        } else {
            None
        };
        let receiver_plan = if self.sun_shadows.receiver_culling {
            desired_sun_shadow_cascades.map_or_else(SunShadowReceiverPlan::default, |cascades| {
                plan_sun_shadow_receivers(
                    &self.sun_shadows.rendered_cascades,
                    &self.sun_shadows.rendered_receiver_support,
                    &mut self.sun_shadows.receiver_recovery,
                    &cascades,
                    cam_pos,
                    view_rot,
                    fov_y,
                    aspect,
                    self.sun_shadows.update_frame,
                )
            })
        } else {
            SunShadowReceiverPlan::default()
        };
        // A narrowed cached map may be reused only while its stored support
        // contains every currently sampled receiver and its filter footprint.
        let receiver_refresh_mask = receiver_plan.forced_refresh_mask;
        let mut sun_shadow_preparation_ns = sun_shadow_preparation_started.elapsed().as_nanos();
        let mut sky_lighting = sky_model_lighting(
            solar_sine,
            weather.surface[2],
            weather.weather0[1],
            weather.weather1[1],
        );
        let palette_solar_sine = cam_pos.normalize().dot(lighting.direction_ecef) as f32;
        let view_sine = 3.0_f32.to_radians().sin();
        let effective_solar_sine = palette_solar_sine.max(0.001);
        let sun_horizontal = (1.0 - palette_solar_sine * palette_solar_sine)
            .max(0.0)
            .sqrt();
        let effective_length =
            (sun_horizontal * sun_horizontal + effective_solar_sine * effective_solar_sine).sqrt();
        for (sample, azimuth_cosine) in sky_lighting
            .horizon_radiance
            .iter_mut()
            .zip([1.0, 0.0, -1.0])
        {
            let cosine_gamma = (view_sine * effective_solar_sine
                + 3.0_f32.to_radians().cos() * sun_horizontal * azimuth_cosine)
                / effective_length;
            let graded = sunset_sky_grade_cpu(
                [sample[0], sample[1], sample[2]],
                view_sine,
                palette_solar_sine,
                cosine_gamma,
                camera_altitude_m as f32,
                weather.surface[2],
                weather.weather0[1],
            );
            sample[..3].copy_from_slice(&graded);
        }
        self.queue.write_buffer(
            &self.sky_model_buf,
            0,
            bytemuck::bytes_of(&sky_lighting.uniform),
        );
        self.cloud_shadows.update(
            &self.queue,
            cam_pos,
            lighting.direction_ecef,
            ground_r,
            cloud_active,
            weather.weather5[0],
        );
        let sky_visibility = SkyVisibility::at(cam_pos, lighting);
        let dark_quality = ((sky_visibility.limiting_magnitude - 4.5) / 3.1).clamp(0.0, 1.0);
        let solar_elevation_deg = (observer_up.dot(lighting.direction_ecef).clamp(-1.0, 1.0))
            .asin()
            .to_degrees() as f32;
        let overcast = smoothstep_f32(2.4, 8.5, weather.weather5[3]);
        let mut lookdev = evaluate_lookdev(
            solar_elevation_deg,
            overcast,
            weather.weather0[1],
            weather.weather6[0],
            weather.weather1[1],
            weather.weather0[2],
            dark_quality,
        );
        apply_lookdev_aerosol(
            &mut lookdev,
            weather.surface[2],
            weather.weather6[0],
            weather.weather0[1],
            solar_elevation_deg,
        );
        self.queue
            .write_buffer(&self.lookdev_buf, 0, bytemuck::bytes_of(&lookdev));
        let exposure = f64::from(lookdev.sky_zenith[3]);
        // The catalog is magnitude-sorted. Avoid processing tens of thousands
        // of faint vertices when the current city/Moon/twilight budget could
        // not reveal them; directional domes only reduce this upper bound.
        let star_draw_count =
            crate::sky::star_draw_count(&self.star_magnitudes, sky_visibility.limiting_magnitude);
        let (sin_gmst, cos_gmst) = greenwich_sidereal_time(lighting.utc_seconds).sin_cos();
        self.queue.write_buffer(
            &self.globals_buf,
            0,
            bytemuck::bytes_of(&Globals {
                view_proj: vp32.to_cols_array(),
                sun_dir: [
                    lighting.direction_ecef.x as f32,
                    lighting.direction_ecef.y as f32,
                    lighting.direction_ecef.z as f32,
                    1.0,
                ],
                moon_dir: [
                    lighting.moon_direction_ecef.x as f32,
                    lighting.moon_direction_ecef.y as f32,
                    lighting.moon_direction_ecef.z as f32,
                    lighting.moon_illumination as f32,
                ],
                // Night, twilight, Moon, cloud cover and receiver orientation
                // remain shader-owned; this is the shared daylight baseline.
                ambient: [
                    sky_lighting.daylight_ambient[0],
                    sky_lighting.daylight_ambient[1],
                    sky_lighting.daylight_ambient[2],
                    exposure as f32,
                ],
                inv_view_proj: inv_vp.to_cols_array().map(|v| v as f32),
                planet_center: [
                    -cam_pos.x as f32,
                    -cam_pos.y as f32,
                    -cam_pos.z as f32,
                    ground_r as f32,
                ],
                viewport: [
                    width.max(1) as f32,
                    height.max(1) as f32,
                    (fov_y * 0.5).tan() as f32,
                    f32::from(self.building_night_lights_enabled),
                ],
                sky: [
                    cos_gmst as f32,
                    sin_gmst as f32,
                    lighting.utc_seconds.rem_euclid(4096.0) as f32,
                    sky_visibility.local_glow,
                ],
                horizon_glow_0: sky_visibility.horizon_glow[0..4]
                    .try_into()
                    .expect("four horizon samples"),
                horizon_glow_1: sky_visibility.horizon_glow[4..8]
                    .try_into()
                    .expect("four horizon samples"),
                weather0: weather.weather0,
                weather1: weather.weather1,
                wind: weather.wind,
                surface: weather.surface,
                weather2: weather.weather2,
                weather3: weather.weather3,
                weather4: weather.weather4,
                weather5: weather.weather5,
                weather6: weather.weather6,
                wind_low: weather.wind_low,
                wind_mid: weather.wind_mid,
                wind_upper: weather.wind_upper,
                prev_view_proj: previous_view_proj.to_cols_array().map(|value| value as f32),
                camera_to_prev: [
                    camera_to_previous.x as f32,
                    camera_to_previous.y as f32,
                    camera_to_previous.z as f32,
                    drift_elapsed as f32,
                ],
                material_origin: [
                    cam_pos.x.rem_euclid(8192.0) as f32,
                    cam_pos.y.rem_euclid(8192.0) as f32,
                    cam_pos.z.rem_euclid(8192.0) as f32,
                    f32::from(cloud_active),
                ],
                // Pack TAA NDC jitter into unused `.w` lanes of aerial_sunward/aerial_side
                // so temporal cloud reprojection computes zero motion on stationary cameras.
                aerial_sunward: [
                    sky_lighting.horizon_radiance[0][0],
                    sky_lighting.horizon_radiance[0][1],
                    sky_lighting.horizon_radiance[0][2],
                    taa_ndc_jitter_x as f32,
                ],
                aerial_side: [
                    sky_lighting.horizon_radiance[1][0],
                    sky_lighting.horizon_radiance[1][1],
                    sky_lighting.horizon_radiance[1][2],
                    taa_ndc_jitter_y as f32,
                ],
                aerial_away: sky_lighting.horizon_radiance[2],
                cloud_drift: [
                    self.cloud_drift.x as f32,
                    self.cloud_drift.y as f32,
                    self.cloud_drift.z as f32,
                    history_sample_cap,
                ],
                temporal: [
                    f32::from(cloud_history_valid),
                    // Keep the 4x4 slot index in the low bits, but do not
                    // repeat the same four ray offsets every 64 frames.
                    (self.cloud_frame_index & 4095) as f32,
                    previous_cloud_state.map_or(0.0, |previous| previous.lightning_flash),
                    lighting.utc_seconds.rem_euclid(3_600.0) as f32,
                ],
            }),
        );

        let planes = frustum_planes(&unjittered_view_proj);
        let tree_pixel_scale = f64::from(height) / (2.0 * (fov_y * 0.5).tan());

        let taa_prev_vp = self
            .taa_history
            .map_or(unjittered_view_proj, |prev| prev.unjittered_view_proj);
        let taa_cam_delta = self
            .taa_history
            .map_or(DVec3::ZERO, |prev| cam_pos - prev.camera_ecef);
        self.queue.write_buffer(
            &self.taa_buf,
            0,
            bytemuck::bytes_of(&TaaUniform {
                unjittered_view_proj: unjittered_view_proj.to_cols_array().map(|v| v as f32),
                prev_unjittered_view_proj: taa_prev_vp.to_cols_array().map(|v| v as f32),
                inv_jittered_view_proj: inv_vp.to_cols_array().map(|v| v as f32),
                camera_to_prev_valid: [
                    taa_cam_delta.x as f32,
                    taa_cam_delta.y as f32,
                    taa_cam_delta.z as f32,
                    if taa_history_valid { 1.0 } else { 0.0 },
                ],
                jitter_inv_size: [
                    taa_ndc_jitter_x as f32,
                    taa_ndc_jitter_y as f32,
                    1.0 / disp_w as f32,
                    1.0 / disp_h as f32,
                ],
            }),
        );

        struct VisibleChunk<'a> {
            cell: CellId,
            chunk_index: usize,
            chunk: &'a ChunkGpu,
            fade: f32,
            distance_sq: f64,
        }

        struct VisibleLight<'a> {
            cell: CellId,
            light: &'a NightLightGpu,
            fade: f32,
            distance_sq: f64,
        }

        struct VisibleTree<'a> {
            cell: CellId,
            is_primary: bool,
            lod: usize,
            lod_alpha: f32,
            profile: TreeProfileId,
            asset: &'a TreeAssetGpu,
            model: DMat4,
            axes: [DVec3; 3],
            fade: f32,
            near_blend: f32,
            color_scale: f32,
            distance_sq: f64,
        }

        struct ImpostorCellCandidate {
            cell: CellId,
            fade: f32,
            impostor_blend: f32,
            dist_sq: f64,
            center_rel: DVec3,
            handle: crate::tree_impostor::ImpostorArenaHandle,
            profiles_mask: u64,
        }

        struct GroundCoverCellCandidate {
            fade: f32,
            dist_sq: f64,
            fully_inside: bool,
            center_rel: DVec3,
            handle: crate::ground_cover::GroundCoverArenaHandle,
        }

        struct ShadowChunk<'a> {
            key: SunShadowCasterKey,
            cell: CellId,
            chunk_index: usize,
            chunk: &'a ChunkGpu,
            cascade_mask: u8,
            distance_sq: f64,
        }

        let visibility_started = Instant::now();
        let horizon = vearth_core::lod::HorizonCuller::new(cam_pos);
        let mut horizon_draws = Vec::with_capacity(draw_cells.len());
        let mut visible: Vec<VisibleChunk<'_>> = Vec::new();
        let mut visible_lights: Vec<VisibleLight<'_>> = Vec::new();
        let mut visible_trees: Vec<VisibleTree<'_>> = Vec::new();
        let mut shadow_chunks: Vec<ShadowChunk<'_>> = Vec::new();
        let mut shadow_candidates = std::mem::take(&mut self.sun_shadows.candidate_scratch);
        shadow_candidates.clear();
        let mut caster_probes: [SunShadowCasterProbe; SUN_SHADOW_CASCADES] =
            std::array::from_fn(|_| SunShadowCasterProbe::default());
        let caster_probe_epoch = self.sun_shadows.update_frame.wrapping_add(1);
        let population_cascades = desired_sun_shadow_cascades.map(|desired| {
            std::array::from_fn(|index| {
                self.sun_shadows.rendered_cascades[index].unwrap_or(desired[index])
            })
        });
        // Population changes retain the established cadence. Receiver support
        // escape must refresh before reuse, including otherwise ineligible slots.
        let possible_shadow_updates = desired_sun_shadow_cascades.map_or(0, |desired| {
            select_sun_shadow_updates(
                &self.sun_shadows.rendered_cascades,
                &desired,
                0b11,
                self.sun_shadows.active_last_frame,
                self.sun_shadows.update_frame,
                false,
            ) | receiver_refresh_mask
        });
        let shadow_max_cam_dist = match (&desired_sun_shadow_cascades, &population_cascades) {
            (Some(desired), Some(rendered)) if possible_shadow_updates != 0 => desired
                .iter()
                .chain(rendered.iter())
                .enumerate()
                .filter(|(i, _)| possible_shadow_updates & (1 << (i % SUN_SHADOW_CASCADES)) != 0)
                .map(|(_, c)| {
                    let c_dist = (c.center_ecef - cam_pos).length();
                    let z_extent = c.depth_extent_m.max(c.radius_m);
                    let box_diag = (2.0 * c.radius_m * c.radius_m + z_extent * z_extent).sqrt();
                    c_dist + box_diag
                })
                .fold(0.0_f64, f64::max),
            _ => 0.0,
        };
        let mut near_tree_cells: HashMap<CellId, f32> = HashMap::new();
        let mut impostor_cells: Vec<ImpostorCellCandidate> = Vec::new();
        let mut ground_cover_cells: Vec<GroundCoverCellCandidate> = Vec::new();
        let mut needed_impostor_profiles: Vec<TreeProfileId> = Vec::new();
        let mut seen_impostor_profiles = [false; vearth_gen::vegetation::TREE_PROFILE_COUNT];
        let mut tree_instance_count = 0usize;
        let track_ambient_life = camera_altitude_m < AMBIENT_LIFE_MAX_ALT_M;
        let mut ambient_best_surface_dist_sq = f64::INFINITY;
        let mut ambient_local_surface_alt_m = 0.0_f64;
        let mut ambient_near_land_present = false;
        let mut resident_draw_cells = 0usize;
        let mut missing_draw_cells = 0usize;
        let mut candidate_chunks = 0usize;
        let mut culled = 0usize;
        let mut culled_horizon = 0usize;
        for dc in draw_cells {
            let Some(cg) = self.resident.get(dc.resident) else {
                missing_draw_cells += 1;
                continue;
            };
            resident_draw_cells += 1;
            candidate_chunks += cg.chunks.len();
            // Behind-the-planet test at draw time: the wanted set applies
            // it at streaming cadence (~120 ms), but fallback ancestors and
            // fast camera motion can put fully-hidden cells in the draw
            // list between refreshes.
            if horizon.culled_cap(cg.horizon) {
                culled_horizon += cg.chunks.len();
                continue;
            }
            horizon_draws.push((dc, cg));
            if let Some(light) = &cg.lights
                && night_light_cell_can_contribute(
                    self.building_night_lights_enabled,
                    lighting,
                    light.bound_center,
                    light.bound_radius,
                )
            {
                let rel = light.bound_center - cam_pos;
                if sphere_visible(&planes, rel, light.bound_radius) {
                    visible_lights.push(VisibleLight {
                        cell: dc.cell,
                        light,
                        fade: dc.fade,
                        distance_sq: rel.length_squared(),
                    });
                }
            }
            if let Some((trees_center, trees_radius)) = cg.trees_bound {
                let trees_rel = trees_center - cam_pos;
                let trees_dist_sq = trees_rel.length_squared();
                let imp_reach = IMPOSTOR_TREE_OUTER_M + trees_radius;
                if trees_dist_sq < imp_reach * imp_reach
                    && sphere_visible(&planes, trees_rel, trees_radius)
                {
                    let trees_fully_inside = sphere_fully_inside(&planes, trees_rel, trees_radius);
                    let near_reach = NEAR_TREE_FADE_OUTER_M + trees_radius;
                    let near_blend = if trees_dist_sq < near_reach * near_reach {
                        tree_cell_readiness_blend(&cg.trees, cam_pos, |profile| {
                            match &self.tree_assets[profile as usize] {
                                Some(TreeAssetState::Ready(asset)) => Some(
                                    visibility_started.saturating_duration_since(asset.ready_at),
                                ),
                                _ => None,
                            }
                        })
                    } else {
                        0.0
                    };
                    if near_blend > 0.0 {
                        near_tree_cells.insert(dc.cell, near_blend);
                        for tree in &cg.trees {
                            let Some(TreeAssetState::Ready(asset)) =
                                &self.tree_assets[tree.profile as usize]
                            else {
                                continue;
                            };
                            let scale = live_tree_scale(tree, asset);
                            let height = f64::from(asset.height_m) * scale;
                            let center = tree.origin + tree.basis.y_axis * (height * 0.5);
                            let rel = center - cam_pos;
                            let is_visible = if trees_fully_inside {
                                true
                            } else {
                                let radius =
                                    (f64::from(asset.radius_m) * scale).hypot(height * 0.5);
                                sphere_visible(&planes, rel, radius)
                            };
                            if is_visible {
                                let model = live_tree_model_with_scale(tree, scale);
                                let rel_dist_sq = rel.length_squared();
                                let projected_height =
                                    height * tree_pixel_scale / rel_dist_sq.sqrt().max(1.0);
                                let (assignments, count) = tree_lod_assignments(projected_height);
                                tree_instance_count += 1;
                                for (ai, assignment) in assignments[..count].iter().enumerate() {
                                    visible_trees.push(VisibleTree {
                                        cell: dc.cell,
                                        is_primary: ai == 0,
                                        lod: assignment.lod,
                                        lod_alpha: assignment.alpha,
                                        profile: tree.profile,
                                        asset,
                                        model,
                                        axes: [
                                            tree.basis.x_axis,
                                            tree.basis.y_axis,
                                            tree.basis.z_axis,
                                        ],
                                        fade: dc.fade,
                                        near_blend,
                                        color_scale: tree.color_scale,
                                        distance_sq: rel_dist_sq,
                                    });
                                }
                            }
                        }
                    }
                    // Queue every cell with an impostor arena handle before
                    // `admit_tree_cells` runs; cells whose 3D near trees are
                    // admitted at `near_blend >= 1.0` are filtered afterward so
                    // `MAX_TREE_DRAWS` overflow falls back seamlessly to
                    // impostors instead of leaving bare holes.
                    if let Some(handle) = cg.impostor_handle {
                        let impostor_blend =
                            impostor_tree_blend(trees_dist_sq.sqrt() + trees_radius);
                        if impostor_blend > 0.0 {
                            impostor_cells.push(ImpostorCellCandidate {
                                cell: dc.cell,
                                fade: dc.fade,
                                impostor_blend,
                                dist_sq: trees_dist_sq,
                                center_rel: trees_rel,
                                handle,
                                profiles_mask: cg.impostor_profiles_mask,
                            });
                        }
                    }
                }
            }
            if let (Some((gc_center, gc_radius)), Some(gc_handle)) =
                (cg.ground_cover_bound, cg.ground_cover_handle)
            {
                let gc_rel = gc_center - cam_pos;
                let gc_dist_sq = gc_rel.length_squared();
                let gc_reach = crate::ground_cover::GROUND_COVER_OUTER_M + gc_radius;
                if gc_dist_sq < gc_reach * gc_reach && sphere_visible(&planes, gc_rel, gc_radius) {
                    ground_cover_cells.push(GroundCoverCellCandidate {
                        fade: dc.fade,
                        dist_sq: gc_dist_sq,
                        fully_inside: sphere_fully_inside(&planes, gc_rel, gc_radius),
                        center_rel: gc_rel,
                        handle: gc_handle,
                    });
                }
            }
            let cell_has_flora = track_ambient_life
                && (!cg.trees.is_empty()
                    || cg.ground_cover_handle.is_some()
                    || !cg.flora.is_empty());
            for (chunk_index, ch) in cg.chunks.iter().enumerate() {
                if track_ambient_life && ch.detail.is_none() {
                    let rel_amb = ch.bound_center - cam_pos;
                    let horiz = rel_amb - observer_up * rel_amb.dot(observer_up);
                    let d_horiz_sq = horiz.length_squared();
                    let need_best = d_horiz_sq < ambient_best_surface_dist_sq;
                    let near_reach = ch.bound_radius + 600.0;
                    let need_near_land =
                        !ambient_near_land_present && d_horiz_sq <= near_reach * near_reach;
                    if need_near_land && cell_has_flora && !need_best {
                        ambient_near_land_present = true;
                    } else if need_best
                        || (need_near_land && !ch.is_water_batch && !ch.is_waterfall_batch)
                    {
                        let chunk_alt_m = ch.bound_center.length() - ground_r;
                        if need_best {
                            ambient_best_surface_dist_sq = d_horiz_sq;
                            ambient_local_surface_alt_m = chunk_alt_m.max(0.0);
                        }
                        if need_near_land
                            && (cell_has_flora
                                || (!ch.is_water_batch
                                    && !ch.is_waterfall_batch
                                    && chunk_alt_m > 1.5))
                        {
                            ambient_near_land_present = true;
                        }
                    }
                }
                if !ch.admit_detail(cam_pos, tree_pixel_scale) {
                    continue;
                }
                let (bound_center, bound_radius) = landmark_aware_chunk_bounds(
                    ch.bound_center,
                    ch.bound_radius,
                    ch.has_calibration_landmark,
                    self.landmark_delta_ecef,
                );
                let projection_padding =
                    camera_relative_render_padding(bound_center, bound_radius, cam_pos);
                let bound_radius = bound_radius + projection_padding;
                let rel = bound_center - cam_pos;
                let rel_dist_sq = rel.length_squared();
                if let (Some(desired), Some(rendered)) =
                    (&desired_sun_shadow_cascades, &population_cascades)
                    && ch.index_count != 0
                    && !ch.is_water_batch
                    && !ch.is_waterfall_batch
                    && possible_shadow_updates != 0
                    && rel_dist_sq <= (shadow_max_cam_dist + bound_radius).powi(2)
                {
                    let key = SunShadowCasterKey {
                        resident: dc.resident,
                        upload_generation: cg.upload_generation,
                        chunk_index,
                    };
                    let mut rendered_mask = sun_shadow_box_mask_for_updates(
                        rendered,
                        bound_center,
                        bound_radius,
                        ch.bound_box.as_ref(),
                        projection_padding,
                        possible_shadow_updates,
                    );
                    if ch.detail.is_some() {
                        rendered_mask &= !0b10;
                    }
                    let rendered_mask = sun_shadow_receiver_mask(
                        &self.sun_shadows.rendered_receiver_support,
                        bound_center,
                        bound_radius,
                        ch.bound_box.as_ref(),
                        projection_padding,
                        rendered_mask,
                    );
                    for cascade in 0..SUN_SHADOW_CASCADES {
                        if rendered_mask & (1 << cascade) != 0 {
                            caster_probes[cascade].observe(
                                &mut self.sun_shadows.caster_populations[cascade],
                                key,
                                ch.has_calibration_landmark,
                                caster_probe_epoch,
                            );
                        }
                    }
                    let mut cascade_mask = sun_shadow_box_mask_for_updates(
                        desired,
                        bound_center,
                        bound_radius,
                        ch.bound_box.as_ref(),
                        projection_padding,
                        possible_shadow_updates,
                    );
                    // Sub-texel building detail ledges cannot resolve in the far
                    // cascade; excluding them avoids wasted shadow triangles in
                    // dense cities while keeping every terrain/cliff caster intact.
                    if ch.detail.is_some() {
                        cascade_mask &= !0b10;
                    }
                    let cascade_mask = sun_shadow_receiver_mask(
                        &receiver_plan.supports,
                        bound_center,
                        bound_radius,
                        ch.bound_box.as_ref(),
                        projection_padding,
                        cascade_mask,
                    );
                    if cascade_mask != 0 {
                        shadow_candidates.push(SunShadowCandidate {
                            key,
                            cell: dc.cell,
                            cascade_mask,
                            distance_sq: rel_dist_sq,
                        });
                    }
                }
                if !sphere_visible(&planes, rel, bound_radius)
                    || ch
                        .bound_box
                        .as_ref()
                        .is_some_and(|bounds| !bounds.visible(&planes, rel, projection_padding))
                {
                    culled += 1;
                    continue;
                }
                visible.push(VisibleChunk {
                    cell: dc.cell,
                    chunk_index,
                    chunk: ch,
                    fade: dc.fade,
                    distance_sq: rel_dist_sq,
                });
            }
        }

        let shadow_caster_selection_started = Instant::now();
        let caster_dirty_mask =
            caster_probes
                .iter()
                .enumerate()
                .fold(0_u8, |mask, (cascade, probe)| {
                    mask | (u8::from(!probe.matches(
                        &self.sun_shadows.caster_populations[cascade],
                        self.landmark_delta_ecef,
                    )) << cascade)
                });
        let sun_shadow_update_mask = if let Some(desired) = desired_sun_shadow_cascades {
            let update_mask = select_sun_shadow_updates(
                &self.sun_shadows.rendered_cascades,
                &desired,
                caster_dirty_mask | receiver_plan.reentry_dirty_mask,
                self.sun_shadows.active_last_frame,
                self.sun_shadows.update_frame,
                player.is_some() || self.sun_shadows.caster_populations[0].had_player,
            ) | receiver_refresh_mask;
            for (index, cascade) in desired.iter().copied().enumerate() {
                if update_mask & (1 << index) != 0 {
                    self.sun_shadows.rendered_cascades[index] = Some(cascade);
                    self.queue.write_buffer(
                        &self.sun_shadows.pass_bufs[index],
                        0,
                        bytemuck::bytes_of(&ShadowPassU {
                            light_view_proj: cascade
                                .light_view_proj
                                .to_cols_array()
                                .map(|value| value as f32),
                        }),
                    );
                }
            }
            commit_sun_shadow_receivers(
                &mut self.sun_shadows.rendered_receiver_support,
                &mut self.sun_shadows.receiver_recovery,
                receiver_plan,
                update_mask,
            );
            self.sun_shadows.active_last_frame = true;
            self.sun_shadows.update_frame = self.sun_shadows.update_frame.wrapping_add(1);
            update_mask
        } else {
            self.sun_shadows.active_last_frame = false;
            0
        };
        let rendered_sun_shadow_cascades = if shadow_policy_active
            && let [Some(near), Some(far)] = self.sun_shadows.rendered_cascades
        {
            Some([near, far])
        } else {
            None
        };
        let sun_shadow_active = rendered_sun_shadow_cascades.is_some();
        let shadow_uniform = if let Some(cascades) = &rendered_sun_shadow_cascades {
            let near_end = cascades[0].split_far_m as f32;
            let far_end = cascades[1].split_far_m as f32;
            let inverse_near_depth = (2.0 * cascades[0].depth_extent_m).recip() as f32;
            let inverse_far_depth = (2.0 * cascades[1].depth_extent_m).recip() as f32;
            let near_texel_m =
                ((2.0 * cascades[0].radius_m) / f64::from(SUN_SHADOW_RESOLUTION)) as f32;
            let far_texel_m =
                ((2.0 * cascades[1].radius_m) / f64::from(SUN_SHADOW_RESOLUTION)) as f32;
            let near_matrix = sun_shadow_matrix(
                cascades[0].center_ecef - cam_pos,
                cascades[0].right,
                cascades[0].up,
                cascades[0].forward,
                cascades[0].radius_m,
                cascades[0].depth_extent_m,
            );
            let far_matrix = sun_shadow_matrix(
                cascades[1].center_ecef - cam_pos,
                cascades[1].right,
                cascades[1].up,
                cascades[1].forward,
                cascades[1].radius_m,
                cascades[1].depth_extent_m,
            );
            SunShadowU {
                light_view_proj_0: near_matrix.to_cols_array().map(|value| value as f32),
                light_view_proj_1: far_matrix.to_cols_array().map(|value| value as f32),
                splits: [near_end, far_end, near_end * 0.84, far_end * 0.88],
                tuning: [
                    1.0 / SUN_SHADOW_RESOLUTION as f32,
                    self.shadows.strength(),
                    0.35 * inverse_near_depth,
                    0.75 * inverse_near_depth,
                ],
                normal_bias: [
                    near_texel_m,
                    far_texel_m,
                    inverse_near_depth,
                    inverse_far_depth,
                ],
            }
        } else {
            SunShadowU {
                light_view_proj_0: DMat4::IDENTITY.to_cols_array().map(|value| value as f32),
                light_view_proj_1: DMat4::IDENTITY.to_cols_array().map(|value| value as f32),
                splits: [0.0; 4],
                tuning: [1.0 / SUN_SHADOW_RESOLUTION as f32, 0.0, 0.0, 0.0],
                normal_bias: [0.0; 4],
            }
        };
        self.queue.write_buffer(
            &self.sun_shadows.receiver_buf,
            0,
            bytemuck::bytes_of(&shadow_uniform),
        );
        for candidate in &shadow_candidates {
            let cascade_mask = candidate.cascade_mask & sun_shadow_update_mask;
            if cascade_mask != 0 {
                let cell = self
                    .resident
                    .get(candidate.key.resident)
                    .expect("classified shadow resident remains live for this frame");
                let chunk = &cell.chunks[candidate.key.chunk_index];
                shadow_chunks.push(ShadowChunk {
                    key: candidate.key,
                    cell: candidate.cell,
                    chunk_index: candidate.key.chunk_index,
                    chunk,
                    cascade_mask,
                    distance_sq: candidate.distance_sq,
                });
            }
        }
        sun_shadow_preparation_ns += shadow_caster_selection_started.elapsed().as_nanos();

        let flora_preparation_started = Instant::now();
        let resident_flora_cells = self.mesh_stats.flora_cells;
        let mut visible_flora: Vec<VisibleFloraUnit<'_>> = Vec::new();
        if resident_flora_cells > 0 {
            for &(dc, cg) in &horizon_draws {
                let Some(frame) = cg.flora_frame else {
                    continue;
                };
                let rel = frame.bound_center - cam_pos;
                if !sphere_visible(&planes, rel, frame.bound_radius) {
                    continue;
                }
                // Distance to the closest point in the flora-bearing cell prism
                // admits an intersecting edge without treating a large cell's
                // horizontal bound as if vegetation extended upward to camera.
                let distance_m = flora_frame_distance(frame, cam_pos);
                let (assignments, assignment_count) = flora_lod_assignments(distance_m);
                if assignment_count == 0 {
                    continue;
                }
                for (descriptor_index, descriptor) in cg.flora.iter().enumerate() {
                    visible_flora.push(VisibleFloraUnit {
                        cell: dc.cell,
                        descriptor_index,
                        descriptor,
                        frame,
                        terrain_fade: dc.fade,
                        distance_m,
                        assignments,
                        assignment_count,
                    });
                }
            }
        }
        let mut prepared_flora = prepare_flora(visible_flora, cam_pos, resident_flora_cells);
        prepared_flora.stats.cpu_preparation_ms =
            flora_preparation_started.elapsed().as_secs_f64() * 1e3;
        let cpu_visibility_ms = visibility_started.elapsed().as_secs_f64() * 1e3;

        // The app's fade map is hash-backed, so its iteration order changes
        // across processes. Front-to-back order makes admission deterministic
        // and improves early depth rejection; canonical address + k-order are
        // stable tie-breakers. Depth testing keeps visual output unchanged.
        let sorting_started = Instant::now();
        visible.sort_unstable_by(|a, b| {
            a.chunk
                .detail
                .is_some()
                .cmp(&b.chunk.detail.is_some())
                .then_with(|| a.distance_sq.total_cmp(&b.distance_sq))
                .then_with(|| a.cell.cmp(&b.cell))
                .then_with(|| a.chunk_index.cmp(&b.chunk_index))
        });
        visible_lights.sort_unstable_by(|a, b| {
            a.distance_sq
                .total_cmp(&b.distance_sq)
                .then_with(|| a.cell.cmp(&b.cell))
        });
        visible_trees.sort_unstable_by(|a, b| {
            a.distance_sq
                .total_cmp(&b.distance_sq)
                .then_with(|| a.cell.cmp(&b.cell))
                .then_with(|| a.lod.cmp(&b.lod))
        });
        shadow_chunks.sort_unstable_by(|a, b| {
            a.chunk
                .detail
                .is_some()
                .cmp(&b.chunk.detail.is_some())
                .then_with(|| {
                    a.cascade_mask
                        .trailing_zeros()
                        .cmp(&b.cascade_mask.trailing_zeros())
                })
                .then_with(|| a.distance_sq.total_cmp(&b.distance_sq))
                .then_with(|| a.cell.cmp(&b.cell))
                .then_with(|| a.chunk_index.cmp(&b.chunk_index))
        });
        let (admitted_shadow_chunks, sun_shadow_capacity_drops) =
            sun_shadow_capacity(shadow_chunks.len());
        shadow_chunks.truncate(admitted_shadow_chunks);
        if sun_shadow_capacity_drops > 0 {
            if !self.sun_shadow_overflow_active {
                log::error!(
                    "Sun shadow caster capacity exceeded: explicitly dropping {sun_shadow_capacity_drops} distant chunk(s) above {MAX_SHADOW_CHUNKS}"
                );
            }
            self.sun_shadow_overflow_active = true;
        } else if self.sun_shadow_overflow_active {
            log::info!("Sun shadow caster population recovered below {MAX_SHADOW_CHUNKS}");
            self.sun_shadow_overflow_active = false;
        }
        if visible_trees.len() > MAX_TREE_DRAWS {
            log::warn!(
                "near-tree draw capacity exceeded: dropping {} distant instance(s)",
                visible_trees.len() - MAX_TREE_DRAWS
            );
            // Admission is per cell, matching the fallback's transition
            // uniform. Dropping one instance must never leave a hole where
            // that cell has already hidden its streamed tree surfaces.
            let accepted =
                admit_tree_cells(visible_trees.iter().map(|tree| tree.cell), MAX_TREE_DRAWS);
            near_tree_cells.retain(|cell, _| accepted.contains(cell));
            visible_trees.retain(|tree| accepted.contains(&tree.cell));
            tree_instance_count = visible_trees.iter().filter(|tree| tree.is_primary).count();
        }
        // Sort qualifying impostor cells front-to-back (~200-800 cells) and build
        // a tiny cell table (~10-35 KB) for GPU compute culling + draw_indirect,
        // eliminating per-frame CPU tree iteration and multi-MB buffer re-uploads.
        impostor_cells.sort_unstable_by(|a, b| {
            a.dist_sq
                .total_cmp(&b.dist_sq)
                .then_with(|| a.cell.cmp(&b.cell))
        });
        let mut active_impostor_cells =
            Vec::<crate::tree_impostor::ActiveImpostorCellGpu>::with_capacity(impostor_cells.len());
        let mut combined_impostor_profiles_mask = 0u64;
        for cand in &impostor_cells {
            let near_blend = near_tree_cells.get(&cand.cell).copied().unwrap_or(0.0);
            if near_blend >= 1.0 {
                continue;
            }
            combined_impostor_profiles_mask |= cand.profiles_mask;
            active_impostor_cells.push(crate::tree_impostor::ActiveImpostorCellGpu {
                cell_center_rel_fade: [
                    cand.center_rel.x as f32,
                    cand.center_rel.y as f32,
                    cand.center_rel.z as f32,
                    cand.fade,
                ],
                blend_and_range: [
                    cand.impostor_blend,
                    near_blend,
                    f32::from_bits(cand.handle.offset),
                    f32::from_bits(cand.handle.count),
                ],
                prefix_pad: [0; 4],
            });
            near_tree_cells
                .entry(cand.cell)
                .and_modify(|existing| *existing = existing.max(cand.impostor_blend))
                .or_insert(cand.impostor_blend);
        }
        for (pid, seen) in seen_impostor_profiles.iter_mut().enumerate() {
            if pid < 64 && (combined_impostor_profiles_mask & (1u64 << pid)) != 0 && !*seen {
                *seen = true;
                needed_impostor_profiles.push(vearth_gen::vegetation::TREE_PROFILES[pid].id);
            }
        }
        ground_cover_cells.sort_unstable_by(|a, b| a.dist_sq.total_cmp(&b.dist_sq));
        let mut active_ground_cover_cells =
            Vec::<crate::ground_cover::ActiveGroundCoverCellGpu>::with_capacity(
                ground_cover_cells.len(),
            );
        for cand in &ground_cover_cells {
            active_ground_cover_cells.push(crate::ground_cover::ActiveGroundCoverCellGpu {
                cell_center_rel_fade: [
                    cand.center_rel.x as f32,
                    cand.center_rel.y as f32,
                    cand.center_rel.z as f32,
                    cand.fade,
                ],
                range_and_flags: [
                    f32::from_bits(cand.handle.offset),
                    f32::from_bits(cand.handle.count),
                    if cand.fully_inside { 1.0 } else { 0.0 },
                    0.0,
                ],
                prefix_pad: [0; 4],
            });
        }
        let dropped_light_cells = visible_lights.len().saturating_sub(MAX_LIGHT_DRAWS);
        if dropped_light_cells > 0 {
            log::error!(
                "night-light draw capacity exceeded: dropping {dropped_light_cells} cell(s)"
            );
            visible_lights.truncate(MAX_LIGHT_DRAWS);
        }
        let visible_chunks = visible.len();
        let cpu_sorting_ms = sorting_started.elapsed().as_secs_f64() * 1e3;

        // Reserve capacity for the on-screen player before admitting world
        // chunks. Previously an overflowing world silently consumed all slots
        // and made the drone disappear.
        let mut invalid_player_parts = 0usize;
        let requested_player_parts = player.map_or(&[][..], |pd| pd.parts.as_slice());
        let mut admitted_player_parts: Vec<usize> =
            Vec::with_capacity(requested_player_parts.len());
        for &pi in requested_player_parts {
            if self
                .player_parts
                .get(pi)
                .is_some_and(|p| p.index_count != 0)
            {
                admitted_player_parts.push(pi);
            } else {
                invalid_player_parts += 1;
            }
        }
        let player_parts_requested = admitted_player_parts.len();
        let admission = admit_draws(visible.len(), player_parts_requested);
        let dropped_chunks = admission.dropped_world;
        admitted_player_parts.truncate(admission.player);
        let dropped_player_parts = admission.dropped_player;
        visible.truncate(admission.world);

        let dropped_this_frame = dropped_chunks + dropped_player_parts;
        if dropped_this_frame > 0 {
            self.draw_overflow_total += dropped_this_frame as u64;
            if !self.draw_overflow_active {
                log::error!(
                    "renderer draw capacity exceeded: {} visible world chunks + {} player parts, capacity {}; explicitly dropped {} world chunks and {} player parts",
                    visible_chunks,
                    player_parts_requested,
                    MAX_DRAWS,
                    dropped_chunks,
                    dropped_player_parts,
                );
            }
            self.draw_overflow_active = true;
        } else if self.draw_overflow_active {
            log::info!("renderer draw capacity recovered below {MAX_DRAWS} slots");
            self.draw_overflow_active = false;
        }
        if invalid_player_parts > 0 {
            log::warn!(
                "renderer skipped {invalid_player_parts} invalid or empty player-part draw(s)"
            );
        }

        let submitted_chunks = visible.len();
        let submitted_landmark_chunks = visible
            .iter()
            .filter(|candidate| candidate.chunk.has_calibration_landmark)
            .count();
        let submitted_u16_index_chunks = visible
            .iter()
            .filter(|candidate| candidate.chunk.indices_u16)
            .count();
        let draw_construction_started = Instant::now();
        let mut draws: Vec<WorldDrawRange<'_>> =
            Vec::with_capacity(visible.len().saturating_mul(6));
        let mut water_draws: Vec<WorldDrawRange<'_>> = Vec::new();
        let mut waterfall_draws: Vec<WorldDrawRange<'_>> = Vec::new();
        let mut planar_candidates: Vec<crate::water_reflection::PlanarWaterCandidate> = Vec::new();
        let mut water_screen_coverage_est = 0.0_f32;
        let tan_half_fov = (fov_y * 0.5).tan();
        let water_screen_area_denom = (4.0 * tan_half_fov * tan_half_fov * aspect).max(1e-6);
        let mut prepared_visible = Vec::with_capacity(visible.len());
        let mut ordinary_slot = 0u32;
        let mut landmark_slot = 0u32;
        for candidate in &visible {
            let landmark = candidate.chunk.has_calibration_landmark;
            let slot = if landmark {
                let slot = landmark_slot;
                landmark_slot += 1;
                slot
            } else {
                let slot = ordinary_slot;
                ordinary_slot += 1;
                slot
            };
            // Spatial ranges share the admitted parent model slot. Culling
            // them here cannot displace another parent at the draw limit.
            if candidate.chunk.is_water_batch {
                append_world_draw_ranges(
                    &mut water_draws,
                    candidate.chunk,
                    slot,
                    false,
                    candidate.fade >= 1.0,
                    |range| {
                        let (center, radius) = render_range_bounds(range, cam_pos);
                        sphere_visible(&planes, center - cam_pos, radius)
                    },
                );
                let bound_ecef = candidate.chunk.bound_center;
                let normal_ecef = vearth_core::ellipsoid::geodetic_normal(bound_ecef);
                let surface_pt = vearth_core::ellipsoid::surface_point_along(bound_ecef);
                let altitude_m = candidate.chunk.water_altitude_m;
                let origin_ecef = surface_pt + normal_ecef * altitude_m;
                let to_water = origin_ecef - cam_pos;
                let dist_m = to_water.length().max(1.0);
                let view_dot_n = (to_water / dist_m).dot(normal_ecef);
                let cov = crate::water_reflection::foreshortened_water_coverage(
                    candidate.chunk.water_area_m2,
                    dist_m,
                    view_dot_n,
                    water_screen_area_denom,
                );
                water_screen_coverage_est = (water_screen_coverage_est + cov).min(1.0);
                planar_candidates.push(crate::water_reflection::PlanarWaterCandidate {
                    origin_ecef,
                    normal_ecef,
                    altitude_m,
                    weight: f64::from(cov) * (1.0 + 400.0 / (dist_m + 50.0)),
                });
            } else if candidate.chunk.is_waterfall_batch {
                append_world_draw_ranges(
                    &mut waterfall_draws,
                    candidate.chunk,
                    slot,
                    false,
                    false,
                    |range| {
                        let (center, radius) = render_range_bounds(range, cam_pos);
                        sphere_visible(&planes, center - cam_pos, radius)
                    },
                );
            } else {
                let draw_start = draws.len();
                append_world_draw_ranges(
                    &mut draws,
                    candidate.chunk,
                    slot,
                    landmark,
                    opaque_world_eligible(candidate.chunk, candidate.fade),
                    |range| {
                        let (center, radius) = render_range_bounds(range, cam_pos);
                        sphere_visible(&planes, center - cam_pos, radius)
                    },
                );
                for draw in &mut draws[draw_start..] {
                    draw.distance_sq = candidate.distance_sq;
                    draw.fade = candidate.fade;
                }
            }
            prepared_visible.push((candidate, slot, landmark));
        }
        debug_assert!(
            draws.len() + water_draws.len() + waterfall_draws.len() <= MAX_WORLD_COMMANDS
        );
        let world_material_indices = self.material_stats_enabled.then(|| {
            let mut counts = submitted_material_indices(&draws);
            let water_counts = submitted_material_indices(&water_draws);
            for (dst, src) in counts.0.iter_mut().zip(water_counts.0) {
                *dst += src;
            }
            counts
        });
        let cpu_world_draw_construction_ms =
            draw_construction_started.elapsed().as_secs_f64() * 1e3;

        let uniforms_started = Instant::now();
        // Always select the dominant water plane independently of the planar
        // render-pass gate so the water prepass (visible-water feedback counter,
        // shoreline JFA SDF, and half-res Hi-Z SSR) never deadlocks when planar
        // reflections are temporarily gated off.
        let prepass_dominant_plane = (!water_draws.is_empty())
            .then(|| {
                crate::water_reflection::select_dominant_water_plane(&planar_candidates, cam_pos)
            })
            .flatten();
        let planar_plane = if prepass_dominant_plane.is_some()
            && self.planar_feedback_gate.evaluate(
                camera_altitude_m,
                water_screen_coverage_est,
                self.water_prepass.last_visible_water_fraction(),
            ) {
            prepass_dominant_plane
        } else {
            None
        };
        const PLANAR_EXTRA_CAP: usize = 256;
        let admitted_draws = submitted_chunks
            + admitted_player_parts.len()
            + if planar_plane.is_some() {
                PLANAR_EXTRA_CAP
            } else {
                0
            };
        self.terrain_atlas.begin_frame(
            weather.surface[0],
            weather.weather0[0],
            weather.weather1[0],
            weather.weather4[0],
        );
        let mut uniforms = std::mem::take(&mut self.uniforms_scratch);
        uniforms.clear();
        uniforms.reserve(admitted_draws * TERRAIN_U_SIZE as usize);
        let mut landmark_uniforms: Vec<u8> = Vec::new();
        for (candidate, slot, landmark) in prepared_visible {
            let ch = candidate.chunk;
            let mut model_rel = ch.model;
            model_rel.w_axis.x -= cam_pos.x;
            model_rel.w_axis.y -= cam_pos.y;
            model_rel.w_axis.z -= cam_pos.z;
            let model = model_rel.to_cols_array().map(|value| value as f32);
            let bx = [
                ch.axes[0].x as f32,
                ch.axes[0].y as f32,
                ch.axes[0].z as f32,
                0.0,
            ];
            let by_w = if ch.terrain_atlas_eligible {
                let stride = if ch.packed_vertices {
                    self.packed_arena.vertex_stride
                } else {
                    self.full_arena.vertex_stride
                };
                let index_alignment = if ch.indices_u16 { 2u64 } else { 4u64 };
                match self
                    .terrain_atlas
                    .touch_or_enqueue(ch.chunk_uid, |atlas_slot| {
                        let u = TerrainU {
                            model: [0.0; 16],
                            bx,
                            by: [
                                ch.axes[1].x as f32,
                                ch.axes[1].y as f32,
                                ch.axes[1].z as f32,
                                0.0,
                            ],
                            bz: [
                                ch.axes[2].x as f32,
                                ch.axes[2].y as f32,
                                ch.axes[2].z as f32,
                                0.0,
                            ],
                            fade: [1.0, 0.0, 0.0, 0.0],
                        }
                        .with_world_normal_parameters(ch.normal_parameters);
                        crate::terrain_atlas::TerrainBakeJob {
                            chunk_uid: ch.chunk_uid,
                            slot: atlas_slot,
                            packed: ch.packed_vertices,
                            indices_u16: ch.indices_u16,
                            page: ch.allocation.page,
                            first_index: (ch.allocation.index_offset / index_alignment) as u32,
                            index_count: ch.index_count,
                            base_vertex: (ch.allocation.vertex_offset / stride) as i32,
                            model: ch.model,
                            bx: u.bx,
                            by: u.by,
                            bz: u.bz,
                            fade: u.fade,
                        }
                    }) {
                    Some(atlas_slot) => atlas_slot as f32,
                    None => ch.construction_height_phase,
                }
            } else {
                ch.construction_height_phase
            };
            let by = [
                ch.axes[1].x as f32,
                ch.axes[1].y as f32,
                ch.axes[1].z as f32,
                by_w,
            ];
            let bz = [
                ch.axes[2].x as f32,
                ch.axes[2].y as f32,
                ch.axes[2].z as f32,
                0.0,
            ];
            let fade = [
                candidate.fade,
                near_tree_cells
                    .get(&candidate.cell)
                    .copied()
                    .unwrap_or_default(),
                0.0,
                0.0,
            ];
            if landmark {
                let mut landmark_model_rel = self
                    .landmark_delta_ecef
                    .map_or(ch.model, |delta| delta * ch.model);
                landmark_model_rel.w_axis.x -= cam_pos.x;
                landmark_model_rel.w_axis.y -= cam_pos.y;
                landmark_model_rel.w_axis.z -= cam_pos.z;
                let u = LandmarkU {
                    model,
                    bx,
                    by,
                    bz,
                    fade,
                    landmark_model: landmark_model_rel.to_cols_array().map(|value| value as f32),
                };
                debug_assert_eq!(
                    slot,
                    (landmark_uniforms.len() as u64 / LANDMARK_U_SIZE) as u32
                );
                landmark_uniforms.extend_from_slice(bytemuck::bytes_of(&u));
            } else {
                let u = TerrainU {
                    model,
                    bx,
                    by,
                    bz,
                    fade,
                }
                .with_world_normal_parameters(ch.normal_parameters);
                debug_assert_eq!(slot, (uniforms.len() as u64 / TERRAIN_U_SIZE) as u32);
                uniforms.extend_from_slice(bytemuck::bytes_of(&u));
            }
        }

        // Player parts share the chunk uniform buffer (rebased f64 model,
        // frame axes for normals, no LOD fade). Never culled — the follow
        // cam keeps the drone on screen and the mesh is tiny.
        let mut player_draws: Vec<(usize, u32)> = Vec::with_capacity(admitted_player_parts.len());
        if let Some(pd) = player {
            for pi in admitted_player_parts {
                let mut model_rel = pd.model;
                model_rel.w_axis.x -= cam_pos.x;
                model_rel.w_axis.y -= cam_pos.y;
                model_rel.w_axis.z -= cam_pos.z;
                let u = TerrainU {
                    model: model_rel.to_cols_array().map(|v| v as f32),
                    bx: [
                        pd.axes[0].x as f32,
                        pd.axes[0].y as f32,
                        pd.axes[0].z as f32,
                        0.0,
                    ],
                    by: [
                        pd.axes[1].x as f32,
                        pd.axes[1].y as f32,
                        pd.axes[1].z as f32,
                        0.0,
                    ],
                    bz: [
                        pd.axes[2].x as f32,
                        pd.axes[2].y as f32,
                        pd.axes[2].z as f32,
                        0.0,
                    ],
                    fade: [1.0, 0.0, 0.0, 0.0],
                };
                let slot = (uniforms.len() as u64 / TERRAIN_U_SIZE) as u32;
                uniforms.extend_from_slice(bytemuck::bytes_of(&u));
                player_draws.push((pi, slot));
            }
        }
        let main_uniforms_len = uniforms.len();

        // Self-gating quarter-res planar reflection setup (< 4000 m altitude & dominant flat water).
        let (hiz_w, hiz_h, hiz_mips) = {
            let water_targets = &self.hdr.as_ref().expect("HDR target initialized").water;
            (
                water_targets.hiz_width,
                water_targets.hiz_height,
                water_targets.hiz_mip_count,
            )
        };
        let mut planar_grouped = std::mem::take(&mut self.planar_grouped_scratch);
        for draws in planar_grouped.values_mut() {
            draws.clear();
        }
        let mut planar_main_visible = std::mem::take(&mut self.planar_main_visible_scratch);
        planar_main_visible.clear();
        let (water_frame_uniform, inv_planar_vp_f32) = if let Some(plane) = planar_plane {
            let camera_to_world = view_rot.inverse();
            let cam_forward = camera_to_world.transform_vector3(DVec3::NEG_Z).normalize();
            let cam_up = camera_to_world.transform_vector3(DVec3::Y).normalize();
            let (refl_pos, refl_forward, refl_up) =
                crate::water_reflection::compute_planar_reflection_camera(
                    cam_pos,
                    cam_forward,
                    cam_up,
                    plane.origin_ecef,
                    plane.normal_ecef,
                );
            let planar_view =
                glam::dcamera::rh::view::look_to_mat4(refl_pos - cam_pos, refl_forward, refl_up);
            let planar_vp_dmat = proj * planar_view;
            let planar_vp_cols = planar_vp_dmat.as_mat4().to_cols_array_2d();
            let inv_planar = planar_vp_dmat.inverse().as_mat4().to_cols_array();
            let planar_planes = frustum_planes(&planar_vp_dmat);

            // CPU-cull main-view chunks that lie below/hugging the water plane,
            // exceed reflection distance caps, project too small in the
            // downsampled planar target, are fine building details, or fall
            // outside the mirrored reflection frustum. When a chunk has a
            // precomputed `shadow` index subset (stripping fine trim/glazing
            // inside the same arena allocation), submit it once per chunk.
            let mut last_planar_shadow_slot: Option<u32> = None;
            for &draw in &draws {
                if draw.landmark_pipeline {
                    continue;
                }
                let ch = draw.chunk;
                if ch.detail.is_some() {
                    continue;
                }
                let signed_center = (ch.bound_center - plane.origin_ecef).dot(plane.normal_ecef);
                let Some(opaque) = classify_planar_chunk(
                    signed_center,
                    ch.bound_radius,
                    draw.distance_sq,
                    draw.fade,
                ) else {
                    continue;
                };
                if !sphere_visible(&planar_planes, ch.bound_center - cam_pos, ch.bound_radius) {
                    continue;
                }
                let stride = if ch.packed_vertices {
                    self.packed_arena.vertex_stride
                } else {
                    self.full_arena.vertex_stride
                };
                let index_stride = if ch.indices_u16 { 2u64 } else { 4u64 };
                let (first_index, index_count, base_vertex) = if let Some(shadow) = &ch.shadow {
                    if last_planar_shadow_slot == Some(draw.slot) {
                        continue;
                    }
                    last_planar_shadow_slot = Some(draw.slot);
                    if shadow.index_count == 0 {
                        continue;
                    }
                    (
                        (ch.allocation.index_offset / index_stride) as u32 + shadow.first_index,
                        shadow.index_count,
                        (ch.allocation.vertex_offset / stride) as i32,
                    )
                } else {
                    (
                        (ch.allocation.index_offset / index_stride) as u32 + draw.first_index,
                        draw.index_count,
                        (ch.allocation.vertex_offset / stride) as i32 + draw.base_vertex,
                    )
                };
                planar_grouped
                    .entry((
                        opaque,
                        ch.packed_vertices,
                        ch.indices_u16,
                        ch.allocation.page,
                    ))
                    .or_default()
                    .push((
                        draw.distance_sq,
                        wgpu::util::DrawIndexedIndirectArgs {
                            index_count,
                            instance_count: 1,
                            first_index,
                            base_vertex,
                            first_instance: draw.slot,
                        },
                    ));
            }

            // Include off-screen peaks above the main viewport that are visible in
            // the mirrored reflection frustum so mountain silhouettes stay complete.
            let used_slots = (uniforms.len() as u64 / TERRAIN_U_SIZE) as usize;
            let extra_budget = MAX_DRAWS.saturating_sub(used_slots).min(PLANAR_EXTRA_CAP);
            if extra_budget > 0 {
                planar_main_visible.extend(
                    visible
                        .iter()
                        .map(|candidate| (candidate.cell, candidate.chunk_index)),
                );
                let mut extra_count = 0usize;
                'planar_collect: for &(dc, cg) in &horizon_draws {
                    let Some((cell_center, cell_radius)) = cg.planar_extra_bound else {
                        continue;
                    };
                    let cell_top =
                        (cell_center - plane.origin_ecef).dot(plane.normal_ecef) + cell_radius;
                    if cell_top < PLANAR_MIN_TOP_M {
                        continue;
                    }
                    let cell_rel = cell_center - cam_pos;
                    let cell_max_dist = if cell_top < PLANAR_LOW_TOP_M {
                        PLANAR_LOW_MAX_DIST_M
                    } else {
                        PLANAR_PEAK_MAX_DIST_M
                    };
                    let cell_reach = cell_max_dist + cell_radius;
                    if cell_rel.length_squared() > cell_reach * cell_reach
                        || !sphere_visible(&planar_planes, cell_rel, cell_radius)
                    {
                        continue;
                    }
                    for (chunk_index, ch) in cg.chunks.iter().enumerate() {
                        if ch.index_count == 0
                            || ch.is_water_batch
                            || ch.is_waterfall_batch
                            || ch.has_calibration_landmark
                            || ch.detail.is_some()
                            || planar_main_visible.contains(&(dc.cell, chunk_index))
                        {
                            continue;
                        }
                        if ch.shadow.as_ref().is_some_and(|s| s.index_count == 0) {
                            continue;
                        }
                        let signed_center =
                            (ch.bound_center - plane.origin_ecef).dot(plane.normal_ecef);
                        let rel = ch.bound_center - cam_pos;
                        let dist_sq = rel.length_squared();
                        let Some(opaque) =
                            classify_planar_chunk(signed_center, ch.bound_radius, dist_sq, dc.fade)
                        else {
                            continue;
                        };
                        if !sphere_visible(&planar_planes, rel, ch.bound_radius) {
                            continue;
                        }
                        let mut model_rel = ch.model;
                        model_rel.w_axis.x -= cam_pos.x;
                        model_rel.w_axis.y -= cam_pos.y;
                        model_rel.w_axis.z -= cam_pos.z;
                        let u = TerrainU {
                            model: model_rel.to_cols_array().map(|v| v as f32),
                            bx: [
                                ch.axes[0].x as f32,
                                ch.axes[0].y as f32,
                                ch.axes[0].z as f32,
                                0.0,
                            ],
                            by: [
                                ch.axes[1].x as f32,
                                ch.axes[1].y as f32,
                                ch.axes[1].z as f32,
                                ch.construction_height_phase,
                            ],
                            bz: [
                                ch.axes[2].x as f32,
                                ch.axes[2].y as f32,
                                ch.axes[2].z as f32,
                                0.0,
                            ],
                            fade: [dc.fade, 0.0, 0.0, 0.0],
                        }
                        .with_world_normal_parameters(ch.normal_parameters);
                        let slot = (uniforms.len() as u64 / TERRAIN_U_SIZE) as u32;
                        uniforms.extend_from_slice(bytemuck::bytes_of(&u));
                        let stride = if ch.packed_vertices {
                            self.packed_arena.vertex_stride
                        } else {
                            self.full_arena.vertex_stride
                        };
                        let index_stride = if ch.indices_u16 { 2u64 } else { 4u64 };
                        let (first_index, index_count) = if let Some(shadow) = &ch.shadow {
                            (
                                (ch.allocation.index_offset / index_stride) as u32
                                    + shadow.first_index,
                                shadow.index_count,
                            )
                        } else {
                            (
                                (ch.allocation.index_offset / index_stride) as u32,
                                ch.index_count,
                            )
                        };
                        planar_grouped
                            .entry((
                                opaque,
                                ch.packed_vertices,
                                ch.indices_u16,
                                ch.allocation.page,
                            ))
                            .or_default()
                            .push((
                                dist_sq,
                                wgpu::util::DrawIndexedIndirectArgs {
                                    index_count,
                                    instance_count: 1,
                                    first_index,
                                    base_vertex: (ch.allocation.vertex_offset / stride) as i32,
                                    first_instance: slot,
                                },
                            ));
                        extra_count += 1;
                        if extra_count >= extra_budget {
                            break 'planar_collect;
                        }
                    }
                }
            }

            let origin_rel = plane.origin_ecef - cam_pos;
            let fw = width.max(1) as f32;
            let fh = height.max(1) as f32;
            (
                crate::water_reflection::WaterFrameUniform {
                    planar_view_proj: planar_vp_cols,
                    plane_origin_enabled: [
                        origin_rel.x as f32,
                        origin_rel.y as f32,
                        origin_rel.z as f32,
                        1.0,
                    ],
                    plane_normal_pad: [
                        plane.normal_ecef.x as f32,
                        plane.normal_ecef.y as f32,
                        plane.normal_ecef.z as f32,
                        0.0,
                    ],
                    screen_params: [fw, fh, 1.0 / fw, 1.0 / fh],
                    hiz_params: [
                        hiz_w as f32,
                        hiz_h as f32,
                        hiz_mips as f32,
                        proj.y_axis.y as f32,
                    ],
                },
                inv_planar,
            )
        } else {
            (
                crate::water_reflection::WaterFrameUniform::disabled(
                    width.max(1),
                    height.max(1),
                    hiz_w,
                    hiz_h,
                    hiz_mips,
                    proj.y_axis.y as f32,
                ),
                Mat4::IDENTITY.to_cols_array(),
            )
        };
        let shadow_models_started = Instant::now();
        for cascade in 0..SUN_SHADOW_CASCADES {
            if sun_shadow_update_mask & (1 << cascade) != 0 {
                let population = &mut self.sun_shadows.caster_populations[cascade];
                population.keys.clear();
                population.landmark_delta = None;
                population.had_player = false;
            }
        }
        let mut shadow_models = std::mem::take(&mut self.shadow_models_scratch);
        shadow_models.clear();
        shadow_models.reserve(shadow_chunks.len() + usize::from(player.is_some()));
        let mut shadow_draws: [Vec<WorldDrawRange<'_>>; SUN_SHADOW_CASCADES] =
            std::array::from_fn(|_| Vec::new());
        let mut submitted_shadow_parent_chunks = 0;
        let mut sun_shadow_caster_chunks_by_cascade = [0; SUN_SHADOW_CASCADES];
        for candidate in &shadow_chunks {
            let mut parent_submitted = false;
            let chunk = candidate.chunk;
            let mut model_rel = chunk.model;
            model_rel.w_axis.x -= cam_pos.x;
            model_rel.w_axis.y -= cam_pos.y;
            model_rel.w_axis.z -= cam_pos.z;
            let mut landmark_model_rel = self
                .landmark_delta_ecef
                .map_or(chunk.model, |delta| delta * chunk.model);
            landmark_model_rel.w_axis.x -= cam_pos.x;
            landmark_model_rel.w_axis.y -= cam_pos.y;
            landmark_model_rel.w_axis.z -= cam_pos.z;
            let slot = shadow_models.len() as u32;
            shadow_models.push(ShadowModelU {
                model: model_rel.to_cols_array().map(|value| value as f32),
                landmark_model: landmark_model_rel.to_cols_array().map(|value| value as f32),
            });
            for (cascade, draws) in shadow_draws.iter_mut().enumerate() {
                if candidate.cascade_mask & (1 << cascade) != 0 {
                    let commands_before = draws.len();
                    append_shadow_draw_ranges(
                        draws,
                        chunk,
                        slot,
                        &rendered_sun_shadow_cascades
                            .as_ref()
                            .expect("updated shadows have rendered projections")[cascade],
                        |range| {
                            let (center, radius) = render_range_bounds(range, cam_pos);
                            sun_shadow_cascade_mask_for_updates(
                                rendered_sun_shadow_cascades
                                    .as_ref()
                                    .expect("updated shadows have rendered projections"),
                                center,
                                radius,
                                1 << cascade,
                            ) != 0
                                && self.sun_shadows.rendered_receiver_support[cascade]
                                    .is_none_or(|support| support.intersects(center, |_| radius))
                        },
                    );
                    if draws.len() > commands_before {
                        sun_shadow_caster_chunks_by_cascade[cascade] += 1;
                        parent_submitted = true;
                    }
                    // Cache admitted parents, including one whose tight ranges
                    // all cull. Ranges, projection and receiver support remain
                    // fixed until refresh; parent/upload identity is sufficient.
                    // Parents dropped by capacity remain dirty.
                    let population = &mut self.sun_shadows.caster_populations[cascade];
                    population.keys.insert(candidate.key, caster_probe_epoch);
                    if chunk.has_calibration_landmark {
                        population.landmark_delta =
                            shadow_landmark_delta(true, self.landmark_delta_ecef);
                    }
                }
            }
            submitted_shadow_parent_chunks += usize::from(parent_submitted);
        }
        // The player uses one rigid model for all authored mesh parts and
        // casts only into the high-detail near cascade.
        let shadow_player_slot = if sun_shadow_update_mask & 1 != 0
            && !player_draws.is_empty()
            && let Some(pd) = player
        {
            let mut model_rel = pd.model;
            model_rel.w_axis.x -= cam_pos.x;
            model_rel.w_axis.y -= cam_pos.y;
            model_rel.w_axis.z -= cam_pos.z;
            let model = model_rel.to_cols_array().map(|value| value as f32);
            let slot = shadow_models.len() as u32;
            shadow_models.push(ShadowModelU {
                model,
                landmark_model: model,
            });
            Some(slot)
        } else {
            None
        };
        if sun_shadow_update_mask & 1 != 0 {
            self.sun_shadows.caster_populations[0].had_player = shadow_player_slot.is_some();
        }
        debug_assert!(shadow_models.len() <= MAX_SHADOW_MODELS);
        sun_shadow_preparation_ns += shadow_models_started.elapsed().as_nanos();
        let tree_submission_count = visible_trees.len();
        let mut tree_groups: BTreeMap<(u16, u8, usize), Vec<&VisibleTree<'_>>> = BTreeMap::new();
        if tree_submission_count >= TREE_INSTANCE_BATCH_THRESHOLD {
            for candidate in &visible_trees {
                tree_groups
                    .entry({
                        let key = tree_batch_key(candidate.profile, candidate.distance_sq);
                        (key.0, key.1, candidate.lod)
                    })
                    .or_default()
                    .push(candidate);
            }
        }
        // Require a meaningful draw reduction, not just enough trees. This
        // keeps unusually heterogeneous stands on the simpler ordered path.
        let tree_instancing_active =
            should_batch_tree_instances(tree_submission_count, tree_groups.len());
        let mut tree_uniforms = std::mem::take(&mut self.tree_uniforms_scratch);
        tree_uniforms.clear();
        tree_uniforms.reserve(tree_submission_count * TREE_U_SIZE as usize);
        let mut tree_draws: Vec<(&TreeAssetGpu, std::ops::Range<u32>, std::ops::Range<u32>)> =
            Vec::with_capacity(tree_submission_count);
        let mut append_tree = |candidate: &VisibleTree<'_>| {
            let mut model_rel = candidate.model;
            model_rel.w_axis.x -= cam_pos.x;
            model_rel.w_axis.y -= cam_pos.y;
            model_rel.w_axis.z -= cam_pos.z;
            let u = TreeU {
                model: model_rel.to_cols_array().map(|value| value as f32),
                bx: [
                    candidate.axes[0].x as f32,
                    candidate.axes[0].y as f32,
                    candidate.axes[0].z as f32,
                    candidate.lod_alpha,
                ],
                by: [
                    candidate.axes[1].x as f32,
                    candidate.axes[1].y as f32,
                    candidate.axes[1].z as f32,
                    0.0,
                ],
                bz: [
                    candidate.axes[2].x as f32,
                    candidate.axes[2].y as f32,
                    candidate.axes[2].z as f32,
                    0.0,
                ],
                fade: [
                    candidate.fade,
                    candidate.near_blend,
                    candidate.color_scale,
                    NEAR_TREE_VOXEL_M,
                ],
            };
            let slot = (tree_uniforms.len() as u64 / TREE_U_SIZE) as u32;
            tree_uniforms.extend_from_slice(bytemuck::bytes_of(&u));
            slot
        };
        if tree_instancing_active {
            // The list is already front-to-back. Coarse distance bins preserve
            // that ordering while species grouping makes each run instanced.
            for candidates in tree_groups.into_values() {
                let asset = candidates[0].asset;
                let first = append_tree(candidates[0]);
                for candidate in &candidates[1..] {
                    append_tree(candidate);
                }
                tree_draws.push((
                    asset,
                    asset.lod_indices[candidates[0].lod].clone(),
                    first..first + candidates.len() as u32,
                ));
            }
        } else {
            // At low counts, avoid batching work and retain exact depth order.
            for candidate in &visible_trees {
                let slot = append_tree(candidate);
                tree_draws.push((
                    candidate.asset,
                    candidate.asset.lod_indices[candidate.lod].clone(),
                    slot..slot + 1,
                ));
            }
        }
        // Fade ownership includes offscreen relatives, but only visible lights
        // consume it. Resident membership cannot change during this frame.
        let resident_draws: HashMap<CellId, f32> = if visible_lights.is_empty() {
            HashMap::new()
        } else {
            draw_cells
                .iter()
                .filter(|dc| missing_draw_cells == 0 || self.resident.get(dc.resident).is_some())
                .map(|dc| (dc.cell, dc.fade))
                .collect()
        };
        let mut light_uniforms: Vec<u8> =
            Vec::with_capacity(visible_lights.len() * LIGHT_U_SIZE as usize);
        let mut light_draws: Vec<(&NightLightGpu, u32)> = Vec::with_capacity(visible_lights.len());
        for candidate in visible_lights {
            let light = candidate.light;
            let mut model_rel = light.model;
            model_rel.w_axis.x -= cam_pos.x;
            model_rel.w_axis.y -= cam_pos.y;
            model_rel.w_axis.z -= cam_pos.z;
            let u = LightU {
                model: model_rel.to_cols_array().map(|v| v as f32),
                bx: [
                    light.axes[0].x as f32,
                    light.axes[0].y as f32,
                    light.axes[0].z as f32,
                    0.0,
                ],
                by: [
                    light.axes[1].x as f32,
                    light.axes[1].y as f32,
                    light.axes[1].z as f32,
                    0.0,
                ],
                bz: [
                    light.axes[2].x as f32,
                    light.axes[2].y as f32,
                    light.axes[2].z as f32,
                    0.0,
                ],
                fade: [candidate.fade, 0.0, 0.0, 0.0],
                light_fade: effective_light_fades(candidate.cell, candidate.fade, &resident_draws),
            };
            let slot = (light_uniforms.len() as u64 / LIGHT_U_SIZE) as u32;
            light_uniforms.extend_from_slice(bytemuck::bytes_of(&u));
            light_draws.push((light, slot));
        }
        let cpu_uniform_construction_ms = uniforms_started.elapsed().as_secs_f64() * 1e3;
        let queue_writes_started = Instant::now();
        self.queue.write_buffer(
            &self.water_frame_buf,
            0,
            bytemuck::bytes_of(&water_frame_uniform),
        );
        self.queue.write_buffer(
            &self.water_inv_planar_vp_buf,
            0,
            bytemuck::bytes_of(&inv_planar_vp_f32),
        );
        if !uniforms.is_empty() {
            self.queue.write_buffer(&self.chunk_buf, 0, &uniforms);
        }
        if !landmark_uniforms.is_empty() {
            self.queue
                .write_buffer(&self.landmark_chunk_buf, 0, &landmark_uniforms);
        }
        if !light_uniforms.is_empty() {
            self.queue
                .write_buffer(&self.light_chunk_buf, 0, &light_uniforms);
        }
        if !tree_uniforms.is_empty() {
            self.queue
                .write_buffer(&self.tree_chunk_buf, 0, &tree_uniforms);
        }
        if !needed_impostor_profiles.is_empty() {
            self.tree_impostors.ensure_profiles_baked(
                &self.device,
                &self.queue,
                &self.atlas_bg,
                &needed_impostor_profiles,
            );
        }
        if !shadow_models.is_empty() {
            self.queue.write_buffer(
                &self.sun_shadows.model_buf,
                0,
                bytemuck::cast_slice(&shadow_models),
            );
        }
        if !prepared_flora.instances.is_empty() {
            self.queue.write_buffer(
                &self.flora_instance_buf,
                0,
                bytemuck::cast_slice(&prepared_flora.instances),
            );
        }
        let mut frame_queue_upload_ns = queue_writes_started.elapsed().as_nanos() as u64;

        // Group chunks by arena page and vertex format. Each group binds one
        // shared vertex/index pair and becomes one multi-draw command on
        // adapters supporting non-zero indirect first-instance values.
        let grouping_started = Instant::now();
        let mut grouped: BTreeMap<WorldGroupKey, Vec<WorldDrawRange<'_>>> = BTreeMap::new();
        for &draw in &draws {
            let spec = if draw.opaque_pipeline && !draw.landmark_pipeline {
                if !draw.chunk.has_rare_surface && draw.chunk.is_terrain_only {
                    if draw.chunk.terrain_atlas_eligible
                        && self
                            .terrain_atlas
                            .ready_slot_for_chunk(draw.chunk.chunk_uid)
                            .is_some()
                    {
                        WorldSurfaceSpec::TerrainBaked
                    } else {
                        WorldSurfaceSpec::TerrainOnly
                    }
                } else if draw.chunk.arch_only {
                    WorldSurfaceSpec::ArchOnly
                } else {
                    WorldSurfaceSpec::General
                }
            } else {
                WorldSurfaceSpec::General
            };
            grouped
                .entry((
                    draw.landmark_pipeline,
                    draw.chunk.has_rare_surface,
                    spec,
                    draw.chunk.packed_vertices,
                    draw.chunk.indices_u16,
                    draw.chunk.allocation.page,
                ))
                .or_default()
                .push(draw);
        }
        let mut light_grouped: BTreeMap<usize, Vec<(&NightLightGpu, u32)>> = BTreeMap::new();
        for &(light, slot) in &light_draws {
            light_grouped
                .entry(light.allocation.page)
                .or_default()
                .push((light, slot));
        }
        let shadow_grouping_started = Instant::now();
        let mut shadow_grouped: BTreeMap<(usize, bool, bool, usize), Vec<WorldDrawRange<'_>>> =
            BTreeMap::new();
        for (cascade, draws) in shadow_draws.iter().enumerate() {
            for &draw in draws {
                shadow_grouped
                    .entry((
                        cascade,
                        draw.chunk.packed_vertices,
                        draw.chunk.indices_u16,
                        draw.chunk.allocation.page,
                    ))
                    .or_default()
                    .push(draw);
            }
        }
        sun_shadow_preparation_ns += shadow_grouping_started.elapsed().as_nanos();
        let cpu_grouping_ms = grouping_started.elapsed().as_secs_f64() * 1e3;
        let indirect_started = Instant::now();
        let (mut indirect_commands, world_draw_bounds, mut arena_batches, opaque_world_indices) =
            build_world_indirect_batches(
                grouped,
                draws.len() + water_draws.len() + waterfall_draws.len(),
                self.full_arena.vertex_stride,
                self.packed_arena.vertex_stride,
                cam_pos,
            );
        // Sort opaque HSR batches strictly before any feedback/discard batches,
        // then front-to-back within each group to maximize Apple TBDR HSR.
        arena_batches.sort_unstable_by(|a, b| {
            b.opaque
                .cmp(&a.opaque)
                .then_with(|| a.min_distance_sq.total_cmp(&b.min_distance_sq))
        });
        let allow_ocean_fast = weather.weather0[0] > 2.0 && weather.weather0[3] < 0.01;
        let mut water_grouped: BTreeMap<(bool, bool, bool, bool, usize), Vec<WorldDrawRange<'_>>> =
            BTreeMap::new();
        for &draw in &water_draws {
            let ocean_fast =
                allow_ocean_fast && draw.opaque_pipeline && draw.chunk.is_deep_open_ocean_batch;
            water_grouped
                .entry((
                    draw.opaque_pipeline,
                    ocean_fast,
                    draw.chunk.packed_vertices,
                    draw.chunk.indices_u16,
                    draw.chunk.allocation.page,
                ))
                .or_default()
                .push(draw);
        }
        let mut water_arena_batches = Vec::with_capacity(water_grouped.len());
        for ((opaque, ocean_fast, packed, indices_u16, page), chunks) in water_grouped {
            let command_start = indirect_commands.len();
            let stride = if packed {
                self.packed_arena.vertex_stride
            } else {
                self.full_arena.vertex_stride
            };
            let index_stride = if indices_u16 { 2 } else { 4 };
            for draw in chunks {
                indirect_commands.push(wgpu::util::DrawIndexedIndirectArgs {
                    index_count: draw.index_count,
                    instance_count: 1,
                    first_index: (draw.chunk.allocation.index_offset / index_stride) as u32
                        + draw.first_index,
                    base_vertex: (draw.chunk.allocation.vertex_offset / stride) as i32
                        + draw.base_vertex,
                    first_instance: draw.slot,
                });
            }
            water_arena_batches.push(WaterArenaBatch {
                opaque,
                ocean_fast,
                packed,
                indices_u16,
                page,
                command_start,
                command_count: (indirect_commands.len() - command_start) as u32,
            });
        }
        let mut waterfall_grouped: BTreeMap<(bool, bool, usize), Vec<WorldDrawRange<'_>>> =
            BTreeMap::new();
        for &draw in &waterfall_draws {
            waterfall_grouped
                .entry((
                    draw.chunk.packed_vertices,
                    draw.chunk.indices_u16,
                    draw.chunk.allocation.page,
                ))
                .or_default()
                .push(draw);
        }
        let mut waterfall_arena_batches = Vec::with_capacity(waterfall_grouped.len());
        for ((packed, indices_u16, page), chunks) in waterfall_grouped {
            let command_start = indirect_commands.len();
            let stride = if packed {
                self.packed_arena.vertex_stride
            } else {
                self.full_arena.vertex_stride
            };
            let index_stride = if indices_u16 { 2 } else { 4 };
            for draw in chunks {
                indirect_commands.push(wgpu::util::DrawIndexedIndirectArgs {
                    index_count: draw.index_count,
                    instance_count: 1,
                    first_index: (draw.chunk.allocation.index_offset / index_stride) as u32
                        + draw.first_index,
                    base_vertex: (draw.chunk.allocation.vertex_offset / stride) as i32
                        + draw.base_vertex,
                    first_instance: draw.slot,
                });
            }
            waterfall_arena_batches.push(WaterArenaBatch {
                opaque: false,
                ocean_fast: false,
                packed,
                indices_u16,
                page,
                command_start,
                command_count: (indirect_commands.len() - command_start) as u32,
            });
        }
        let mut planar_indirect_commands =
            std::mem::take(&mut self.planar_indirect_commands_scratch);
        planar_indirect_commands.clear();
        let mut planar_arena_batches = Vec::with_capacity(planar_grouped.len());
        if planar_plane.is_some() {
            for (&(opaque, packed, indices_u16, page), cmds) in &mut planar_grouped {
                if cmds.is_empty() {
                    continue;
                }
                cmds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let min_distance_sq = cmds[0].0;
                let command_start = planar_indirect_commands.len();
                planar_indirect_commands.extend(cmds.iter().map(|&(_, cmd)| cmd));
                planar_arena_batches.push(PlanarArenaBatch {
                    opaque,
                    packed,
                    indices_u16,
                    page,
                    command_start,
                    command_count: cmds.len() as u32,
                    min_distance_sq,
                });
            }
            // Submit discard-free opaque batches front-to-back first so Early-Z
            // / TBDR HSR rejects occluded reflection buildings before any
            // waterline-clipping or fading discard batches execute.
            planar_arena_batches.sort_unstable_by(|a, b| {
                b.opaque
                    .cmp(&a.opaque)
                    .then_with(|| a.min_distance_sq.total_cmp(&b.min_distance_sq))
            });
        }
        let shadow_indirect_started = Instant::now();
        let mut shadow_indirect_commands =
            Vec::with_capacity(shadow_draws.iter().map(Vec::len).sum::<usize>());
        let mut shadow_arena_batches = Vec::with_capacity(shadow_grouped.len());
        for ((cascade, packed, indices_u16, page), chunks) in shadow_grouped {
            let command_start = shadow_indirect_commands.len();
            let stride = if packed {
                self.packed_arena.vertex_stride
            } else {
                self.full_arena.vertex_stride
            };
            let index_stride = if indices_u16 { 2 } else { 4 };
            for draw in chunks {
                shadow_indirect_commands.push(wgpu::util::DrawIndexedIndirectArgs {
                    index_count: draw.index_count,
                    instance_count: 1,
                    first_index: (draw.chunk.allocation.index_offset / index_stride) as u32
                        + draw.first_index,
                    base_vertex: (draw.chunk.allocation.vertex_offset / stride) as i32
                        + draw.base_vertex,
                    first_instance: draw.slot,
                });
            }
            shadow_arena_batches.push(ShadowArenaBatch {
                cascade,
                packed,
                indices_u16,
                page,
                command_start,
                command_count: (shadow_indirect_commands.len() - command_start) as u32,
            });
        }
        debug_assert!(shadow_indirect_commands.len() <= MAX_SHADOW_COMMANDS);
        sun_shadow_preparation_ns += shadow_indirect_started.elapsed().as_nanos();
        let mut light_indirect_commands = Vec::with_capacity(light_draws.len());
        let mut light_arena_batches = Vec::with_capacity(light_grouped.len());
        for (page, lights) in light_grouped {
            let command_start = light_indirect_commands.len();
            for (light, slot) in lights {
                light_indirect_commands.push(wgpu::util::DrawIndirectArgs {
                    vertex_count: light.vertex_count,
                    instance_count: 1,
                    first_vertex: (light.allocation.offset / self.light_arena.stride) as u32,
                    first_instance: slot,
                });
            }
            light_arena_batches.push(LightArenaBatch {
                page,
                command_start,
                command_count: (light_indirect_commands.len() - command_start) as u32,
            });
        }
        if self.indirect_first_instance && !indirect_commands.is_empty() {
            self.queue.write_buffer(
                &self.indirect_buf,
                0,
                bytemuck::cast_slice(&indirect_commands),
            );
        }
        if self.indirect_first_instance && !light_indirect_commands.is_empty() {
            self.queue.write_buffer(
                &self.light_indirect_buf,
                0,
                bytemuck::cast_slice(&light_indirect_commands),
            );
        }
        if self.indirect_first_instance && !shadow_indirect_commands.is_empty() {
            self.queue.write_buffer(
                &self.sun_shadows.indirect_buf,
                0,
                bytemuck::cast_slice(&shadow_indirect_commands),
            );
        }
        if self.indirect_first_instance && !planar_indirect_commands.is_empty() {
            let needed_bytes = std::mem::size_of_val(planar_indirect_commands.as_slice()) as u64;
            let needs_alloc = self
                .planar_indirect_buf
                .as_ref()
                .is_none_or(|buf| buf.size() < needed_bytes);
            if needs_alloc {
                let size = needed_bytes.max(64 * 1024).next_power_of_two();
                self.planar_indirect_buf =
                    Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("water planar reflection indirect draws"),
                        size,
                        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
            }
            if let Some(planar_buf) = &self.planar_indirect_buf {
                self.queue.write_buffer(
                    planar_buf,
                    0,
                    bytemuck::cast_slice(&planar_indirect_commands),
                );
            }
        }
        let cpu_indirect_construction_ms = indirect_started.elapsed().as_secs_f64() * 1e3;
        let cpu_sun_shadow_preparation_ms = sun_shadow_preparation_ns as f64 * 1e-6;

        let mut triangles = 0u64;
        let mut world_triangles;
        let mut tree_triangles = 0u64;
        // Streaming mesh copies were accumulated while the application
        // admitted cells. Submit them before the render passes in this same
        // command buffer, then immediately replace the encoder for uploads
        // admitted ahead of the next frame.
        let mut encoder = self.buffer_uploads.take_encoder(&self.device);
        let mut active_timing_mask: u32 = 0;
        let timing_query_set = timing_slot.map(|_| {
            &self
                .gpu_timing
                .as_ref()
                .expect("a timing slot requires GPU timing resources")
                .query_set
        });
        if sun_shadow_update_mask != 0 {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << SHADOW_PAIR;
            }
            let command_size = std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
            let first_updated_cascade = (0..SUN_SHADOW_CASCADES)
                .find(|cascade| sun_shadow_update_mask & (1 << cascade) != 0)
                .expect("non-empty Sun shadow update mask");
            let last_updated_cascade = (0..SUN_SHADOW_CASCADES)
                .rev()
                .find(|cascade| sun_shadow_update_mask & (1 << cascade) != 0)
                .expect("non-empty Sun shadow update mask");
            for cascade in 0..SUN_SHADOW_CASCADES {
                if sun_shadow_update_mask & (1 << cascade) == 0 {
                    continue;
                }
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("directional Sun shadow cascade"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.sun_shadows.layer_views[cascade],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: (cascade == first_updated_cascade)
                                .then_some(SHADOW_BEGIN_QUERY),
                            end_of_pass_write_index: (cascade == last_updated_cascade)
                                .then_some(SHADOW_END_QUERY),
                        }
                    }),
                    ..Default::default()
                });
                rp.set_bind_group(0, &self.sun_shadows.pass_bgs[cascade], &[]);
                rp.set_bind_group(1, &self.sun_shadows.model_bg, &[]);
                for batch in shadow_arena_batches
                    .iter()
                    .filter(|batch| batch.cascade == cascade)
                {
                    rp.set_pipeline(if batch.packed {
                        &self.sun_shadows.packed_pipeline
                    } else {
                        &self.sun_shadows.full_pipeline
                    });
                    let arena = if batch.packed {
                        &self.packed_arena
                    } else {
                        &self.full_arena
                    };
                    let page = &arena.pages[batch.page];
                    rp.set_vertex_buffer(0, page.vertex.slice(..));
                    rp.set_index_buffer(
                        page.index.slice(..),
                        if batch.indices_u16 {
                            wgpu::IndexFormat::Uint16
                        } else {
                            wgpu::IndexFormat::Uint32
                        },
                    );
                    let commands = &shadow_indirect_commands
                        [batch.command_start..batch.command_start + batch.command_count as usize];
                    if self.indirect_first_instance {
                        rp.multi_draw_indexed_indirect(
                            &self.sun_shadows.indirect_buf,
                            batch.command_start as u64 * command_size,
                            batch.command_count,
                        );
                    } else {
                        for command in commands {
                            rp.draw_indexed(
                                command.first_index..command.first_index + command.index_count,
                                command.base_vertex,
                                command.first_instance..command.first_instance + 1,
                            );
                        }
                    }
                }
                if cascade == 0
                    && let Some(slot) = shadow_player_slot
                {
                    rp.set_pipeline(&self.sun_shadows.player_pipeline);
                    for (part_index, _) in &player_draws {
                        let part = &self.player_parts[*part_index];
                        rp.set_vertex_buffer(0, part.vbuf.slice(..));
                        rp.set_index_buffer(part.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..part.index_count, 0, slot..slot + 1);
                    }
                }
            }
        }
        if timing_query_set.is_some() {
            active_timing_mask |= 1u32 << SKY_ENV_PAIR;
        }
        self.sky_environment.encode(
            &mut encoder,
            timing_query_set.map(|query_set| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(SKY_ENV_BEGIN_QUERY),
                end_of_pass_write_index: Some(SKY_ENV_END_QUERY),
            }),
        );
        self.cloud_shadows.encode(&mut encoder);
        self.aerial_lut.encode(&mut encoder);
        if self.terrain_atlas.has_pending_bakes() {
            let packed_arena = &self.packed_arena;
            let full_arena = &self.full_arena;
            self.terrain_atlas.encode_bakes(
                &self.queue,
                &mut encoder,
                &self.globals_bg,
                &self.sun_shadows.receiver_bg,
                cam_pos,
                |packed, page| {
                    let arena = if packed { packed_arena } else { full_arena };
                    arena
                        .pages
                        .slots
                        .get(page)
                        .and_then(|slot| slot.as_ref())
                        .map(|(p, _)| (&p.vertex, &p.index))
                },
            );
        }

        let frustum_planes_f32: [[f32; 4]; 6] = [
            [
                planes[0].0.x as f32,
                planes[0].0.y as f32,
                planes[0].0.z as f32,
                planes[0].1 as f32,
            ],
            [
                planes[1].0.x as f32,
                planes[1].0.y as f32,
                planes[1].0.z as f32,
                planes[1].1 as f32,
            ],
            [
                planes[2].0.x as f32,
                planes[2].0.y as f32,
                planes[2].0.z as f32,
                planes[2].1 as f32,
            ],
            [
                planes[3].0.x as f32,
                planes[3].0.y as f32,
                planes[3].0.z as f32,
                planes[3].1 as f32,
            ],
            [0.0; 4],
            [0.0; 4],
        ];
        let (impostor_candidates, impostor_cull_upload_bytes) = if !active_impostor_cells.is_empty()
        {
            self.tree_impostors.encode_cull(
                &self.device,
                &self.queue,
                &mut encoder,
                &active_impostor_cells,
                frustum_planes_f32,
                IMPOSTOR_TREE_OUTER_M as f32,
                IMPOSTOR_MIN_SCREEN_PX as f32,
                height.max(1) as f32,
                proj.y_axis.y as f32,
            )
        } else {
            (0, 0)
        };
        let (gc_candidates, gc_cull_upload_bytes) = if !active_ground_cover_cells.is_empty() {
            self.ground_cover.encode_cull(
                &self.device,
                &self.queue,
                &mut encoder,
                &active_ground_cover_cells,
                frustum_planes_f32,
            )
        } else {
            (0, 0)
        };
        // Single-pass front-to-back TBDR HSR is faster on Apple Silicon than
        // paying two Hi-Z pyramids + a second HDR+Depth load/store pass; keep
        // two-pass Hi-Z available via `VEARTH_HIZ_CULL=1`.
        let hiz_env_enabled = vearth_platform::env::var("VEARTH_HIZ_CULL")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let use_hiz_cull = hiz_env_enabled
            && self.world_aa.samples == 1
            && self.indirect_first_instance
            && !arena_batches.is_empty()
            && !world_draw_bounds.is_empty();
        let run_hiz_pass2 = use_hiz_cull
            && self.world_hiz_culler.needs_disocclusion_pass(
                vp32.to_cols_array(),
                cam_pos,
                self.hiz_scene_dirty,
            );
        self.hiz_scene_dirty = false;
        if use_hiz_cull {
            self.world_hiz_culler.encode_pass1(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.indirect_buf,
                1,
                &world_draw_bounds,
                cam_pos,
                0.05,
            );
        }
        // Self-gated quarter-resolution planar reflection pass for dominant flat lakes,
        // fjords, and coastlines (< 4000 m observer altitude). Below-plane chunks and
        // detailed 3D tree meshes are skipped.
        if planar_plane.is_some() {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << PLANAR_REFL_PAIR;
            }
            let hdr_ref = self.hdr.as_ref().expect("HDR target initialized");
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("quarter-res planar water reflection"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_ref.water.planar_refl_mip0_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &hdr_ref.water.planar_refl_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0), // reversed-Z far
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(PLANAR_REFL_BEGIN_QUERY),
                            end_of_pass_write_index: Some(PLANAR_REFL_END_QUERY),
                        }
                    }),
                    ..Default::default()
                });
                rp.set_bind_group(0, &self.globals_bg, &[]);
                rp.set_bind_group(1, &self.chunk_bg, &[]);
                rp.set_bind_group(2, &self.water_planar_bg, &[]);
                rp.set_bind_group(3, &self.sun_shadows.receiver_bg, &[]);
                let command_size =
                    std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
                for batch in &planar_arena_batches {
                    rp.set_pipeline(match (batch.opaque, batch.packed) {
                        (true, true) => &self.water_planar_opaque_packed_pipeline,
                        (true, false) => &self.water_planar_opaque_full_pipeline,
                        (false, true) => &self.water_planar_packed_pipeline,
                        (false, false) => &self.water_planar_full_pipeline,
                    });
                    let arena = if batch.packed {
                        &self.packed_arena
                    } else {
                        &self.full_arena
                    };
                    let page = &arena.pages[batch.page];
                    rp.set_vertex_buffer(0, page.vertex.slice(..));
                    rp.set_index_buffer(
                        page.index.slice(..),
                        if batch.indices_u16 {
                            wgpu::IndexFormat::Uint16
                        } else {
                            wgpu::IndexFormat::Uint32
                        },
                    );
                    if self.indirect_first_instance {
                        rp.multi_draw_indexed_indirect(
                            self.planar_indirect_buf
                                .as_ref()
                                .expect("planar indirect buffer allocated for non-empty batches"),
                            batch.command_start as u64 * command_size,
                            batch.command_count,
                        );
                    } else {
                        for command in &planar_indirect_commands[batch.command_start
                            ..batch.command_start + batch.command_count as usize]
                        {
                            rp.draw_indexed(
                                command.first_index..command.first_index + command.index_count,
                                command.base_vertex,
                                command.first_instance..command.first_instance + 1,
                            );
                        }
                    }
                }
                // Sky fills only uncovered reversed-Z far (depth == 0.0) pixels.
                rp.set_pipeline(&self.water_planar_sky_pipeline);
                rp.draw(0..3, 0..1);
            }
            if !hdr_ref.water.planar_down_bgs.is_empty() {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("water planar reflection mip downsample"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.water_planar_down_pipeline);
                for (mw, mh, bg) in &hdr_ref.water.planar_down_bgs {
                    cp.set_bind_group(0, bg, &[]);
                    cp.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
                }
            }
        }
        // Merge foliage/trees/impostors/lights/flora directly into the active
        // final world render pass (Pass 1 when steady or Hi-Z disabled, Pass 2
        // when Hi-Z disocclusion runs), eliminating a full-res HDR+Depth TBDR
        // store/reload round-trip every frame.
        // Match aurora.wgsl MAGNETIC_AXIS so mid-latitude observers (south of
        // ~50.4 deg geomagnetic latitude, e.g. Manhattan at 50.1 deg) skip the
        // aurora curtains cleanly once atmospheric extinction has faded them out.
        let magnetic_axis = glam::DVec3::new(0.0480, -0.1545, 0.9868).normalize();
        let magnetic_lat_sin = observer_up.dot(magnetic_axis).abs();
        let aurora_visible =
            camera_altitude_m > 40_000.0 || (magnetic_lat_sin > 0.77 && solar_sine < 0.12);
        let end_world_on_pass1 = !run_hiz_pass2;
        {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << WORLD_PAIR;
            }
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world and procedural flora"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: self
                        .hdr
                        .as_ref()
                        .unwrap()
                        .multisample
                        .as_ref()
                        .map_or(&hdr_view, |targets| &targets.color),
                    resolve_target: (self.world_aa.samples > 1).then_some(&hdr_view),
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.002,
                            g: 0.003,
                            b: 0.008,
                            a: 1.0,
                        }),
                        store: if self.world_aa.samples > 1 {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self
                        .hdr
                        .as_ref()
                        .unwrap()
                        .multisample
                        .as_ref()
                        .map_or(depth, |targets| &targets.depth),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0), // reversed-Z far
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timing_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(WORLD_BEGIN_QUERY),
                        end_of_pass_write_index: end_world_on_pass1.then_some(WORLD_END_QUERY),
                    }
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(2, &self.atlas_bg, &[]);
            rp.set_bind_group(3, &self.sun_shadows.receiver_bg, &[]);
            let command_size = std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
            let pass1_indirect_buf = if use_hiz_cull {
                &self.world_hiz_culler.pass1_indirect_buf
            } else {
                &self.indirect_buf
            };
            for batch in &arena_batches {
                rp.set_pipeline(match (batch.landmark, batch.packed) {
                    (true, false) => &self.landmark_pipeline,
                    (true, true) => &self.packed_landmark_pipeline,
                    (false, packed) if batch.rare_surfaces => {
                        self.rare_surfaces.select(packed, batch.opaque, batch.spec)
                    }
                    (false, packed) => {
                        self.common_surfaces
                            .select(packed, batch.opaque, batch.spec)
                    }
                });
                rp.set_bind_group(
                    1,
                    if batch.landmark {
                        &self.landmark_chunk_bg
                    } else {
                        &self.chunk_bg
                    },
                    &[],
                );
                let arena = if batch.packed {
                    &self.packed_arena
                } else {
                    &self.full_arena
                };
                let page = &arena.pages[batch.page];
                rp.set_vertex_buffer(0, page.vertex.slice(..));
                rp.set_index_buffer(
                    page.index.slice(..),
                    if batch.indices_u16 {
                        wgpu::IndexFormat::Uint16
                    } else {
                        wgpu::IndexFormat::Uint32
                    },
                );
                let commands = &indirect_commands
                    [batch.command_start..batch.command_start + batch.command_count as usize];
                if self.indirect_first_instance {
                    rp.multi_draw_indexed_indirect(
                        pass1_indirect_buf,
                        batch.command_start as u64 * command_size,
                        batch.command_count,
                    );
                } else {
                    for command in commands {
                        rp.draw_indexed(
                            command.first_index..command.first_index + command.index_count,
                            command.base_vertex,
                            command.first_instance..command.first_instance + 1,
                        );
                    }
                }
                triangles += commands
                    .iter()
                    .map(|command| u64::from(command.index_count) / 3)
                    .sum::<u64>();
            }
            world_triangles = triangles;
            if gc_candidates > 0 {
                self.ground_cover.draw_indirect(
                    &mut rp,
                    &self.globals_bg,
                    &self.sun_shadows.receiver_bg,
                );
                triangles += u64::from(
                    gc_candidates.min(crate::ground_cover::MAX_GROUND_COVER_INSTANCES as u32),
                ) * crate::ground_cover::TRIANGLES_PER_TUFT;
            }
            if !run_hiz_pass2 {
                if !tree_draws.is_empty() {
                    rp.set_bind_group(0, &self.globals_bg, &[]);
                    rp.set_bind_group(1, &self.tree_chunk_bg, &[]);
                    rp.set_bind_group(2, &self.atlas_bg, &[]);
                    rp.set_bind_group(3, &self.sun_shadows.receiver_bg, &[]);
                    rp.set_pipeline(&self.tree_pipeline);
                    for (tree, indices, instances) in &tree_draws {
                        rp.set_vertex_buffer(0, tree.vbuf.slice(..));
                        rp.set_index_buffer(tree.ibuf.slice(..), tree.index_format);
                        rp.draw_indexed(indices.clone(), 0, instances.clone());
                        let count = indices.len() as u64 / 3 * instances.len() as u64;
                        triangles += count;
                        tree_triangles += count;
                    }
                }
                if impostor_candidates > 0 {
                    self.tree_impostors.draw_indirect(
                        &mut rp,
                        &self.globals_bg,
                        &self.sun_shadows.receiver_bg,
                    );
                    let count = u64::from(
                        impostor_candidates.min(crate::tree_impostor::MAX_TREE_IMPOSTORS as u32),
                    ) * 2;
                    triangles += count;
                    tree_triangles += count;
                }
                if !light_draws.is_empty() {
                    rp.set_pipeline(&self.night_pipeline);
                    rp.set_bind_group(0, &self.globals_bg, &[]);
                    rp.set_bind_group(1, &self.light_chunk_bg, &[]);
                    let light_command_size =
                        std::mem::size_of::<wgpu::util::DrawIndirectArgs>() as u64;
                    for batch in &light_arena_batches {
                        rp.set_vertex_buffer(
                            0,
                            self.light_arena.pages[batch.page].buffer.slice(..),
                        );
                        let commands = &light_indirect_commands[batch.command_start
                            ..batch.command_start + batch.command_count as usize];
                        if self.indirect_first_instance {
                            rp.multi_draw_indirect(
                                &self.light_indirect_buf,
                                batch.command_start as u64 * light_command_size,
                                batch.command_count,
                            );
                        } else {
                            for command in commands {
                                rp.draw(
                                    command.first_vertex
                                        ..command.first_vertex + command.vertex_count,
                                    command.first_instance..command.first_instance + 1,
                                );
                            }
                        }
                        triangles += commands
                            .iter()
                            .map(|command| u64::from(command.vertex_count) / 3)
                            .sum::<u64>();
                    }
                }
                if aurora_visible {
                    rp.set_pipeline(&self.aurora_pipeline);
                    rp.set_bind_group(0, &self.globals_bg, &[]);
                    rp.draw(0..(AURORA_SEGMENTS + 1) * 2, 0..AURORA_CURTAINS);
                    triangles += u64::from(AURORA_SEGMENTS) * 2 * u64::from(AURORA_CURTAINS);
                }
                if !prepared_flora.draws.is_empty() {
                    rp.set_pipeline(&self.flora_pipeline);
                    rp.set_bind_group(0, &self.globals_bg, &[]);
                    rp.set_bind_group(1, &self.flora_instance_bg, &[]);
                    rp.set_bind_group(2, &self.sun_shadows.receiver_bg, &[]);
                    rp.set_bind_group(3, &self.atlas_bg, &[]);
                    rp.set_index_buffer(self.flora_index_buf.slice(..), wgpu::IndexFormat::Uint16);
                    for draw in &prepared_flora.draws {
                        rp.draw_indexed(
                            flora_index_range(draw.topology, draw.lod),
                            0,
                            draw.instances.clone(),
                        );
                    }
                }
            }
        }
        if use_hiz_cull {
            let curr_hiz_idx = self.world_hiz_culler.curr_index();
            let depth_key = self.hiz_depth_gen;
            self.world_hiz_culler.build_pyramid(
                &self.device,
                &mut encoder,
                depth,
                depth_key,
                curr_hiz_idx,
            );
            if run_hiz_pass2 {
                self.world_hiz_culler.encode_pass2(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    &self.indirect_buf,
                    1,
                    world_draw_bounds.len(),
                    vp32.to_cols_array(),
                    0.05,
                );
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("world hiz disocclusion pass2 and foliage"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &hdr_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: depth,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: timing_query_set.map(|query_set| {
                            wgpu::RenderPassTimestampWrites {
                                query_set,
                                beginning_of_pass_write_index: None,
                                end_of_pass_write_index: Some(WORLD_END_QUERY),
                            }
                        }),
                        ..Default::default()
                    });
                    rp.set_bind_group(0, &self.globals_bg, &[]);
                    rp.set_bind_group(2, &self.atlas_bg, &[]);
                    rp.set_bind_group(3, &self.sun_shadows.receiver_bg, &[]);
                    let command_size =
                        std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
                    for batch in &arena_batches {
                        if !batch.opaque || batch.landmark {
                            continue;
                        }
                        rp.set_pipeline(match (batch.rare_surfaces, batch.packed) {
                            (true, packed) => self.rare_surfaces.select(packed, true, batch.spec),
                            (false, packed) => {
                                self.common_surfaces.select(packed, true, batch.spec)
                            }
                        });
                        rp.set_bind_group(1, &self.chunk_bg, &[]);
                        let arena = if batch.packed {
                            &self.packed_arena
                        } else {
                            &self.full_arena
                        };
                        let page = &arena.pages[batch.page];
                        rp.set_vertex_buffer(0, page.vertex.slice(..));
                        rp.set_index_buffer(
                            page.index.slice(..),
                            if batch.indices_u16 {
                                wgpu::IndexFormat::Uint16
                            } else {
                                wgpu::IndexFormat::Uint32
                            },
                        );
                        rp.multi_draw_indexed_indirect(
                            &self.world_hiz_culler.pass2_indirect_buf,
                            batch.command_start as u64 * command_size,
                            batch.command_count,
                        );
                    }
                    if !tree_draws.is_empty() {
                        rp.set_bind_group(0, &self.globals_bg, &[]);
                        rp.set_bind_group(1, &self.tree_chunk_bg, &[]);
                        rp.set_bind_group(2, &self.atlas_bg, &[]);
                        rp.set_bind_group(3, &self.sun_shadows.receiver_bg, &[]);
                        rp.set_pipeline(&self.tree_pipeline);
                        for (tree, indices, instances) in &tree_draws {
                            rp.set_vertex_buffer(0, tree.vbuf.slice(..));
                            rp.set_index_buffer(tree.ibuf.slice(..), tree.index_format);
                            rp.draw_indexed(indices.clone(), 0, instances.clone());
                            let count = indices.len() as u64 / 3 * instances.len() as u64;
                            triangles += count;
                            tree_triangles += count;
                        }
                    }
                    if impostor_candidates > 0 {
                        self.tree_impostors.draw_indirect(
                            &mut rp,
                            &self.globals_bg,
                            &self.sun_shadows.receiver_bg,
                        );
                        let count = u64::from(
                            impostor_candidates
                                .min(crate::tree_impostor::MAX_TREE_IMPOSTORS as u32),
                        ) * 2;
                        triangles += count;
                        tree_triangles += count;
                    }
                    if !light_draws.is_empty() {
                        rp.set_pipeline(&self.night_pipeline);
                        rp.set_bind_group(0, &self.globals_bg, &[]);
                        rp.set_bind_group(1, &self.light_chunk_bg, &[]);
                        let light_command_size =
                            std::mem::size_of::<wgpu::util::DrawIndirectArgs>() as u64;
                        for batch in &light_arena_batches {
                            rp.set_vertex_buffer(
                                0,
                                self.light_arena.pages[batch.page].buffer.slice(..),
                            );
                            let commands = &light_indirect_commands[batch.command_start
                                ..batch.command_start + batch.command_count as usize];
                            rp.multi_draw_indirect(
                                &self.light_indirect_buf,
                                batch.command_start as u64 * light_command_size,
                                batch.command_count,
                            );
                            triangles += commands
                                .iter()
                                .map(|command| u64::from(command.vertex_count) / 3)
                                .sum::<u64>();
                        }
                    }
                    if aurora_visible {
                        rp.set_pipeline(&self.aurora_pipeline);
                        rp.set_bind_group(0, &self.globals_bg, &[]);
                        rp.draw(0..(AURORA_SEGMENTS + 1) * 2, 0..AURORA_CURTAINS);
                        triangles += u64::from(AURORA_SEGMENTS) * 2 * u64::from(AURORA_CURTAINS);
                    }
                    if !prepared_flora.draws.is_empty() {
                        rp.set_pipeline(&self.flora_pipeline);
                        rp.set_bind_group(0, &self.globals_bg, &[]);
                        rp.set_bind_group(1, &self.flora_instance_bg, &[]);
                        rp.set_bind_group(2, &self.sun_shadows.receiver_bg, &[]);
                        rp.set_bind_group(3, &self.atlas_bg, &[]);
                        rp.set_index_buffer(
                            self.flora_index_buf.slice(..),
                            wgpu::IndexFormat::Uint16,
                        );
                        for draw in &prepared_flora.draws {
                            rp.draw_indexed(
                                flora_index_range(draw.topology, draw.lod),
                                0,
                                draw.instances.clone(),
                            );
                        }
                    }
                }
                // Refresh current Hi-Z with any Pass 2 disoccluded geometry for next frame.
                self.world_hiz_culler.build_pyramid(
                    &self.device,
                    &mut encoder,
                    depth,
                    depth_key,
                    curr_hiz_idx,
                );
            }
            self.world_hiz_culler
                .commit_frame(vp32.to_cols_array(), cam_pos);
        } else {
            self.world_hiz_culler.invalidate();
        }
        triangles += prepared_flora.stats.triangles;
        if let Some(targets) = &self.hdr.as_ref().unwrap().multisample {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << DEPTH_RESOLVE_PAIR;
            }
            self.world_aa.resolve_depth(
                &mut encoder,
                targets,
                depth,
                timing_query_set.map(|query_set| wgpu::RenderPassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(DEPTH_RESOLVE_BEGIN_QUERY),
                    end_of_pass_write_index: Some(DEPTH_RESOLVE_END_QUERY),
                }),
            );
        }
        // Atmosphere: separate pass so the depth buffer can be sampled.
        {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << ATMOSPHERE_PAIR;
            }
            let depth_bg = &self
                .atmo_depth_bg
                .as_ref()
                .expect("atmosphere depth bind group initialized above")
                .1;
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("atmosphere"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timing_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(ATMOSPHERE_BEGIN_QUERY),
                        end_of_pass_write_index: Some(ATMOSPHERE_END_QUERY),
                    }
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.atmo_pipeline);
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(1, depth_bg, &[]);
            if let Some(targets) = &self.hdr.as_ref().unwrap().multisample {
                rp.set_bind_group(2, &targets.group, &[]);
            }
            rp.draw(0..3, 0..1);
            if star_draw_count > 0 {
                rp.set_pipeline(&self.star_pipeline);
                rp.set_vertex_buffer(0, self.star_buf.slice(..));
                rp.draw(0..6, 0..star_draw_count);
                triangles += u64::from(star_draw_count) * 2;
            }
        }
        // Half-resolution GTAO + screen-space contact shadows applied right after
        // opaque world + atmosphere and BEFORE water snapshot/pass & clouds so
        // water and clouds stay untouched while opaque geometry gets physical grounding.
        if camera_altitude_m < 12_000.0
            && let Some(hdr) = self.hdr.as_ref()
        {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << GTAO_PAIR;
            }
            let gtao = &hdr.gtao;
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("half-res GTAO + contact shadows"),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::ComputePassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(GTAO_BEGIN_QUERY),
                            end_of_pass_write_index: None,
                        }
                    }),
                });
                cp.set_pipeline(&self.gtao_compute_pipeline);
                cp.set_bind_group(0, &self.globals_bg, &[]);
                cp.set_bind_group(1, &gtao.compute_bg, &[]);
                cp.dispatch_workgroups(gtao.width.div_ceil(8), gtao.height.div_ceil(8), 1);
            }
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("half-res GTAO bilateral blur"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.gtao_blur_pipeline);
                cp.set_bind_group(0, &self.globals_bg, &[]);
                cp.set_bind_group(1, &gtao.blur_bg, &[]);
                cp.dispatch_workgroups(gtao.width.div_ceil(8), gtao.height.div_ceil(8), 1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("GTAO multiplicative apply"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(GTAO_END_QUERY),
                        }
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&self.gtao_apply_pipeline);
                rp.set_bind_group(0, &self.globals_bg, &[]);
                rp.set_bind_group(1, &gtao.apply_bg, &[]);
                rp.draw(0..3, 0..1);
            }
        }
        // Snapshot opaque scene color + resolved depth and build the 7-mip
        // conservative max-depth Hi-Z pyramid before water & waterfall shading.
        if (!water_arena_batches.is_empty() || !waterfall_arena_batches.is_empty())
            && let Some(hdr) = self.hdr.as_ref()
        {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << WATER_PREP_PAIR;
            }
            encoder.copy_texture_to_texture(
                hdr.texture.as_image_copy(),
                hdr.water.scene_color_tex.as_image_copy(),
                wgpu::Extent3d {
                    width: hdr.width.max(1),
                    height: hdr.height.max(1),
                    depth_or_array_layers: 1,
                },
            );
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("water opaque scene depth snapshot"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &hdr.water.scene_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(WATER_PREP_BEGIN_QUERY),
                            end_of_pass_write_index: None,
                        }
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&self.water_depth_copy_pipeline);
                rp.set_bind_group(0, &hdr.water.depth_copy_bg, &[]);
                rp.draw(0..3, 0..1);
            }
            let hiz_down_len = hdr.water.hiz_down_bgs.len();
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("water Hi-Z mip 0"),
                    timestamp_writes: if hiz_down_len == 0 {
                        timing_query_set.map(|query_set| wgpu::ComputePassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(WATER_PREP_END_QUERY),
                        })
                    } else {
                        None
                    },
                });
                cp.set_pipeline(&self.water_hiz_base_pipeline);
                cp.set_bind_group(0, &hdr.water.hiz_base_bg, &[]);
                cp.dispatch_workgroups(
                    hdr.water.hiz_width.div_ceil(8),
                    hdr.water.hiz_height.div_ceil(8),
                    1,
                );
            }
            for (idx, (mw, mh, bg)) in hdr.water.hiz_down_bgs.iter().enumerate() {
                let is_last = idx + 1 == hiz_down_len;
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("water Hi-Z downsample"),
                    timestamp_writes: if is_last {
                        timing_query_set.map(|query_set| wgpu::ComputePassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(WATER_PREP_END_QUERY),
                        })
                    } else {
                        None
                    },
                });
                cp.set_pipeline(&self.water_hiz_down_pipeline);
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
            }
        }
        // One phase of a 4x4 pattern receives a deep cloud march each frame.
        // A cheap half-resolution pass reprojects the other fifteen phases
        // and resolves the new samples into ping-ponged history. Dedicated
        // physical water renders next (reading resolved clouds and writing
        // water depth), and full-res cloud composite follows so clouds cleanly
        // depth-test against both terrain and water.
        let mut cloud_write_index = None;
        let mut cloud_write_bg_for_composite = None;
        let mut cloud_write_color_for_water = None;
        if cloud_active {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << CLOUD_MARCH_PAIR;
            }
            let cloud_targets = self
                .cloud_targets
                .as_ref()
                .expect("active cloud targets initialized above");
            let cloud_history_index = cloud_targets.history_index;
            let write_index = 1 - cloud_history_index;
            cloud_write_index = Some(write_index);
            let cloud_history_bg = cloud_targets.buffers[cloud_history_index].sample_bg.clone();
            let cloud_write_bg = cloud_targets.buffers[write_index].sample_bg.clone();
            let cloud_write_color = cloud_targets.buffers[write_index].color_view.clone();
            let cloud_write_meta = cloud_targets.buffers[write_index].meta_view.clone();
            let cloud_update_bg = cloud_targets.update.sample_bg.clone();
            let cloud_update_color = cloud_targets.update.color_view.clone();
            let cloud_update_meta = cloud_targets.update.meta_view.clone();

            let depth_bg = &self
                .atmo_depth_bg
                .as_ref()
                .expect("atmosphere depth bind group initialized above")
                .1;
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("interleaved temporal cloud integration"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &cloud_update_color,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &cloud_update_meta,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: timing_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(CLOUD_MARCH_BEGIN_QUERY),
                        end_of_pass_write_index: None,
                    }
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.cloud_integrate_pipeline);
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(1, depth_bg, &[]);
            rp.set_bind_group(2, &cloud_history_bg, &[]);
            rp.draw(0..3, 0..1);
            drop(rp);

            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("half-resolution interleaved cloud history resolve"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &cloud_write_color,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &cloud_write_meta,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: timing_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(CLOUD_MARCH_END_QUERY),
                    }
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.cloud_resolve_pipeline);
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(1, depth_bg, &[]);
            rp.set_bind_group(2, &cloud_history_bg, &[]);
            rp.set_bind_group(3, &cloud_update_bg, &[]);
            rp.draw(0..3, 0..1);
            drop(rp);

            cloud_write_bg_for_composite = Some(cloud_write_bg);
            cloud_write_color_for_water = Some(cloud_write_color);
        }
        // Dedicated physical water pass & animated 3D waterfalls pass share
        // the opaque scene depth / ripple bind group (`water_scene_bg`).
        if !water_arena_batches.is_empty() || !waterfall_arena_batches.is_empty() {
            if let (Some(write_index), Some(cloud_color_view)) =
                (cloud_write_index, cloud_write_color_for_water.as_ref())
            {
                let water_targets = &mut self.hdr.as_mut().expect("HDR target initialized").water;
                let needs_rebuild = water_targets.cloud_scene_bgs[write_index]
                    .as_ref()
                    .is_none_or(|(cached_view, _)| cached_view != cloud_color_view);
                if needs_rebuild {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("water surface scene (with clouds)"),
                        layout: &self.water_scene_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.water_frame_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &water_targets.scene_color_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(
                                    &water_targets.scene_depth_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(
                                    &water_targets.scene_hiz_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(
                                    &water_targets.planar_refl_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(cloud_color_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.water_ripples_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::Sampler(
                                    &self.water_linear_clamp_samp,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: wgpu::BindingResource::Sampler(
                                    &self.water_linear_repeat_samp,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: wgpu::BindingResource::TextureView(&self.water_foam_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 10,
                                resource: wgpu::BindingResource::TextureView(
                                    self.water_prepass.shore_sdf_view(),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 11,
                                resource: wgpu::BindingResource::TextureView(
                                    self.water_prepass.ssr_view(),
                                ),
                            },
                        ],
                    });
                    water_targets.cloud_scene_bgs[write_index] =
                        Some((cloud_color_view.clone(), bg));
                }
            }
            if !water_arena_batches.is_empty() {
                let water_targets = &self.hdr.as_ref().expect("HDR target initialized").water;
                let cloud_view_for_prepass = cloud_write_color_for_water
                    .as_ref()
                    .unwrap_or(&self.water_dummy_cloud_view);
                let dominant_plane = prepass_dominant_plane.map(|plane| {
                    (
                        plane.origin_ecef - cam_pos,
                        plane.normal_ecef,
                        plane.altitude_m,
                    )
                });
                let inv_vp32 = Mat4::from_cols_array(&inv_vp.to_cols_array().map(|v| v as f32));
                let prepass_uniform = crate::water_prepass::WaterPrepassUniform::build(
                    vp32.to_cols_array_2d(),
                    inv_vp32.to_cols_array_2d(),
                    [
                        -cam_pos.x as f32,
                        -cam_pos.y as f32,
                        -cam_pos.z as f32,
                        ground_r as f32,
                    ],
                    &water_frame_uniform,
                    dominant_plane,
                    width.max(1),
                    height.max(1),
                    0.05,
                );
                let prepass_inputs = crate::water_prepass::WaterPrepassInputs {
                    scene_depth_view: &water_targets.scene_depth_view,
                    scene_hiz_view: &water_targets.scene_hiz_view,
                    scene_color_view: &water_targets.scene_color_view,
                    cloud_color_view: cloud_view_for_prepass,
                    linear_clamp_sampler: &self.water_linear_clamp_samp,
                };
                self.water_prepass.encode(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    &prepass_uniform,
                    &prepass_inputs,
                );
            }
            let water_targets = &self.hdr.as_ref().expect("HDR target initialized").water;
            let water_scene_bg = match cloud_write_index {
                Some(write_index) => {
                    &water_targets.cloud_scene_bgs[write_index]
                        .as_ref()
                        .expect("water cloud scene bind group initialized above")
                        .1
                }
                None => &water_targets.dummy_scene_bg,
            };
            let command_size = std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
            if !water_arena_batches.is_empty() {
                if timing_query_set.is_some() {
                    active_timing_mask |= 1u32 << WATER_PAIR;
                }
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dedicated physical water surface"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(WATER_BEGIN_QUERY),
                            end_of_pass_write_index: Some(WATER_END_QUERY),
                        }
                    }),
                    ..Default::default()
                });
                rp.set_bind_group(0, &self.globals_bg, &[]);
                rp.set_bind_group(1, &self.chunk_bg, &[]);
                rp.set_bind_group(2, water_scene_bg, &[]);
                rp.set_bind_group(3, &self.sun_shadows.receiver_bg, &[]);
                for batch in &water_arena_batches {
                    rp.set_pipeline(match (batch.opaque, batch.ocean_fast, batch.packed) {
                        (true, true, true) => &self.water_ocean_fast_packed_pipeline,
                        (true, true, false) => &self.water_ocean_fast_full_pipeline,
                        (true, false, true) => &self.water_opaque_packed_pipeline,
                        (true, false, false) => &self.water_opaque_full_pipeline,
                        (false, _, true) => &self.water_packed_pipeline,
                        (false, _, false) => &self.water_full_pipeline,
                    });
                    let arena = if batch.packed {
                        &self.packed_arena
                    } else {
                        &self.full_arena
                    };
                    let page = &arena.pages[batch.page];
                    rp.set_vertex_buffer(0, page.vertex.slice(..));
                    rp.set_index_buffer(
                        page.index.slice(..),
                        if batch.indices_u16 {
                            wgpu::IndexFormat::Uint16
                        } else {
                            wgpu::IndexFormat::Uint32
                        },
                    );
                    let commands = &indirect_commands
                        [batch.command_start..batch.command_start + batch.command_count as usize];
                    if self.indirect_first_instance {
                        rp.multi_draw_indexed_indirect(
                            &self.indirect_buf,
                            batch.command_start as u64 * command_size,
                            batch.command_count,
                        );
                    } else {
                        for command in commands {
                            rp.draw_indexed(
                                command.first_index..command.first_index + command.index_count,
                                command.base_vertex,
                                command.first_instance..command.first_instance + 1,
                            );
                        }
                    }
                    let count = commands
                        .iter()
                        .map(|command| u64::from(command.index_count) / 3)
                        .sum::<u64>();
                    triangles += count;
                    world_triangles += count;
                }
            }
            if !waterfall_arena_batches.is_empty() {
                if timing_query_set.is_some() {
                    active_timing_mask |= 1u32 << WATERFALL_PAIR;
                }
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("animated 3D waterfalls"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(WATERFALL_BEGIN_QUERY),
                            end_of_pass_write_index: Some(WATERFALL_END_QUERY),
                        }
                    }),
                    ..Default::default()
                });
                rp.set_bind_group(0, &self.globals_bg, &[]);
                rp.set_bind_group(1, &self.chunk_bg, &[]);
                rp.set_bind_group(2, water_scene_bg, &[]);
                for batch in &waterfall_arena_batches {
                    rp.set_pipeline(if batch.packed {
                        &self.waterfall_packed_pipeline
                    } else {
                        &self.waterfall_full_pipeline
                    });
                    let arena = if batch.packed {
                        &self.packed_arena
                    } else {
                        &self.full_arena
                    };
                    let page = &arena.pages[batch.page];
                    rp.set_vertex_buffer(0, page.vertex.slice(..));
                    rp.set_index_buffer(
                        page.index.slice(..),
                        if batch.indices_u16 {
                            wgpu::IndexFormat::Uint16
                        } else {
                            wgpu::IndexFormat::Uint32
                        },
                    );
                    let commands = &indirect_commands
                        [batch.command_start..batch.command_start + batch.command_count as usize];
                    if self.indirect_first_instance {
                        rp.multi_draw_indexed_indirect(
                            &self.indirect_buf,
                            batch.command_start as u64 * command_size,
                            batch.command_count,
                        );
                    } else {
                        for command in commands {
                            rp.draw_indexed(
                                command.first_index..command.first_index + command.index_count,
                                command.base_vertex,
                                command.first_instance..command.first_instance + 1,
                            );
                        }
                    }
                    let count = commands
                        .iter()
                        .map(|command| u64::from(command.index_count) / 3)
                        .sum::<u64>();
                    triangles += count;
                    world_triangles += count;
                }
            }
        }
        if let Some(cloud_write_bg) = cloud_write_bg_for_composite.as_ref() {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << CLOUD_COMPOSITE_PAIR;
            }
            let depth_bg = &self
                .atmo_depth_bg
                .as_ref()
                .expect("atmosphere depth bind group initialized above")
                .1;
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("full-resolution depth-aware cloud upscale"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timing_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(CLOUD_COMPOSITE_BEGIN_QUERY),
                        end_of_pass_write_index: Some(CLOUD_COMPOSITE_END_QUERY),
                    }
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.cloud_composite_pipeline);
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(1, depth_bg, &[]);
            rp.set_bind_group(2, cloud_write_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        // The player is a dynamic foreground object, not part of the static
        // world depth used to reproject clouds. Drawing it before the cloud
        // passes stamps its moving silhouette into sparse cloud history and
        // leaves a trail when the camera or craft moves. Composite clouds
        // against terrain first, then draw the player normally into the same
        // HDR/depth targets so it still occludes sky, clouds and world.
        if !player_draws.is_empty() {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("player after temporal clouds"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                ..Default::default()
            });
            rp.set_pipeline(&self.player_pipeline);
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(1, &self.chunk_bg, &[]);
            rp.set_bind_group(2, &self.atlas_bg, &[]);
            rp.set_bind_group(3, &self.sun_shadows.receiver_bg, &[]);
            for (pi, offset) in &player_draws {
                let part = &self.player_parts[*pi];
                if part.index_count == 0 {
                    continue;
                }
                rp.set_vertex_buffer(0, part.vbuf.slice(..));
                rp.set_vertex_buffer(1, part.uvbuf.as_ref().expect("player UV stream").slice(..));
                rp.set_index_buffer(part.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..part.index_count, 0, *offset..*offset + 1);
                triangles += part.index_count as u64 / 3;
            }
        }
        self.vehicle_effects.prepare(
            &self.queue,
            player.filter(|_| !player_draws.is_empty()),
            cam_pos,
        );
        triangles += self.vehicle_effects.render(
            &mut encoder,
            &hdr_view,
            &self.globals_bg,
            &self
                .atmo_depth_bg
                .as_ref()
                .expect("scene depth initialized")
                .1,
        );
        // Quarter-resolution volumetric god-rays / crepuscular light shafts
        // additively composited onto HDR right before Bloom & Tone Mapping.
        if camera_altitude_m < 8_000.0
            && lookdev.sun_color_intensity[3] > 0.05
            && let Some(hdr) = self.hdr.as_ref()
        {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << VOLUMETRIC_PAIR;
            }
            let vol = &hdr.volumetric;
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quarter-res volumetric god-rays"),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::ComputePassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(VOLUMETRIC_BEGIN_QUERY),
                            end_of_pass_write_index: None,
                        }
                    }),
                });
                cp.set_pipeline(&self.volumetric_rays_pipeline);
                cp.set_bind_group(0, &self.globals_bg, &[]);
                cp.set_bind_group(1, &self.sun_shadows.receiver_bg, &[]);
                cp.set_bind_group(2, &vol.rays_bg, &[]);
                cp.dispatch_workgroups(vol.width.div_ceil(8), vol.height.div_ceil(8), 1);
            }
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quarter-res volumetric bilateral blur"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.volumetric_blur_pipeline);
                cp.set_bind_group(0, &self.globals_bg, &[]);
                cp.set_bind_group(1, &self.sun_shadows.receiver_bg, &[]);
                cp.set_bind_group(2, &vol.blur_bg, &[]);
                cp.dispatch_workgroups(vol.width.div_ceil(8), vol.height.div_ceil(8), 1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("volumetric god-rays additive composite"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(VOLUMETRIC_END_QUERY),
                        }
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&self.volumetric_apply_pipeline);
                rp.set_bind_group(0, &self.globals_bg, &[]);
                rp.set_bind_group(1, &self.sun_shadows.receiver_bg, &[]);
                rp.set_bind_group(2, &vol.apply_bg, &[]);
                rp.draw(0..3, 0..1);
            }
        }
        // Zero-CPU-per-frame GPU-instanced ambient micro-life (golden dusk fireflies /
        // sunlit pollen motes + soaring fjord/coastal birds) runs at internal render
        // resolution right before TAAU so its depth attachment matches `hdr_view`.
        if track_ambient_life {
            let solar_alt_rad = f64::from(solar_sine.clamp(-1.0, 1.0)).asin() as f32;
            let local_agl_m = (camera_altitude_m - ambient_local_surface_alt_m).max(0.0) as f32;
            let draw_motes = ambient_near_land_present && local_agl_m < 120.0;
            let draw_birds = solar_alt_rad > 0.02;
            if draw_motes || draw_birds {
                let north_ref = if observer_up.z.abs() < 0.99 {
                    DVec3::Z
                } else {
                    DVec3::X
                };
                let local_east = north_ref.cross(observer_up).normalize();
                let local_north = observer_up.cross(local_east).normalize();
                let mote_land_density = if ambient_near_land_present { 1.0 } else { 0.0 };
                let time_s = lighting.utc_seconds.rem_euclid(86_400.0) as f32;

                self.queue.write_buffer(
                    &self.ambient_life_buf,
                    0,
                    bytemuck::bytes_of(&AmbientLifeUniform {
                        east_solar: [
                            local_east.x as f32,
                            local_east.y as f32,
                            local_east.z as f32,
                            solar_alt_rad,
                        ],
                        north_agl: [
                            local_north.x as f32,
                            local_north.y as f32,
                            local_north.z as f32,
                            local_agl_m,
                        ],
                        up_mote_density: [
                            observer_up.x as f32,
                            observer_up.y as f32,
                            observer_up.z as f32,
                            mote_land_density,
                        ],
                        cam_mod_alt: [
                            cam_pos.x.rem_euclid(4096.0) as f32,
                            cam_pos.y.rem_euclid(4096.0) as f32,
                            cam_pos.z.rem_euclid(4096.0) as f32,
                            camera_altitude_m.rem_euclid(22.0) as f32,
                        ],
                        params: [local_agl_m, time_s, 0.0, 0.0],
                    }),
                );

                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ambient micro-life"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: None,
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    ..Default::default()
                });
                rp.set_bind_group(0, &self.globals_bg, &[]);
                rp.set_bind_group(1, &self.ambient_life_bg, &[]);
                if draw_motes {
                    rp.set_pipeline(&self.ambient_motes_pipeline);
                    rp.draw(0..6, 0..AMBIENT_MOTE_INSTANCES);
                }
                if draw_birds {
                    rp.set_pipeline(&self.ambient_birds_pipeline);
                    rp.draw(0..12, 0..AMBIENT_BIRD_INSTANCES);
                }
            }
        }
        // Spatial-temporal anti-aliasing & upscaling (TAA / TAAU) compute resolve
        // into display-resolution HDR right before Near Precipitation, Bloom & Tonemap.
        let post_taa_idx = {
            let hdr = self.hdr.as_mut().expect("HDR target initialized");
            let read_idx = hdr.taa.read_index;
            let write_idx = 1 - read_idx;
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << TAA_PAIR;
            }
            {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("taa resolve"),
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::ComputePassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(TAA_BEGIN_QUERY),
                            end_of_pass_write_index: Some(TAA_END_QUERY),
                        }
                    }),
                });
                cp.set_pipeline(&self.taa_pipeline);
                cp.set_bind_group(0, &hdr.taa.resolve_bgs[read_idx], &[]);
                cp.dispatch_workgroups(
                    hdr.display_width.div_ceil(8),
                    hdr.display_height.div_ceil(8),
                    1,
                );
            }
            hdr.taa.read_index = write_idx;
            write_idx
        };
        // Near rain/snow draws onto `post_taa_view` right beside ambient micro-life
        // (after TAA, before Bloom & Tonemap) so TAA never smears fast streaks.
        if self.precipitation_visible && weather.surface[3] >= 0.0 && weather.weather0[3] > 0.03 {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << PRECIPITATION_PAIR;
            }
            let depth_bg = &self
                .atmo_depth_bg
                .as_ref()
                .expect("atmosphere depth bind group initialized above")
                .1;
            let post_taa_view = &self
                .hdr
                .as_ref()
                .expect("HDR target initialized")
                .taa
                .history_views[post_taa_idx];
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("near precipitation"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: post_taa_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timing_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(PRECIPITATION_BEGIN_QUERY),
                        end_of_pass_write_index: Some(PRECIPITATION_END_QUERY),
                    }
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.precipitation_pipeline);
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(1, depth_bg, &[]);
            rp.draw(0..4, 0..PRECIPITATION_INSTANCES);
        }
        // Clamped 5-mip HDR bloom pyramid before filmic tone mapping.
        if let Some(hdr) = self.hdr.as_ref() {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << BLOOM_PAIR;
            }
            let bloom = &hdr.bloom;
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom prefilter"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &bloom.views[0],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: timing_query_set.map(|query_set| {
                        wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: Some(BLOOM_BEGIN_QUERY),
                            end_of_pass_write_index: None,
                        }
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&self.bloom_prefilter_pipeline);
                rp.set_bind_group(0, &bloom.prefilter_bgs[post_taa_idx], &[]);
                rp.draw(0..3, 0..1);
            }
            for mip in 1..BLOOM_MIPS {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom downsample"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &bloom.views[mip],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                rp.set_pipeline(&self.bloom_downsample_pipeline);
                rp.set_bind_group(0, &bloom.mip_bgs[mip - 1], &[]);
                rp.draw(0..3, 0..1);
            }
            for mip in (0..BLOOM_MIPS - 1).rev() {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom upsample"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &bloom.views[mip],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: if mip == 0 {
                        timing_query_set.map(|query_set| wgpu::RenderPassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(BLOOM_END_QUERY),
                        })
                    } else {
                        None
                    },
                    ..Default::default()
                });
                rp.set_pipeline(&self.bloom_upsample_pipeline);
                rp.set_bind_group(0, &bloom.mip_bgs[mip + 1], &[]);
                rp.draw(0..3, 0..1);
            }
        }
        // Filmic HDR resolve, 3D creative grade and perceptual saturation run
        // together in the existing tone-map pass.
        {
            if timing_query_set.is_some() {
                active_timing_mask |= 1u32 << TONEMAP_PAIR;
            }
            let tone_bg =
                &self.hdr.as_ref().expect("HDR target initialized").tone_bgs[post_taa_idx];
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tone map"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timing_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(TONEMAP_BEGIN_QUERY),
                        end_of_pass_write_index: Some(TONEMAP_END_QUERY),
                    }
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.tone_pipeline);
            rp.set_bind_group(0, &self.globals_bg, &[]);
            rp.set_bind_group(1, tone_bg, &[]);
            rp.set_bind_group(2, &self.post_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        if let Some(slot_index) = timing_slot {
            let timing = self
                .gpu_timing
                .as_mut()
                .expect("a timing slot requires GPU timing resources");
            timing.slots[slot_index].active_mask = active_timing_mask;
            let slot = &timing.slots[slot_index];
            encoder.resolve_query_set(&timing.query_set, 0..GPU_QUERY_COUNT, &slot.resolve, 0);
            encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, GPU_QUERY_BYTES);
            timing.schedule_readback(&encoder, slot_index);
        }
        self.buffer_uploads.finish_and_recall_on_submit(&encoder);
        let submit_started = Instant::now();
        self.queue.submit([encoder.finish()]);
        frame_queue_upload_ns =
            frame_queue_upload_ns.saturating_add(submit_started.elapsed().as_nanos() as u64);
        self.taa_history = Some(TaaHistoryState {
            camera_ecef: cam_pos,
            view_rot,
            unjittered_view_proj,
        });
        self.taa_frame_index = if taa_history_valid {
            self.taa_frame_index.wrapping_add(1)
        } else {
            0
        };
        if cloud_active {
            self.cloud_targets
                .as_mut()
                .expect("cloud targets initialized above")
                .history_index = cloud_write_index.expect("active clouds wrote a target");
            self.cloud_history = Some(CloudHistoryState {
                camera_ecef: cam_pos,
                view_proj: unjittered_view_proj,
                weather_time: weather.weather2[0],
                lightning_flash: weather.weather2[3],
                weather,
                lighting,
            });
            self.cloud_frame_index = self.cloud_frame_index.wrapping_add(1);
        } else {
            self.cloud_history = None;
            self.cloud_frame_index = 0;
        }
        let uploads = std::mem::take(&mut self.pending_uploads);
        let upload_preparation_ms = uploads.preparation_ns as f64 * 1e-6;
        let queue_upload_ms = uploads
            .queue_upload_ns
            .saturating_add(frame_queue_upload_ns) as f64
            * 1e-6;
        let allocated_cloud_bytes = self.cloud_targets.as_ref().map_or(0, |targets| {
            let history_pixels =
                u64::from(targets.width) * u64::from(targets.height) * CLOUD_HISTORY_BUFFERS;
            let update_pixels = u64::from(targets.update_width) * u64::from(targets.update_height);
            (history_pixels + update_pixels)
                * (CLOUD_COLOR_BYTES_PER_PIXEL + CLOUD_META_BYTES_PER_PIXEL)
        });
        let submitted_world_indices = indirect_commands
            .iter()
            .map(|command| u64::from(command.index_count))
            .sum::<u64>();
        debug_assert!(submitted_world_indices.is_multiple_of(3));
        debug_assert!(
            world_material_indices.is_none_or(|counts| counts.total() == submitted_world_indices)
        );
        let submitted_world_vertices = visible
            .iter()
            .map(|candidate| {
                let chunk = candidate.chunk;
                let stride = if chunk.packed_vertices {
                    std::mem::size_of::<PackedSurfaceVertex>()
                } else {
                    std::mem::size_of::<SurfaceVertex>()
                };
                chunk.vertex_bytes / stride as u64
            })
            .sum();
        let sun_shadow_player_indices = shadow_player_slot.map_or(0, |_| {
            player_draws
                .iter()
                .map(|(part_index, _)| u64::from(self.player_parts[*part_index].index_count))
                .sum::<u64>()
        });
        let sun_shadow_caster_indices = shadow_indirect_commands
            .iter()
            .map(|command| u64::from(command.index_count))
            .sum::<u64>()
            + sun_shadow_player_indices;
        let mut sun_shadow_caster_indices_by_cascade = std::array::from_fn(|cascade| {
            shadow_draws[cascade]
                .iter()
                .map(|draw| u64::from(draw.index_count))
                .sum::<u64>()
        });
        sun_shadow_caster_indices_by_cascade[0] += sun_shadow_player_indices;
        let tree_instance_upload_bytes = tree_uniforms.len();
        let submitted_tree_impostors =
            (impostor_candidates as usize).min(crate::tree_impostor::MAX_TREE_IMPOSTORS);
        let impostor_upload_bytes = impostor_cull_upload_bytes as usize;
        let submitted_ground_cover_instances =
            (gc_candidates as usize).min(crate::ground_cover::MAX_GROUND_COVER_INSTANCES);
        let ground_cover_upload_bytes = gc_cull_upload_bytes as usize;
        self.sun_shadows.candidate_scratch = shadow_candidates;
        self.uniforms_scratch = uniforms;
        self.tree_uniforms_scratch = tree_uniforms;
        self.shadow_models_scratch = shadow_models;
        self.planar_main_visible_scratch = planar_main_visible;
        self.planar_grouped_scratch = planar_grouped;
        self.planar_indirect_commands_scratch = planar_indirect_commands;
        FrameStats {
            requested_cells: draw_cells.len(),
            resident_draw_cells,
            missing_draw_cells,
            candidate_chunks,
            visible_chunks,
            submitted_chunks,
            submitted_world_indices,
            world_material_indices,
            opaque_world_indices,
            feedback_world_indices: submitted_world_indices - opaque_world_indices,
            submitted_world_vertices,
            submitted_world_batches: arena_batches.len()
                + water_arena_batches.len()
                + waterfall_arena_batches.len(),
            indirect_world_batches: self.indirect_first_instance,
            submitted_landmark_chunks,
            submitted_u16_index_chunks,
            world_draw_upload_bytes: main_uniforms_len + landmark_uniforms.len(),
            dropped_chunks,
            dropped_player_parts,
            invalid_player_parts,
            submitted_player_parts: player_draws.len(),
            submitted_tree_instances: tree_instance_count,
            submitted_tree_batches: tree_draws.len(),
            tree_instancing_active,
            tree_instance_upload_bytes,
            submitted_tree_impostors,
            impostor_upload_bytes,
            submitted_ground_cover_instances,
            ground_cover_upload_bytes,
            submitted_light_cells: light_draws.len(),
            submitted_light_batches: light_arena_batches.len(),
            dropped_light_cells,
            draw_capacity: MAX_DRAWS,
            draw_overflow_total: self.draw_overflow_total,
            atmo_bind_group_rebuilt,
            cloud_working_set_bytes: allocated_cloud_bytes,
            sun_shadow_configured: self.sun_shadows.configured,
            sun_shadow_active,
            sun_shadow_cascades: usize::from(sun_shadow_active) * SUN_SHADOW_CASCADES,
            sun_shadow_updated_cascades: sun_shadow_update_mask.count_ones() as usize,
            sun_shadow_caster_chunks: submitted_shadow_parent_chunks,
            sun_shadow_caster_chunks_by_cascade,
            sun_shadow_caster_indices,
            sun_shadow_caster_indices_by_cascade,
            sun_shadow_batches: shadow_arena_batches.len()
                + usize::from(shadow_player_slot.is_some()),
            sun_shadow_capacity_drops,
            sun_shadow_working_set_bytes: self.sun_shadows.working_set_bytes,
            cpu_sun_shadow_preparation_ms,
            gpu_timing_sample_id,
            gpu_timing_completed: self.gpu_timing.as_ref().and_then(|timing| timing.completed),
            gpu_timing_issued_id: timing_slot
                .map(|slot| self.gpu_timing.as_ref().unwrap().slots[slot].frame_id),
            gpu_total_ms: gpu_timings.map(|timing| timing.total_ms),
            gpu_shadow_ms: gpu_timings.map(|timing| timing.shadow_ms),
            gpu_sky_env_ms: gpu_timings.map(|timing| timing.sky_env_ms),
            gpu_planar_refl_ms: gpu_timings.map(|timing| timing.planar_refl_ms),
            gpu_world_ms: gpu_timings.map(|timing| timing.world_ms),
            gpu_depth_resolve_ms: gpu_timings.map(|timing| timing.depth_resolve_ms),
            gpu_flora_ms: gpu_timings.and_then(|timing| timing.flora_ms),
            gpu_atmosphere_ms: gpu_timings.map(|timing| timing.atmosphere_ms),
            gpu_gtao_ms: gpu_timings.map(|timing| timing.gtao_ms),
            gpu_water_prep_ms: gpu_timings.map(|timing| timing.water_prep_ms),
            gpu_cloud_march_ms: gpu_timings.map(|timing| timing.cloud_march_ms),
            gpu_cloud_composite_ms: gpu_timings.map(|timing| timing.cloud_composite_ms),
            gpu_cloud_ms: gpu_timings.map(|timing| timing.cloud_ms),
            gpu_water_ms: gpu_timings.map(|timing| timing.water_ms),
            gpu_waterfall_ms: gpu_timings.map(|timing| timing.waterfall_ms),
            gpu_precipitation_ms: gpu_timings.map(|timing| timing.precipitation_ms),
            gpu_volumetric_ms: gpu_timings.map(|timing| timing.volumetric_ms),
            gpu_taa_ms: gpu_timings.map(|timing| timing.taa_ms),
            gpu_bloom_ms: gpu_timings.map(|timing| timing.bloom_ms),
            gpu_tonemap_ms: gpu_timings.map(|timing| timing.tonemap_ms),
            uploads,
            mesh: self.mesh_stats,
            flora: prepared_flora.stats,
            cpu_visibility_ms,
            cpu_world_draw_construction_ms,
            cpu_sorting_ms,
            cpu_uniform_construction_ms,
            cpu_grouping_ms,
            cpu_indirect_construction_ms,
            upload_preparation_ms,
            queue_upload_ms,
            draws: submitted_chunks,
            culled,
            culled_horizon,
            world_triangles,
            tree_triangles,
            triangles,
        }
    }
}

/// Windowed renderer: surface + depth management around `Renderer`.
pub struct Gfx {
    pub renderer: Renderer,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub render_width: u32,
    pub render_height: u32,
    render_resolution: crate::settings::RenderResolutionPreference,
    view_format: wgpu::TextureFormat,
    depth_view: wgpu::TextureView,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurfaceFrameError {
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

impl Gfx {
    pub async fn new(window: &crate::host::Window) -> Result<Self, Box<dyn std::error::Error>> {
        let initial_size = window.inner_size();
        #[cfg(not(target_arch = "wasm32"))]
        let (instance, surface) = {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                    Box::new(window.winit_arc()),
                ));
            let surface = instance.create_surface(window.winit_arc())?;
            (instance, surface)
        };
        #[cfg(target_arch = "wasm32")]
        let (instance, surface) = {
            let instance = wgpu::Instance::new(
                wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            );
            let surface = instance.create_surface(wgpu::SurfaceTarget::OffscreenCanvas(
                window.canvas().clone(),
            ))?;
            (instance, surface)
        };
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await?;
        let requested_features = renderer_features(
            adapter.features(),
            adapter.get_downlevel_capabilities().flags,
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vearth"),
                required_features: requested_features,
                ..Default::default()
            })
            .await?;
        // The page otherwise freezes on its last frame. Browsers lose the
        // device mostly when the GPU runs out of memory or its driver resets.
        #[cfg(target_arch = "wasm32")]
        device.set_device_lost_callback(|reason, message| {
            if reason != wgpu::DeviceLostReason::Destroyed {
                crate::host::post_to_page(
                    "fatal",
                    format!(
                        "the graphics device was lost ({message}). This usually means the \
                         GPU ran out of memory. Reload, and consider Settings, World, \
                         Render resolution: Performance"
                    )
                    .into(),
                );
            }
        });
        if requested_features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            log::info!("non-blocking GPU timestamp telemetry enabled");
        } else {
            log::info!("GPU timestamp telemetry unavailable on this adapter");
        }
        if requested_features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
            log::info!("batched indirect terrain draws enabled");
        } else {
            log::info!("indirect first-instance unavailable; using arena-backed direct draws");
        }

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        // Render both the world and egui through the sRGB view. egui supports
        // this with its linear-framebuffer shader; sharing the view preserves
        // Low Poly Earth's established translucent blending and shadow appearance.
        let view_format = format.add_srgb_suffix();
        let present_mode = match vearth_platform::env::var("VEARTH_PRESENT_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("fifo") => wgpu::PresentMode::Fifo,
            Some("immediate") if caps.present_modes.contains(&wgpu::PresentMode::Immediate) => {
                wgpu::PresentMode::Immediate
            }
            Some("immediate" | "novsync" | "auto_no_vsync") => wgpu::PresentMode::AutoNoVsync,
            Some("mailbox") if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) => {
                wgpu::PresentMode::Mailbox
            }
            Some("mailbox") => wgpu::PresentMode::AutoNoVsync,
            _ => wgpu::PresentMode::AutoVsync,
        };
        log::info!("surface present mode: {present_mode:?}");
        let display_w = initial_size.width.max(1);
        let display_h = initial_size.height.max(1);
        let render_resolution = crate::settings::RenderResolutionPreference::default();
        let (render_width, render_height) = render_resolution.internal_size(display_w, display_h);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: display_w,
            height: display_h,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: if view_format == format {
                vec![]
            } else {
                vec![view_format]
            },
        };
        surface.configure(&device, &config);
        let depth_view = create_depth(&device, render_width, render_height);
        let renderer = Renderer::new(device, queue, view_format);
        Ok(Gfx {
            renderer,
            surface,
            config,
            render_width,
            render_height,
            render_resolution,
            view_format,
            depth_view,
        })
    }

    pub fn view_format(&self) -> wgpu::TextureFormat {
        self.view_format
    }

    pub fn set_render_resolution(
        &mut self,
        preference: crate::settings::RenderResolutionPreference,
    ) {
        self.render_resolution = preference;
        let (rw, rh) = preference.internal_size(self.config.width, self.config.height);
        if rw != self.render_width || rh != self.render_height {
            self.render_width = rw;
            self.render_height = rh;
            self.depth_view = create_depth(&self.renderer.device, rw, rh);
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let display_w = width.max(1);
        let display_h = height.max(1);
        self.config.width = display_w;
        self.config.height = display_h;
        self.surface.configure(&self.renderer.device, &self.config);
        let (rw, rh) = self.render_resolution.internal_size(display_w, display_h);
        self.render_width = rw;
        self.render_height = rh;
        self.depth_view = create_depth(&self.renderer.device, rw, rh);
    }

    /// Acquire the swapchain frame. Render the world with `render_world`,
    /// optionally paint overlays onto `FrameTarget::view`, then `present`.
    pub fn begin_frame(&mut self) -> Result<FrameTarget, SurfaceFrameError> {
        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(output)
            | wgpu::CurrentSurfaceTexture::Suboptimal(output) => output,
            wgpu::CurrentSurfaceTexture::Timeout => return Err(SurfaceFrameError::Timeout),
            wgpu::CurrentSurfaceTexture::Occluded => return Err(SurfaceFrameError::Occluded),
            wgpu::CurrentSurfaceTexture::Outdated => return Err(SurfaceFrameError::Outdated),
            wgpu::CurrentSurfaceTexture::Lost => return Err(SurfaceFrameError::Lost),
            wgpu::CurrentSurfaceTexture::Validation => return Err(SurfaceFrameError::Validation),
        };
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.view_format),
            ..Default::default()
        });
        Ok(FrameTarget { output, view })
    }

    /// Present a lightweight launch frame while provider discovery and cache
    /// setup continue off the event-loop thread.
    pub fn begin_launch_frame(&mut self, failed: bool) -> Result<FrameTarget, SurfaceFrameError> {
        let clear = if failed {
            wgpu::Color {
                r: 0.045,
                g: 0.006,
                b: 0.008,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.0024,
                g: 0.00335,
                b: 0.00335,
                a: 1.0,
            }
        };
        self.begin_cleared_frame("launch frame", clear)
    }

    /// Acquire and initialize a frame for the opaque map-only UI.
    pub fn begin_map_frame(&mut self) -> Result<FrameTarget, SurfaceFrameError> {
        self.begin_cleared_frame("map frame", wgpu::Color::BLACK)
    }

    fn begin_cleared_frame(
        &mut self,
        label: &'static str,
        clear: wgpu::Color,
    ) -> Result<FrameTarget, SurfaceFrameError> {
        let target = self.begin_frame()?;
        let mut encoder = self
            .renderer
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.renderer.queue.submit([encoder.finish()]);
        Ok(target)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_world(
        &mut self,
        target: &FrameTarget,
        cam_pos: DVec3,
        view_rot: DMat4,
        fov_y: f64,
        draw_cells: &[DrawCell],
        lighting: Lighting,
        weather: WeatherRenderState,
        player: Option<&PlayerDraw>,
    ) -> FrameStats {
        self.renderer.render_with_display_size(
            &target.view,
            &self.depth_view,
            self.render_width,
            self.render_height,
            self.config.width,
            self.config.height,
            cam_pos,
            view_rot,
            fov_y,
            draw_cells,
            lighting,
            weather,
            player,
        )
    }

    pub fn frame(
        &mut self,
        cam_pos: DVec3,
        view_rot: DMat4,
        fov_y: f64,
        draw_cells: &[DrawCell],
        lighting: Lighting,
    ) -> Result<FrameStats, SurfaceFrameError> {
        let target = self.begin_frame()?;
        let weather = crate::weather::WeatherModel::new(Default::default())
            .render_state(cam_pos, lighting.utc_seconds);
        let stats = self.render_world(
            &target, cam_pos, view_rot, fov_y, draw_cells, lighting, weather, None,
        );
        target.present(&self.renderer.queue);
        Ok(stats)
    }
}

pub struct FrameTarget {
    output: wgpu::SurfaceTexture,
    pub view: wgpu::TextureView,
}

impl FrameTarget {
    pub fn present(self, queue: &wgpu::Queue) {
        queue.present(self.output);
    }
}

pub fn create_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Left/right/bottom/top planes of `m` as (normal, d), inward-positive.
/// The infinite-reverse projection has no far plane, and its near row is
/// degenerate ((0,0,0,z_near) — normalizing it would produce NaNs); the four
/// side planes intersect at the camera, so they also exclude everything
/// behind it.
fn frustum_planes(m: &DMat4) -> [(DVec3, f64); 4] {
    let r = |i: usize| DVec3::new(m.x_axis[i], m.y_axis[i], m.z_axis[i]);
    let w = DVec3::new(m.x_axis.w, m.y_axis.w, m.z_axis.w);
    let dw = m.w_axis.w;
    let d = |i: usize| m.w_axis[i];
    let mut planes = [
        (w + r(0), dw + d(0)), // left
        (w - r(0), dw - d(0)), // right
        (w + r(1), dw + d(1)), // bottom
        (w - r(1), dw - d(1)), // top
    ];
    for (n, pd) in &mut planes {
        let len = n.length();
        *n /= len;
        *pd /= len;
    }
    planes
}

fn sphere_visible(planes: &[(DVec3, f64); 4], center: DVec3, radius: f64) -> bool {
    planes
        .iter()
        .all(|(n, d)| n.dot(center) + d + radius >= 0.0)
}

fn sphere_fully_inside(planes: &[(DVec3, f64); 4], center: DVec3, radius: f64) -> bool {
    planes.iter().all(|(n, d)| n.dot(center) + d >= radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Explicit destruction exercises the renderer resource boundary because
    /// backend devices have no portable fault-injection API. This is ignored in
    /// ordinary CI because it requires a native graphics adapter.
    #[test]
    #[ignore = "requires a native GPU adapter"]
    fn gpu_device_destroy_and_renderer_recreate() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("native adapter");
        let features = renderer_features(
            adapter.features(),
            adapter.get_downlevel_capabilities().flags,
        );
        let request_device = || {
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vearth device recreation test"),
                required_features: features,
                ..Default::default()
            }))
            .expect("device")
        };

        let (first_device, first_queue) = request_device();
        let first = Renderer::new(
            first_device,
            first_queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        first.device.destroy();
        drop(first);

        let (replacement_device, replacement_queue) = request_device();
        let replacement = Renderer::new(
            replacement_device,
            replacement_queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        replacement
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }
    fn empty_cell_gpu() -> CellGpu {
        CellGpu {
            upload_generation: 0,
            horizon: vearth_core::lod::CellHorizon::new(CellId::root(
                vearth_core::cubesphere::Face(0),
            )),
            chunks: Vec::new(),
            lights: None,
            trees: Vec::new(),
            trees_bound: None,
            impostor_handle: None,
            impostor_profiles_mask: 0,
            ground_cover_handle: None,
            ground_cover_bound: None,
            flora: Vec::new(),
            flora_frame: None,
            planar_extra_bound: None,
        }
    }

    #[test]
    fn gpu_resident_slots_reject_stale_generations() {
        let mut residents = ResidentGpuStore::default();
        let first = ResidentId::for_test(3, 7);
        assert!(residents.insert(first, empty_cell_gpu()).is_none());
        assert!(residents.contains(first));
        assert_eq!(residents.len(), 1);
        assert!(residents.remove(ResidentId::for_test(3, 6)).is_none());
        assert!(residents.contains(first));
        assert!(residents.remove(first).is_some());
        assert!(!residents.contains(first));

        let replacement = ResidentId::for_test(3, 8);
        assert!(residents.insert(replacement, empty_cell_gpu()).is_none());
        assert!(residents.get(first).is_none());
        assert!(residents.get(replacement).is_some());
    }

    #[test]
    fn specialized_draw_records_have_exact_storage_strides() {
        assert_eq!(std::mem::size_of::<TreeU>(), TREE_U_SIZE as usize);
        assert_eq!(std::mem::size_of::<TerrainU>(), TERRAIN_U_SIZE as usize);
        assert_eq!(std::mem::size_of::<LandmarkU>(), LANDMARK_U_SIZE as usize);
        assert_eq!(std::mem::size_of::<LightU>(), LIGHT_U_SIZE as usize);
        assert_eq!(
            std::mem::size_of::<FloraInstance>(),
            FLORA_INSTANCE_SIZE as usize
        );
        assert_eq!(
            MAX_FLORA_INSTANCES,
            MAX_FLORA_UPLOAD_BYTES / std::mem::size_of::<FloraInstance>()
        );
        assert!(
            MAX_FLORA_UPLOAD_BYTES - MAX_FLORA_INSTANCES * std::mem::size_of::<FloraInstance>()
                < std::mem::size_of::<FloraInstance>()
        );
    }

    fn flora_test_descriptor() -> FloraCell {
        FloraCell {
            archetype: vearth_gen::flora::FloraArchetype::Cereal,
            calendar: vearth_gen::flora::CultivationCalendar::TemperateSummer,
            field_seed: 0x1234_5678_9abc_def0,
            row_heading_rad: 0.75,
            palette: 3,
            base_density: 250,
            coverage: [u32::MAX; 8],
            ground_base_cm: 120,
            ground_cm: [0; 25],
            phenology_offset: 17,
            curated_style: 0,
        }
    }

    fn flora_test_unit(
        descriptor: &FloraCell,
        index: usize,
        lod: FloraLod,
        distance_m: f64,
    ) -> VisibleFloraUnit<'_> {
        VisibleFloraUnit {
            cell: CellId {
                face: vearth_core::cubesphere::Face(0),
                level: 19,
                i: index as u32,
                j: 7,
            },
            descriptor_index: 0,
            descriptor,
            frame: FloraFrameGpu {
                model: DMat4::IDENTITY,
                bound_center: DVec3::ZERO,
                bound_radius: 20.0,
                local_y_min: 0.0,
                local_y_max: 4.0,
            },
            terrain_fade: 1.0,
            distance_m,
            assignments: [
                FloraLodAssignment { lod, fade: 1.0 },
                FloraLodAssignment {
                    lod: FloraLod::Coarse,
                    fade: 0.0,
                },
            ],
            assignment_count: 1,
        }
    }

    #[test]
    fn flora_lod_bands_are_complementary_and_end_at_surface_handoff() {
        let keeps = |alpha: f32, noise: f32| {
            alpha >= 1.0
                || if alpha >= 0.0 {
                    noise < alpha
                } else {
                    noise >= 1.0 + alpha
                }
        };
        for distance in [50.1, 60.0, 69.9, 180.1, 200.0, 219.9, 550.1, 600.0, 649.9] {
            let (assignments, count) = flora_lod_assignments(distance);
            assert_eq!(count, 2);
            for noise in [0.0, 0.13, 0.49, 0.5, 0.87, 0.999] {
                assert_ne!(
                    keeps(assignments[0].fade, noise),
                    keeps(assignments[1].fade, noise),
                    "distance {distance}, noise {noise}"
                );
            }
        }
        assert_eq!(flora_lod_assignments(4_999.99).1, 1);
        assert_eq!(flora_lod_assignments(5_999.99).1, 1);
        assert_eq!(flora_lod_assignments(6_000.0).1, 0);
    }

    #[test]
    fn flora_distance_uses_the_ground_prism_not_the_cell_sphere() {
        let frame = FloraFrameGpu {
            model: DMat4::IDENTITY,
            bound_center: DVec3::new(16.0, 2.0, 16.0),
            // Deliberately larger than the camera distance: sphere-distance
            // gating would incorrectly classify this orbital view as close.
            bound_radius: 2_000.0,
            local_y_min: 0.0,
            local_y_max: 4.0,
        };
        assert!(
            (flora_frame_distance(frame, DVec3::new(16.0, 1_004.0, 16.0)) - 1_000.0).abs() < 1.0e-9
        );
        assert_eq!(
            flora_frame_distance(frame, DVec3::new(20.0, 2.0, 20.0)),
            0.0
        );
    }

    #[test]
    fn canonical_parent_candidates_are_a_subset_of_child_candidates() {
        let parent = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 18,
            i: 42_000,
            j: 81_000,
        };
        let child_points: HashSet<_> = parent
            .children()
            .into_iter()
            .flat_map(|child| {
                (0..256).map(move |candidate| canonical_flora_lattice(child, candidate))
            })
            .collect();
        for candidate in 0..512 {
            assert!(
                child_points.contains(&canonical_flora_lattice(parent, candidate)),
                "parent candidate {candidate} reorganized at terrain refinement"
            );
        }
    }

    #[test]
    fn multi_kilometre_field_is_bounded_without_plant_allocations() {
        let descriptor = flora_test_descriptor();
        let units = (0..1_000)
            .map(|index| flora_test_unit(&descriptor, index, FloraLod::Close, index as f64))
            .collect();
        let prepared = prepare_flora(units, DVec3::ZERO, 1_000);
        assert!(prepared.stats.glyphs > 0);
        assert!(!prepared.instances.is_empty());
        assert_eq!(
            prepared.stats.visible_by_calendar
                [vearth_gen::flora::CultivationCalendar::TemperateSummer as usize],
            1_000
        );
        assert_eq!(
            prepared.stats.visible_by_registry,
            [0; vearth_gen::flower_destinations::FLOWER_DESTINATION_COUNT]
        );
        assert_eq!(prepared.stats.cells_suppressed_by_glyph_budget, 0);
        assert!(prepared.stats.cells_suppressed_by_triangle_budget > 0);
        assert_eq!(prepared.stats.cells_suppressed_by_upload_budget, 0);
        assert_eq!(
            prepared.stats.suppression_reason,
            FloraSuppressionReason::TriangleBudget
        );
        assert_eq!(prepared.stats.glyph_budget, MAX_FLORA_GLYPHS);
        assert!(prepared.stats.triangles <= MAX_FLORA_TRIANGLES);
        assert!(prepared.stats.draw_calls <= MAX_FLORA_DRAWS);
        assert!(prepared.stats.instance_upload_bytes <= MAX_FLORA_UPLOAD_BYTES);
        // The only CPU/GPU records are cell descriptors/instances.
        assert_eq!(
            prepared.stats.instance_upload_bytes,
            prepared.instances.len() * std::mem::size_of::<FloraInstance>()
        );
    }

    #[test]
    fn managed_perennial_stress_is_bounded_by_cells_not_tree_vine_or_post_counts() {
        use vearth_gen::flora::FloraArchetype;

        for archetype in [FloraArchetype::Orchard, FloraArchetype::Vineyard] {
            let mut descriptor = flora_test_descriptor();
            descriptor.archetype = archetype;
            let units = (0..2_000)
                .map(|index| flora_test_unit(&descriptor, index, FloraLod::Close, index as f64))
                .collect();
            let prepared = prepare_flora(units, DVec3::ZERO, 2_000);
            assert_eq!(prepared.draws.len(), 1);
            assert!(
                prepared.stats.cells_suppressed_by_glyph_budget
                    + prepared.stats.cells_suppressed_by_triangle_budget
                    + prepared.stats.cells_suppressed_by_upload_budget
                    > 0
            );
            assert!(prepared.stats.glyphs <= MAX_FLORA_GLYPHS);
            assert!(prepared.stats.triangles <= MAX_FLORA_TRIANGLES);
            assert!(prepared.stats.instance_upload_bytes <= MAX_FLORA_UPLOAD_BYTES);
            assert_eq!(
                prepared.stats.instance_upload_bytes,
                prepared.instances.len() * std::mem::size_of::<FloraInstance>()
            );
        }
    }

    #[test]
    fn flora_upload_gate_is_independent_of_the_glyph_gate() {
        let descriptor = flora_test_descriptor();
        let units = (0..1_000)
            .map(|index| flora_test_unit(&descriptor, index, FloraLod::Coarse, index as f64))
            .collect();
        let prepared = prepare_flora(units, DVec3::ZERO, 1_000);
        assert_eq!(prepared.instances.len(), MAX_FLORA_INSTANCES);
        assert_eq!(
            prepared.stats.instance_upload_bytes,
            MAX_FLORA_INSTANCES * FLORA_INSTANCE_SIZE as usize
        );
        assert_eq!(
            prepared.stats.glyphs,
            MAX_FLORA_INSTANCES as u32
                * flora_candidate_target(FloraTopology::CropFlower, FloraLod::Coarse)
        );
        assert_eq!(
            prepared.stats.cells_suppressed_by_upload_budget,
            1_000 - MAX_FLORA_INSTANCES
        );
        assert_eq!(prepared.stats.cells_suppressed_by_glyph_budget, 0);
        assert_eq!(
            prepared.stats.suppression_reason,
            FloraSuppressionReason::InstanceUploadBudget
        );
        assert_eq!(
            prepared.stats.instance_upload_budget_bytes,
            MAX_FLORA_UPLOAD_BYTES
        );
    }

    #[test]
    fn aggregate_budget_sampling_spans_the_field_and_preserves_near_cells() {
        let descriptor = flora_test_descriptor();
        let mut units = (0..1_000)
            .map(|index| {
                flora_test_unit(&descriptor, index, FloraLod::Distant, 700.0 + index as f64)
            })
            .collect::<Vec<_>>();
        units.extend((1_000..1_010).map(|index| {
            flora_test_unit(&descriptor, index, FloraLod::Close, index as f64 - 995.0)
        }));
        let prepared = prepare_flora(units, DVec3::ZERO, 1_010);
        let selected = prepared
            .instances
            .iter()
            .map(|instance| instance.identity[2])
            .collect::<HashSet<_>>();
        assert!((1_000..1_010).all(|index| selected.contains(&index)));
        assert!(
            selected.iter().any(|index| *index < 100)
                && selected.iter().any(|index| (450..550).contains(index))
                && selected.iter().any(|index| *index > 900),
            "aggregate sampling must cover the front, middle and back of the field"
        );
    }

    #[test]
    fn flower_surfaces_are_neutral_and_close_structure_survives_without_heads() {
        let source = include_str!("shader.wgsl");
        assert!(source.contains("field_runtime_presence = 0.0"));
        assert!(!source.contains("0.025 + bloom * 0.975"));

        let flora = include_str!("flora.wgsl");
        assert!(flora.contains("let flower_head_present = hash_unit(candidate_hash("));
        assert!(flora.contains("if (flower_head_present) {"));
        assert!(flora.contains("A non-blooming"));
    }

    #[test]
    fn orchard_aggregates_are_bounded_full_height_rows_not_flat_scaled_patches() {
        let source = include_str!("flora.wgsl");
        let aggregate = source
            .split("} else if (orchard) {")
            .nth(2)
            .expect("orchard aggregate branch")
            .split("} else if (vineyard) {")
            .next()
            .expect("orchard branch end")
            .split("if (aggregate) {")
            .nth(1)
            .expect("orchard aggregate body")
            .split("} else if (primitive > 0u) {")
            .next()
            .expect("orchard aggregate body end");
        assert!(aggregate.contains("form.trunk_height_m + form.crown_height_m"));
        assert!(aggregate.contains("aggregate_height_m * 0.5"));
        assert!(aggregate.contains("min(form.crown_along_m * distance_scale, 10.0)"));
        assert!(aggregate.contains("min(form.crown_across_m * distance_scale, 5.5)"));
        assert!(!aggregate.contains("terrain_lod_scale"));
        assert!(!aggregate.contains("season.density"));
    }

    #[test]
    fn middle_crop_flower_clusters_are_single_solids_while_managed_forms_stay_compound() {
        assert_eq!(
            flora_triangles_per_glyph(FloraTopology::CropFlower, FloraLod::Middle),
            12
        );
        for topology in [FloraTopology::Orchard, FloraTopology::Vineyard] {
            assert_eq!(flora_triangles_per_glyph(topology, FloraLod::Middle), 24);
        }
        let source = include_str!("flora.wgsl");
        assert!(source.contains("let compound_middle = archetype >= 7u && lod == 1u"));
        assert!(source.contains("((crop || flower) && lod >= 1u)"));
    }

    #[test]
    fn flora_cuboid_indices_reuse_face_vertices_without_changing_triangle_order() {
        let indices = flora_index_data();
        let expected_len = MAX_FLORA_CANDIDATES_PER_INSTANCE as usize
            * (FLORA_INDICES_PER_BOX + FLORA_INDICES_PER_BOX * 2) as usize;
        assert_eq!(indices.len(), expected_len);

        let one_box = &indices[..FLORA_INDICES_PER_BOX as usize];
        for face in 0..6u16 {
            let base = face * 4;
            assert_eq!(
                &one_box[face as usize * 6..face as usize * 6 + 6],
                &[base, base + 1, base + 2, base, base + 2, base + 3],
            );
        }
        let legacy_corners = [0u16, 1, 2, 0, 2, 3];
        for (legacy_vertex, &indexed_vertex) in one_box.iter().enumerate() {
            let legacy_face = legacy_vertex as u16 / 6;
            let legacy_corner = legacy_corners[legacy_vertex % 6];
            assert_eq!(indexed_vertex / 4, legacy_face);
            assert_eq!(indexed_vertex % 4, legacy_corner);
        }

        let compound_start = FLORA_COMPOUND_INDEX_OFFSET as usize;
        let first_compound =
            &indices[compound_start..compound_start + (FLORA_INDICES_PER_BOX * 2) as usize];
        assert_eq!(&first_compound[..FLORA_INDICES_PER_BOX as usize], one_box,);
        assert_eq!(
            first_compound
                .iter()
                .copied()
                .max()
                .expect("compound glyph has indices"),
            47,
        );

        for topology in [
            FloraTopology::CropFlower,
            FloraTopology::Orchard,
            FloraTopology::Vineyard,
        ] {
            for lod in [
                FloraLod::Close,
                FloraLod::Middle,
                FloraLod::Coarse,
                FloraLod::Distant,
            ] {
                let candidates = flora_candidate_target(topology, lod);
                assert!(candidates <= MAX_FLORA_CANDIDATES_PER_INSTANCE);
                let range = flora_index_range(topology, lod);
                assert_eq!(
                    range.end - range.start,
                    candidates * flora_indices_per_glyph(topology, lod),
                );
                let referenced = &indices[range.start as usize..range.end as usize];
                assert_eq!(
                    u32::from(*referenced.iter().max().expect("draw has indices")) + 1,
                    candidates * flora_boxes_per_glyph(topology, lod) * FLORA_VERTICES_PER_BOX,
                );
            }
        }
    }

    #[test]
    fn flower_canopy_uses_unified_ground_aligned_grid_across_middle_coarse_and_distant_lods() {
        use vearth_gen::flora::FloraArchetype::{FlowerCrop, MeadowWildflowers, OrnamentalBed};
        for archetype in [FlowerCrop, OrnamentalBed, MeadowWildflowers] {
            assert_eq!(flora_active_candidates(archetype, FloraLod::Close), 512);
            for lod in [FloraLod::Middle, FloraLod::Coarse, FloraLod::Distant] {
                assert_eq!(
                    flora_active_candidates(archetype, lod),
                    CROP_DISTANT_GRID_EDGE.pow(2),
                    "{archetype:?} at {lod:?} must emit the 4x4 ground-aligned canopy grid"
                );
            }
        }
        let source = include_str!("flora.wgsl");
        assert!(source.contains("fn shade_flower_canopy("));
        assert!(source.contains("fn flower_soft_coverage("));
        assert!(source.contains("let flower_canopy_surface ="));
    }

    #[test]
    fn distant_crop_canopy_matches_ground_planes_and_shared_draw_capacity() {
        use vearth_gen::flora::FloraArchetype;
        let mut crop = flora_test_descriptor();
        crop.archetype = FloraArchetype::Cereal;
        crop.ground_base_cm = 0;
        for (index, sample) in crop.ground_cm.iter_mut().enumerate() {
            let (x, z) = (index % 5, index / 5);
            *sample = (((x * 13 + z * 7) % 5) * 100) as i16;
        }
        let interpolated_canopy = |columns: u32, rows: u32, x: f32, z: f32| {
            let gx = x * columns as f32;
            let gz = z * rows as f32;
            let ix = (gx.floor() as u32).min(columns - 1);
            let iz = (gz.floor() as u32).min(rows - 1);
            let (fx, fz) = (gx - ix as f32, gz - iz as f32);
            let h = |dx, dz| {
                crop.ground_height_m(
                    (ix + dx) as f32 / columns as f32,
                    (iz + dz) as f32 / rows as f32,
                )
            };
            let (a, b, c, d) = (h(0, 0), h(1, 0), h(0, 1), h(1, 1));
            if fz <= fx {
                a + (b - a) * fx + (d - b) * fz
            } else {
                a + (d - c) * fx + (c - a) * fz
            }
        };
        let mut old_error = 0.0_f32;
        for z in 0..=16 {
            for x in 0..=16 {
                let (x, z) = (x as f32 / 16.0, z as f32 / 16.0);
                let ground = crop.ground_height_m(x, z);
                assert!(
                    (interpolated_canopy(CROP_DISTANT_GRID_EDGE, CROP_DISTANT_GRID_EDGE, x, z)
                        - ground)
                        .abs()
                        < 1.0e-5
                );
                old_error = old_error.max((interpolated_canopy(3, 4, x, z) - ground).abs());
            }
        }
        assert!(
            old_error > 0.5,
            "fixture must expose the misaligned overview grid"
        );
        let mut flower = crop.clone();
        flower.archetype = FloraArchetype::FlowerCrop;
        let prepared = prepare_flora(
            vec![
                flora_test_unit(&crop, 1, FloraLod::Distant, 1000.0),
                flora_test_unit(&flower, 2, FloraLod::Distant, 1000.0),
            ],
            DVec3::ZERO,
            2,
        );
        assert_eq!(prepared.draws.len(), 1);
        assert!(
            prepared
                .instances
                .iter()
                .all(|instance| instance.state[2] == 16)
        );
        assert_eq!(prepared.stats.glyphs, 32);
        assert!(prepared.stats.glyphs <= MAX_FLORA_GLYPHS);
        assert!(prepared.stats.triangles <= MAX_FLORA_TRIANGLES);
        assert_eq!(
            flora_index_range(FloraTopology::CropFlower, FloraLod::Distant).len(),
            16 * FLORA_INDICES_PER_BOX as usize
        );
    }

    #[test]
    fn worst_case_topology_lod_mix_stays_below_the_draw_gate() {
        use vearth_gen::flora::FloraArchetype;
        let keys: HashSet<_> = [
            FloraArchetype::Cereal,
            FloraArchetype::BroadleafRows,
            FloraArchetype::TallRows,
            FloraArchetype::LowDenseCrop,
            FloraArchetype::FlowerCrop,
            FloraArchetype::OrnamentalBed,
            FloraArchetype::MeadowWildflowers,
            FloraArchetype::Orchard,
            FloraArchetype::Vineyard,
        ]
        .into_iter()
        .flat_map(|archetype| {
            [
                FloraLod::Close,
                FloraLod::Middle,
                FloraLod::Coarse,
                FloraLod::Distant,
            ]
            .map(move |lod| (flora_topology(archetype), lod))
        })
        .collect();
        assert_eq!(keys.len(), 12);
        assert!(keys.len() <= MAX_FLORA_DRAWS);
    }

    #[test]
    fn generic_crop_clusters_represent_more_plants_than_flower_glyphs() {
        let crop_descriptor = flora_test_descriptor();
        let crop_units = vec![flora_test_unit(&crop_descriptor, 0, FloraLod::Close, 20.0)];
        let crop = prepare_flora(crop_units, DVec3::ZERO, 1);

        let mut flower_descriptor = crop_descriptor.clone();
        flower_descriptor.archetype = vearth_gen::flora::FloraArchetype::FlowerCrop;
        flower_descriptor.base_density = 232;
        let flower_units = vec![flora_test_unit(
            &flower_descriptor,
            0,
            FloraLod::Close,
            20.0,
        )];
        let flower = prepare_flora(flower_units, DVec3::ZERO, 1);

        assert!(crop.stats.estimated_crop_clusters > 0.0);
        assert_eq!(flower.stats.estimated_crop_clusters, 0.0);
        assert!(
            crop.stats.estimated_crop_plant_equivalents > flower.stats.estimated_flower_heads * 2.0,
            "crop plant equivalents {:.0} should substantially exceed flower heads {:.0}",
            crop.stats.estimated_crop_plant_equivalents,
            flower.stats.estimated_flower_heads,
        );
    }

    #[test]
    fn generic_flower_shader_palette_matches_the_generator_surface_palette() {
        let source = include_str!("flora.wgsl");
        for palette in 0..4 {
            for color in vearth_gen::flora::generic_flower_palette_linear(palette) {
                let literal = format!(
                    "vec3<f32>({:.6}, {:.6}, {:.6})",
                    color[0], color[1], color[2]
                );
                assert!(
                    source.contains(&literal),
                    "shader is missing generator palette color {literal}"
                );
            }
        }
    }

    #[test]
    fn surface_shaders_share_shadowed_key_and_hemisphere_fill() {
        let terrain = include_str!("shader.wgsl");
        let flora = include_str!("flora.wgsl");
        for (shader, geometric_ndl) in [
            (terrain, "geom_n, shadow_ndl, vec2<u32>(in.clip.xy)"),
            (flora, "ndl"),
        ] {
            // Shadow bias follows geometry, not texture-derived bump normals.
            assert!(shader.contains(&format!(
                "let key_visibility = sun_visibility(in.world_pos, {geometric_ndl});"
            )));
            assert!(shader.contains("return mix(1.0, visibility, sun_shadow.tuning.y);"));
            assert!(shader.contains("sun_shadow.tuning.y <= 0.0 || ndl <= 0.0"));
            assert!(shader.contains("let moon_visibility = moon_horizon * moon_phase;"));
            assert!(!shader.contains("sunlight_overlay"));
            // Shadows attenuate only the Sun: night fill and emissive
            // material responses remain independent of the shadow map.
            assert!(!shader.contains("albedo *= sun_visibility"));
        }
        // World surfaces (including buildings) use true physical Lambert with zero
        // shadow leak and unified LookDev hemisphere fill.
        assert!(!terrain.contains("mix(0.08, 1.0, key_visibility)"));
        assert!(terrain.contains("base_sun = direct_color * phys_ndl * key_visibility;"));
        assert!(
            terrain.contains("mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, sky_up)")
        );
        assert!(terrain.contains("let base_lighting = (ambient + base_sun + base_moon) * ao;"));
        assert!(flora.contains("ambient + base_direct + moon"));
        let function_body = |source: &'static str, name: &str| {
            let start = source.find(&format!("fn {name}(")).unwrap();
            let body = &source[start..];
            let mut depth = 0_i32;
            let mut entered = false;
            let end = body
                .char_indices()
                .find_map(|(index, c)| {
                    if c == '{' {
                        depth += 1;
                        entered = true;
                    }
                    if c == '}' {
                        depth -= 1;
                    }
                    (entered && depth == 0).then_some(index + 1)
                })
                .unwrap();
            &body[..end]
        };
        for name in ["illustrative_diffuse", "illustrative_fill"] {
            assert_eq!(function_body(terrain, name), function_body(flora, name));
        }
    }

    #[test]
    fn flora_shader_is_vertex_index_procedural_static_and_opaque() {
        let source = include_str!("flora.wgsl");
        assert!(source.contains("@builtin(vertex_index) vertex_index"));
        assert!(source.contains("@builtin(instance_index) instance_index"));
        assert!(source.contains("fn coverage_at"));
        assert!(source.contains("fn ground_height"));
        assert!(source.contains("fn crop_form"));
        assert!(source.contains("fn flower_form"));
        assert!(source.contains("fn orchard_form"));
        assert!(source.contains("fn vineyard_form"));
        assert!(source.contains("fn crop_head_scale"));
        assert!(source.contains("fn box_vertex"));
        assert!(source.contains("six independently shaded faces"));
        assert!(source.contains("vertices_per_glyph = select(24u, 48u"));
        assert!(source.contains("static index buffer emits each face as 0,1,2,0,2,3"));
        assert!(!source.contains("vertices_per_glyph = select(36u, 72u"));
        assert!(source.contains("fn flower_head_color"));
        assert!(source.contains("fn curated_flower_color"));
        assert!(source.contains("fn generic_flower_color"));
        assert!(source.contains("fn crop_field_color"));
        assert!(source.contains("fn crop_canopy_vertex"));
        assert!(source.contains("case 30u:"));
        assert!(source.contains("fn flora_season_state"));
        assert!(source.contains("existence_threshold *= season.density"));
        assert!(source.contains("height_m *= season.height"));
        assert!(source.contains("g.weather4.x"));
        assert!(source.contains("g.weather1.y"));
        assert!(source.contains("g.weather6.w"));
        assert!(source.contains("g.viewport.y"));
        assert!(source.contains("row_center_m"));
        assert!(source.contains("row_origin_phase"));
        assert!(source.contains("perturb_origin_phase"));
        assert!(source.contains("along_center_m"));
        assert!(source.contains("managed_inside"));
        assert!(source.contains("form.post_period > 0u"));
        assert!(source.contains("fn dither_keeps"));
        assert!(!source.contains("g.wind"));
        assert!(!source.contains("textureSample("));
        assert!(source.contains("var leaf_atlas: texture_2d_array<f32>"));
        assert!(source.contains("var landscape_noise_tex: texture_2d<f32>"));
        assert!(source.contains("var landscape_slope_tex: texture_2d<f32>"));
        assert!(source.contains("var smooth_samp: sampler"));
        let material_start = source.find("fn leaf_surface(").unwrap();
        let material_end = source[material_start..].find("@fragment").unwrap() + material_start;
        let material = &source[material_start..material_end];
        assert_eq!(material.matches("textureSampleGrad(").count(), 3);
        assert!(!material.contains("discard") && !material.contains("painted.a"));
        assert!(source.contains("apply_aerial_perspective(lit, in.world_pos, 0.0), 1.0"));
        assert!(source.contains("texture_depth_2d_array"));
        assert!(source.contains("textureSampleCompare"));
    }

    #[test]
    fn flora_instance_uses_alignment_tail_for_field_wide_crop_rows() {
        let mut descriptor = flora_test_descriptor();
        for (index, value) in descriptor.ground_cm.iter_mut().enumerate() {
            *value = (index as i32 * 317 - 3_700) as i16;
        }
        descriptor.ground_cm[0] = i16::MIN;
        descriptor.ground_cm[24] = i16::MAX;
        let unit = flora_test_unit(&descriptor, 0, FloraLod::Close, 20.0);
        let instance = make_flora_instance(
            &unit,
            FloraLodAssignment {
                lod: FloraLod::Close,
                fade: 1.0,
            },
            DVec3::ZERO,
        );
        let phases =
            crop_row_cell_phases(unit.cell, descriptor.row_heading_rad, descriptor.field_seed);
        assert_eq!(
            instance.crop_rows,
            [
                crop_row_spacing_m(descriptor.field_seed).to_bits(),
                phases[0].to_bits(),
                phases[1].to_bits(),
            ]
        );
        assert_eq!(
            std::mem::size_of::<FloraInstance>(),
            FLORA_INSTANCE_SIZE as usize
        );
        assert_eq!(
            instance.state[0] >> 24,
            u32::from(descriptor.calendar as u8)
        );
        assert_eq!(
            (instance.state[3] >> 16) & 0xff,
            u32::from(descriptor.palette)
        );
        assert_eq!(instance.ground_base_cm, descriptor.ground_base_cm);
        for (index, expected) in descriptor.ground_cm.into_iter().enumerate() {
            let bit = index * FLORA_GROUND_OFFSET_BITS;
            let word = bit / u32::BITS as usize;
            let shift = bit % u32::BITS as usize;
            let mut packed = instance.ground_offsets_cm[word] >> shift;
            if shift + FLORA_GROUND_OFFSET_BITS > u32::BITS as usize {
                packed |= instance.ground_offsets_cm[word + 1] << (u32::BITS as usize - shift);
            }
            let raw = packed & FLORA_GROUND_OFFSET_MASK;
            let decoded = ((raw << (32 - FLORA_GROUND_OFFSET_BITS)) as i32)
                >> (32 - FLORA_GROUND_OFFSET_BITS);
            assert_eq!(decoded, i32::from(expected).clamp(-4_096, 4_095));
        }
    }

    #[test]
    fn flower_crop_instance_carries_rows_and_regional_color_band_alignment() {
        let mut descriptor = flora_test_descriptor();
        descriptor.archetype = vearth_gen::flora::FloraArchetype::FlowerCrop;
        let unit = flora_test_unit(&descriptor, 0, FloraLod::Middle, 70.0);
        let instance = make_flora_instance(
            &unit,
            FloraLodAssignment {
                lod: FloraLod::Middle,
                fade: 1.0,
            },
            DVec3::ZERO,
        );
        assert_eq!(
            instance.crop_rows,
            vearth_gen::flora::flora_row_gpu_data(
                unit.cell,
                descriptor.archetype,
                descriptor.row_heading_rad,
                descriptor.field_seed,
            )
        );
        assert_eq!(
            f32::from_bits(instance.crop_rows[0]),
            vearth_gen::flora::flower_row_spacing_m(descriptor.field_seed)
        );
        let packed_band = instance.crop_rows[2];
        let encoded_spacing_m = (packed_band & 0xffff) as f32 * 0.01;
        assert!(
            (encoded_spacing_m - vearth_gen::flora::flower_band_spacing_m(descriptor.field_seed))
                .abs()
                <= 0.005
        );
    }

    #[test]
    fn managed_instances_carry_coherent_row_and_along_slot_alignment() {
        use vearth_gen::flora::{
            FloraArchetype, managed_along_spacing_m, managed_row_cell_phases, managed_row_spacing_m,
        };

        for archetype in [FloraArchetype::Orchard, FloraArchetype::Vineyard] {
            let mut descriptor = flora_test_descriptor();
            descriptor.archetype = archetype;
            let unit = flora_test_unit(&descriptor, 0, FloraLod::Close, 20.0);
            let instance = make_flora_instance(
                &unit,
                FloraLodAssignment {
                    lod: FloraLod::Close,
                    fade: 1.0,
                },
                DVec3::ZERO,
            );
            let phases = managed_row_cell_phases(
                unit.cell,
                archetype,
                descriptor.row_heading_rad,
                descriptor.field_seed,
            )
            .unwrap();
            assert_eq!(
                f32::from_bits(instance.crop_rows[0]),
                managed_row_spacing_m(archetype, descriptor.field_seed).unwrap()
            );
            assert_eq!(f32::from_bits(instance.crop_rows[1]), phases[0]);
            let packed_along = instance.crop_rows[2];
            assert!(
                ((packed_along & 0xffff) as f32 * 0.01
                    - managed_along_spacing_m(archetype, descriptor.field_seed).unwrap())
                .abs()
                    <= 0.005
            );
            let encoded_phase = (packed_along >> 16) as f32 / 65_536.0;
            let phase_error = (encoded_phase - phases[1])
                .abs()
                .min(1.0 - (encoded_phase - phases[1]).abs());
            assert!(phase_error <= 1.0 / 65_536.0);
        }
    }

    #[test]
    fn ordinary_shader_does_not_reference_landmark_work() {
        let source = include_str!("shader.wgsl");
        let ordinary = source
            .split_once("fn surface_vertex")
            .unwrap()
            .1
            .split_once("fn landmark_vertex")
            .unwrap()
            .0;
        assert!(!ordinary.contains("landmark_model"));
        assert!(!ordinary.contains("is_landmark"));
        assert!(source.contains("fn vs_landmark"));
        assert!(source.contains("fn vs_packed_landmark"));
    }

    #[test]
    fn surface_colors_use_a_discrete_srgb_lookup_without_power_operations() {
        let source = include_str!("shader.wgsl");
        assert!(source.contains("const SRGB_TO_LINEAR: array<f32, 256>"));
        let lookup = source
            .split_once("fn srgb_to_linear_u8")
            .unwrap()
            .1
            .split_once("fn surface_vertex")
            .unwrap()
            .0;
        assert!(!lookup.contains("pow("));
        assert!(source.contains("@location(2) rgba: vec4<u32>"));
    }

    #[test]
    fn terrain_indices_use_u16_only_when_lossless_and_write_aligned() {
        let packed = pack_indices_u16(&[0, 1, 65_535, 2]).unwrap();
        assert_eq!(packed, [0, 1, 65_535, 2]);
        assert!(pack_indices_u16(&[0, 1, 65_536, 2]).is_none());
        assert!(pack_indices_u16(&[0, 1, 2]).is_none());
        assert_eq!(bytemuck::cast_slice::<_, u8>(&packed).len() % 4, 0);
    }

    #[test]
    fn tree_surface_lods_preserve_normals_and_fit_compact_indices() {
        for profile in vearth_gen::vegetation::TREE_PROFILES {
            let built = build_tree_asset(profile.id);
            assert!(
                built
                    .vertices
                    .iter()
                    .all(|v| vearth_core::mesh::decode_surface_normal(v.face_ao).is_some())
            );
            let BuiltTreeIndices::U16(indices) = built.indices else {
                panic!("bounded tree asset");
            };
            assert!(
                indices
                    .iter()
                    .all(|i| usize::from(*i) < built.vertices.len())
            );
            assert_eq!(built.lod_indices[0].start, 0);
            assert_eq!(built.lod_indices[0].end, built.lod_indices[1].start);
            assert_eq!(built.lod_indices[1].end, built.lod_indices[2].start);
            assert_eq!(built.lod_indices[2].end as usize, indices.len());
            for (range, budget) in built.lod_indices.iter().zip([3000, 1000, 300]) {
                assert!(!range.is_empty() && range.len() / 3 <= budget);
            }
        }
        assert_eq!(tree_lod_assignments(240.0).0[0].lod, 0);
        assert_eq!(tree_lod_assignments(100.0).0[0].lod, 1);
        assert_eq!(tree_lod_assignments(20.0).0[0].lod, 2);
    }

    #[test]
    fn geometric_tree_lod_masks_preserve_exactly_one_representation_through_both_fades() {
        let keep = |alpha: f32, noise: f32| {
            if alpha >= 0.0 {
                noise < alpha
            } else {
                noise >= 1.0 + alpha
            }
        };
        for pixels in (0..=440).map(|n| f64::from(n) * 0.5) {
            let (assignments, count) = tree_lod_assignments(pixels);
            assert!((1..=2).contains(&count));
            if count == 2 {
                assert_eq!(assignments[1].lod, assignments[0].lod + 1);
            }
            for sample in 0..128 {
                let noise = sample as f32 / 128.0;
                assert_eq!(
                    assignments[..count]
                        .iter()
                        .filter(|a| keep(a.alpha, noise))
                        .count(),
                    1,
                    "LOD coverage failed at {pixels}px, noise {noise}"
                );
                for near_blend in [0.0, 0.25, 0.5, 1.0] {
                    let lod_noise = ((sample * 53 + 17) % 128) as f32 / 128.0;
                    let streamed = usize::from(noise >= near_blend);
                    let instanced = assignments[..count]
                        .iter()
                        .filter(|a| noise < near_blend && keep(a.alpha, lod_noise))
                        .count();
                    assert_eq!(
                        streamed + instanced,
                        1,
                        "nested tree transitions opened a hole"
                    );
                }
            }
        }
        let weights = |pixels| {
            let (assignments, count) = tree_lod_assignments(pixels);
            let mut result = [0.0; 3];
            for a in &assignments[..count] {
                result[a.lod] = a.alpha.abs();
            }
            result
        };
        for boundary in [50.0, 57.5, 65.0, 185.0, 207.5, 230.0] {
            let before = weights(boundary - 0.001);
            let after = weights(boundary + 0.001);
            assert!(
                before
                    .into_iter()
                    .zip(after)
                    .all(|(a, b)| (a - b).abs() < 0.001)
            );
        }
    }

    #[test]
    fn night_light_admission_retains_terminator_cells_and_honors_global_switches() {
        let lighting = Lighting {
            direction_ecef: DVec3::X,
            moon_direction_ecef: -DVec3::X,
            moon_illumination: 1.0,
            utc_seconds: 0.0,
        };
        let earth_radius = 6_378_137.0;
        let at_solar_sine =
            |sine: f64| DVec3::new(sine, (1.0 - sine * sine).sqrt(), 0.0) * earth_radius;
        assert!(!night_light_cell_can_contribute(
            false,
            lighting,
            -DVec3::X * earth_radius,
            100.0,
        ));
        assert!(!night_light_cell_can_contribute(
            true,
            lighting,
            DVec3::X * earth_radius,
            100.0,
        ));
        assert!(night_light_cell_can_contribute(
            true,
            lighting,
            -DVec3::X * earth_radius,
            100.0,
        ));
        assert!(night_light_cell_can_contribute(
            true,
            lighting,
            at_solar_sine(0.07),
            100.0,
        ));
        assert!(!night_light_cell_can_contribute(
            true,
            lighting,
            at_solar_sine(0.10),
            100.0,
        ));
        assert!(night_light_cell_can_contribute(
            true,
            lighting,
            at_solar_sine(0.10),
            300_000.0,
        ));
    }

    #[test]
    fn every_rejected_light_sphere_is_fully_dark_in_the_shader() {
        let lighting = Lighting {
            direction_ecef: DVec3::new(0.7, -0.4, 0.3).normalize(),
            moon_direction_ecef: -DVec3::X,
            moon_illumination: 1.0,
            utc_seconds: 0.0,
        };
        let mut rejected = 0;
        for latitude in -8..=8 {
            for longitude in 0..36 {
                let center = vearth_core::ellipsoid::geodetic_to_ecef(
                    (latitude as f64 * 10.0).to_radians(),
                    (longitude as f64 * 10.0).to_radians(),
                    1000.0,
                );
                for radius in [0.0, 100.0, 10_000.0, 300_000.0, 2_000_000.0] {
                    if night_light_cell_can_contribute(true, lighting, center, radius) {
                        continue;
                    }
                    rejected += 1;
                    // Probe a dense sphere, including distant cells spanning
                    // different solar elevations than the camera locality.
                    for z in -8..=8 {
                        for azimuth in 0..24 {
                            let polar = z as f64 / 8.0;
                            let angle = azimuth as f64 * std::f64::consts::TAU / 24.0;
                            let horizontal = (1.0 - polar * polar).sqrt();
                            let position = center
                                + DVec3::new(
                                    horizontal * angle.cos(),
                                    horizontal * angle.sin(),
                                    polar,
                                ) * radius;
                            assert!(position.normalize().dot(lighting.direction_ecef) >= 0.07);
                        }
                    }
                }
            }
        }
        assert!(rejected > 1000);
    }

    #[test]
    fn tree_cell_readiness_early_out_preserves_exact_transition_and_asset_updates() {
        use vearth_platform::time::Duration;
        let instance = |origin, profile| TreeInstanceGpu {
            profile,
            basis: DMat3::IDENTITY,
            origin,
            height_m: 12.0,
            color_scale: 1.0,
            rnd: 0.25,
        };
        let camera = DVec3::new(6_378_137.125, -98_100.0, 15_900.25);
        for distance in [0.0, 280.0, 320.0, 359.999, 360.0, 360.001, 9000.0] {
            let trees = [
                instance(camera + DVec3::Y * 12.0, TreeProfileId::EnglishOak),
                instance(camera + DVec3::X * distance, TreeProfileId::NorwaySpruce),
                instance(camera + DVec3::Z * 24.0, TreeProfileId::EnglishOak),
            ];
            for spruce_age in [
                None,
                Some(Duration::ZERO),
                Some(Duration::from_millis(37)),
                Some(Duration::from_millis(120)),
                Some(Duration::from_secs(1)),
            ] {
                let age = |profile| {
                    if profile == TreeProfileId::NorwaySpruce {
                        spruce_age
                    } else {
                        Some(Duration::from_secs(1))
                    }
                };
                let farthest = trees
                    .iter()
                    .map(|tree| tree.origin.distance_squared(camera))
                    .fold(0.0_f64, f64::max)
                    .sqrt();
                let expected =
                    ready_tree_cell_blend(farthest, trees.iter().map(|tree| age(tree.profile)));
                let mut lookups = 0;
                let actual = tree_cell_readiness_blend(&trees, camera, |profile| {
                    lookups += 1;
                    age(profile)
                });
                assert_eq!(actual.to_bits(), expected.to_bits());
                if distance >= NEAR_TREE_FADE_OUTER_M {
                    assert_eq!(
                        lookups, 0,
                        "out-of-range cells must not inspect asset readiness"
                    );
                }
            }
        }
        assert_eq!(
            tree_cell_readiness_blend(&[], camera, |_| panic!("empty cell has no asset")),
            0.0
        );
    }

    #[test]
    fn tree_readiness_waits_for_every_profile_then_fades_without_per_tree_state() {
        use vearth_platform::time::Duration;
        let old = Some(Duration::from_secs(1));
        assert_eq!(ready_tree_cell_blend(0.0, []), 0.0);
        assert_eq!(ready_tree_cell_blend(0.0, [old, None]), 0.0);
        assert_eq!(ready_tree_cell_blend(0.0, [old, Some(Duration::ZERO)]), 0.0);
        let mut previous = 0.0;
        for ms in 0..=240 {
            let blend = ready_tree_cell_blend(320.0, [old, Some(Duration::from_millis(ms))]);
            assert!(blend >= previous && blend <= 0.5);
            previous = blend;
        }
        assert_eq!(previous, near_tree_blend(320.0));
        assert!(
            (ready_tree_cell_blend(0.0, [old, Some(Duration::from_millis(120))]) - 0.5).abs()
                < 1e-6
        );
        assert_eq!(ready_tree_cell_blend(360.0, [old]), 0.0);
        for age_ms in [0, 1, 37, 120, 239, 240, 500] {
            let age = Duration::from_millis(age_ms);
            let delay = TREE_READINESS_FADE.saturating_sub(age);
            assert_eq!(
                tree_readiness_blend(age + delay),
                1.0,
                "offline settling must finish the fade before any measured frame"
            );
            assert!(delay <= TREE_READINESS_FADE);
            assert_eq!(delay.is_zero(), age >= TREE_READINESS_FADE);
        }
    }

    #[test]
    fn tree_instance_metric_counts_physical_trees_through_lod_blends_and_admission() {
        let cell = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 19,
            i: 31,
            j: 31,
        };
        for pixels in [20.0, 50.1, 57.5, 64.9, 100.0, 185.1, 207.5, 229.9, 240.0] {
            let (_, submissions) = tree_lod_assignments(pixels);
            let ids = std::iter::repeat_n((cell, 7), submissions).collect::<Vec<_>>();
            assert_eq!(distinct_tree_instance_count(ids.iter().copied()), 1);
            assert_eq!(
                ids.len(),
                if (50.0..65.0).contains(&pixels) || (185.0..230.0).contains(&pixels) {
                    2
                } else {
                    1
                },
                "the upload budget must still count both transition representations"
            );
        }
        let other_cell = CellId { i: 32, ..cell };
        let ids = [(cell, 0), (cell, 0), (cell, 1), (other_cell, 0)];
        assert_eq!(distinct_tree_instance_count(ids), 3);
        let admitted = admit_tree_cells(ids.iter().map(|(cell, _)| *cell), 3);
        assert_eq!(admitted, HashSet::from([cell]));
        let submissions: Vec<_> = ids
            .into_iter()
            .filter(|(cell, _)| admitted.contains(cell))
            .collect();
        assert_eq!(submissions.len(), 3);
        assert_eq!(distinct_tree_instance_count(submissions), 2);
        assert_eq!(distinct_tree_instance_count([]), 0);
    }

    #[test]
    fn tree_admission_counts_both_lod_draws_and_never_partially_hides_a_cell() {
        let cell = |i| CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 19,
            i,
            j: 31,
        };
        let [a, b, c] = [cell(31), cell(32), cell(33)];
        // Two transitioning trees require four uniform/draw instances, even
        // though they are only two physical objects in the first cell.
        let draws = [a, a, a, a, b, b, c];
        let accepted = admit_tree_cells(draws.into_iter(), 5);
        assert_eq!(accepted, HashSet::from([a, c]));
        assert_eq!(
            draws.iter().filter(|cell| accepted.contains(cell)).count(),
            5
        );
        for capacity in 0..=draws.len() {
            let accepted = admit_tree_cells(draws.into_iter(), capacity);
            assert!(draws.iter().filter(|cell| accepted.contains(cell)).count() <= capacity);
            let fallback_blends: HashMap<_, _> = [a, b, c]
                .into_iter()
                .filter(|cell| accepted.contains(cell))
                .map(|cell| (cell, 0.6_f32))
                .collect();
            for cell in [a, b, c] {
                if !accepted.contains(&cell) {
                    assert_eq!(fallback_blends.get(&cell).copied().unwrap_or_default(), 0.0);
                }
            }
        }
    }

    #[test]
    fn tree_batch_key_groups_species_inside_coarse_depth_bands() {
        let oak_near = tree_batch_key(TreeProfileId::EnglishOak, 39.0_f64.powi(2));
        let oak_same_band = tree_batch_key(TreeProfileId::EnglishOak, 1.0);
        let oak_next_band = tree_batch_key(TreeProfileId::EnglishOak, 40.0_f64.powi(2));
        let beech_near = tree_batch_key(TreeProfileId::EuropeanBeech, 1.0);
        assert_eq!(oak_near, oak_same_band);
        assert_ne!(oak_near, oak_next_band);
        assert_ne!(oak_near, beech_near);
        assert!(
            oak_near < oak_next_band,
            "batch order must remain near-to-far"
        );
    }

    #[test]
    fn tree_batching_requires_enough_instances_and_a_meaningful_draw_reduction() {
        assert!(!should_batch_tree_instances(
            TREE_INSTANCE_BATCH_THRESHOLD - 1,
            1
        ));
        assert!(!should_batch_tree_instances(16, 13));
        assert!(should_batch_tree_instances(16, 12));
        assert!(should_batch_tree_instances(2_048, 64));
    }

    #[test]
    fn near_tree_blend_is_smooth_monotonic_and_bounded() {
        assert_eq!(near_tree_blend(NEAR_TREE_FADE_OUTER_M + 1.0), 0.0);
        assert_eq!(near_tree_blend(NEAR_TREE_FADE_OUTER_M), 0.0);
        assert_eq!(near_tree_blend(NEAR_TREE_FADE_INNER_M), 1.0);
        assert_eq!(near_tree_blend(NEAR_TREE_FADE_INNER_M - 1.0), 1.0);
        let outer_half = near_tree_blend(340.0);
        let midpoint = near_tree_blend(320.0);
        let inner_half = near_tree_blend(300.0);
        assert!(0.0 < outer_half && outer_half < midpoint);
        assert!((midpoint - 0.5).abs() < f32::EPSILON);
        assert!(midpoint < inner_half && inner_half < 1.0);
    }

    #[test]
    fn tree_shader_uses_compact_record_and_precomputed_axes() {
        let source = include_str!("shader.wgsl");
        assert!(source.contains("struct TreeU"));
        assert!(source.contains("let t = trees[tree_index]"));
        assert!(source.contains("n = t.bx.xyz"));
        assert!(source.contains("n = t.by.xyz"));
        assert!(source.contains("n = t.bz.xyz"));
        assert!(source.contains("out.sample_pitch_m = length(t.model[0].xyz) * t.fade.w"));
        assert!(source.contains("out.color = srgb_to_linear_u8(rgba.rgb) * t.fade.z"));
        assert!(source.contains("n = surface_normal(face_ao, t.model, n)"));
        assert!(source.contains("pixel_noise >= near_blend"));
        assert!(source.contains("pixel_noise < near_blend"));
        assert!(source.contains("out.tree_lod_alpha = t.bx.w"));
        assert!(source.contains("lod_noise >= 1.0 + alpha"));
        assert!(source.contains("lod_noise < alpha"));
        assert!(source.contains("ao = mix(0.28, 1.0, in.ao)"));
        assert!(!source.contains("normalize(t.model"));
    }

    #[test]
    fn arena_pages_release_capacity_without_moving_live_identifiers() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Page {
            id: usize,
            dropped: Arc<AtomicUsize>,
        }
        impl Drop for Page {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let mut pages = ArenaPages::default();
        let a = pages.insert(
            Page {
                id: 10,
                dropped: dropped.clone(),
            },
            100,
        );
        let b = pages.insert(
            Page {
                id: 20,
                dropped: dropped.clone(),
            },
            200,
        );
        let c = pages.insert(
            Page {
                id: 30,
                dropped: dropped.clone(),
            },
            300,
        );
        assert_eq!(pages.capacity_bytes, 600);
        drop(pages.remove(b));
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert_eq!(pages.len(), 2);
        assert_eq!(pages.capacity_bytes, 400);
        assert_eq!((pages[a].id, pages[c].id), (10, 30));
        assert!(pages.remove(b).is_none());
        // Repeated travel reuses empty slots without growing the index table
        // or changing either surviving allocation's page identifier.
        for id in 100..1100 {
            let replacement = pages.insert(
                Page {
                    id,
                    dropped: dropped.clone(),
                },
                500,
            );
            assert_eq!(replacement, b);
            assert_eq!(pages.slots.len(), 3);
            assert_eq!(pages.capacity_bytes, 900);
            assert_eq!((pages[a].id, pages[c].id), (10, 30));
            drop(pages.remove(replacement));
        }
        drop(pages.remove(a));
        drop(pages.remove(c));
        assert_eq!(pages.len(), 0);
        assert_eq!(pages.capacity_bytes, 0);
        assert_eq!(dropped.load(Ordering::Relaxed), 1003);
    }

    #[test]
    fn arena_reclamation_waits_for_all_aligned_allocations() {
        let mut allocator = RangeAllocator::new(256);
        assert!(allocator.is_empty());
        let a = allocator.allocate(13, 12).unwrap();
        let b = allocator.allocate(9, 20).unwrap();
        let c = allocator.allocate(7, 4).unwrap();
        assert!(!allocator.is_empty());
        allocator.free(b, 9);
        allocator.free(a, 13);
        assert!(!allocator.is_empty());
        allocator.free(c, 7);
        assert!(allocator.is_empty());
        assert_eq!(allocator.allocate(256, 4), Some(0));
        assert!(!allocator.is_empty());
        allocator.free(0, 256);
        assert!(allocator.is_empty());
    }

    #[test]
    fn arena_gpu_reclamation_preserves_live_ranges_and_encoded_commands() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("arena lifetime GPU test skipped: no adapter");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("arena lifetime fixture"),
            ..Default::default()
        }))
        .expect("arena test device");
        let make_buffer = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("small test arena page"),
                size: 64,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let make_page = || MeshArenaPage {
            vertex: make_buffer(),
            index: make_buffer(),
            vertices: RangeAllocator::new(64),
            indices: RangeAllocator::new(64),
        };
        let mut arena = MeshArena::new("test", 12);
        arena.pages.insert(make_page(), 128);
        arena.pages.insert(make_page(), 128);
        let a = arena.try_allocate(48, 16, 4).unwrap();
        let b = arena.try_allocate(48, 16, 4).unwrap();
        assert_ne!(a.page, b.page);
        // Failed paired allocation must roll back the vertex range before
        // deciding whether an existing page is empty.
        assert!(arena.try_allocate(12, 52, 4).is_none());
        assert_eq!(
            arena.pages[a.page].vertices.free,
            vec![FreeRange {
                offset: 48,
                size: 16
            }]
        );
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arena lifetime readback"),
            size: 144,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        queue.write_buffer(&arena.pages[a.page].vertex, a.vertex_offset, &[11; 48]);
        queue.write_buffer(&arena.pages[b.page].vertex, b.vertex_offset, &[22; 48]);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &arena.pages[a.page].vertex,
            a.vertex_offset,
            &readback,
            0,
            48,
        );
        assert!(arena.free(a));
        assert_eq!(arena.pages.capacity_bytes, 128);
        assert_eq!(arena.pages.len(), 1);
        assert_eq!(arena.pages.insert(make_page(), 128), a.page);
        let replacement = arena.try_allocate(48, 16, 4).unwrap();
        assert_eq!(replacement.page, a.page);
        queue.write_buffer(
            &arena.pages[replacement.page].vertex,
            replacement.vertex_offset,
            &[33; 48],
        );
        encoder.copy_buffer_to_buffer(
            &arena.pages[b.page].vertex,
            b.vertex_offset,
            &readback,
            48,
            48,
        );
        encoder.copy_buffer_to_buffer(
            &arena.pages[replacement.page].vertex,
            replacement.vertex_offset,
            &readback,
            96,
            48,
        );
        assert!(arena.free(b));
        assert!(arena.free(replacement));
        assert_eq!(arena.pages.len(), 0);
        assert_eq!(arena.pages.capacity_bytes, 0);
        // All owning pages have gone before submit. Encoded buffer references
        // must still address their original data, including the reused slot.
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                tx.send(result).unwrap();
            });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("arena GPU wait");
        rx.recv_timeout(vearth_platform::time::Duration::from_secs(10))
            .unwrap()
            .unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        assert_eq!(&mapped[0..48], &[11; 48]);
        assert_eq!(&mapped[48..96], &[22; 48]);
        assert_eq!(&mapped[96..144], &[33; 48]);
        drop(mapped);
        readback.unmap();

        let mut lights = VertexArena::new("test lights", 12);
        lights.pages.insert(
            VertexArenaPage {
                buffer: make_buffer(),
                vertices: RangeAllocator::new(64),
            },
            64,
        );
        let first = lights.try_allocate(12).unwrap();
        let second = lights.try_allocate(24).unwrap();
        assert!(!lights.free(first));
        assert_eq!(lights.pages.capacity_bytes, 64);
        assert!(lights.free(second));
        assert_eq!(lights.pages.len(), 0);
        assert_eq!(lights.pages.capacity_bytes, 0);
    }

    #[test]
    fn arena_range_allocator_aligns_reuses_and_coalesces() {
        let mut allocator = RangeAllocator::new(256);
        let a = allocator.allocate(20, 20).unwrap();
        let b = allocator.allocate(24, 12).unwrap();
        let c = allocator.allocate(40, 20).unwrap();
        assert_eq!(a % 20, 0);
        assert_eq!(b % 12, 0);
        assert_eq!(c % 20, 0);
        allocator.free(b, 24);
        assert_eq!(allocator.allocate(12, 12), Some(b));
        allocator.free(a, 20);
        allocator.free(b, 12);
        allocator.free(c, 40);
        // Freeing every live allocation restores a single full page range.
        assert_eq!(
            allocator.free,
            vec![FreeRange {
                offset: 0,
                size: 256
            }]
        );
    }

    #[test]
    fn arena_range_allocator_matches_first_fit_reference_under_fragmentation() {
        fn reference_allocate(free: &mut Vec<FreeRange>, size: u64, alignment: u64) -> Option<u64> {
            let size = align_up(size, 4);
            for index in 0..free.len() {
                let range = free[index];
                let offset = align_up(range.offset, alignment);
                let end = offset.checked_add(size)?;
                if end > range.offset + range.size {
                    continue;
                }
                free.remove(index);
                if offset > range.offset {
                    free.insert(
                        index,
                        FreeRange {
                            offset: range.offset,
                            size: offset - range.offset,
                        },
                    );
                }
                let suffix = range.offset + range.size - end;
                if suffix > 0 {
                    free.push(FreeRange {
                        offset: end,
                        size: suffix,
                    });
                }
                free.sort_unstable_by_key(|range| range.offset);
                return Some(offset);
            }
            None
        }
        fn reference_free(free: &mut Vec<FreeRange>, offset: u64, size: u64) {
            free.push(FreeRange {
                offset,
                size: align_up(size, 4),
            });
            free.sort_unstable_by_key(|range| range.offset);
            let mut merged: Vec<FreeRange> = Vec::new();
            for range in free.drain(..) {
                if let Some(last) = merged.last_mut()
                    && last.offset + last.size == range.offset
                {
                    last.size += range.size;
                } else {
                    merged.push(range);
                }
            }
            *free = merged;
        }
        for capacity in [4096, 65536] {
            let mut allocator = RangeAllocator::new(capacity);
            let mut reference = allocator.free.clone();
            let mut live = Vec::new();
            let mut random = 0x10_ba51_u64;
            for _ in 0..20000 {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                if random % 3 == 0 && !live.is_empty() {
                    let (offset, size) = live.swap_remove((random as usize >> 8) % live.len());
                    allocator.free(offset, size);
                    reference_free(&mut reference, offset, size);
                } else {
                    let alignment = [2, 4, 12, 20, 32][(random as usize >> 12) % 5];
                    let size = 1 + (random >> 24) % 1024;
                    let actual = allocator.allocate(size, alignment);
                    assert_eq!(actual, reference_allocate(&mut reference, size, alignment));
                    if let Some(offset) = actual {
                        live.push((offset, size));
                    }
                }
                assert_eq!(allocator.free, reference);
            }
            for (offset, size) in live {
                allocator.free(offset, size);
                reference_free(&mut reference, offset, size);
                assert_eq!(allocator.free, reference);
            }
            assert_eq!(
                allocator.free,
                vec![FreeRange {
                    offset: 0,
                    size: capacity
                }]
            );
        }
    }

    #[test]
    fn indirect_batching_requires_execution_and_first_instance_support() {
        let feature = wgpu::Features::INDIRECT_FIRST_INSTANCE;
        assert!(
            renderer_features(feature, wgpu::DownlevelFlags::INDIRECT_EXECUTION).contains(feature)
        );
        assert!(renderer_features(feature, wgpu::DownlevelFlags::empty()).is_empty());
    }

    #[test]
    fn ordinary_terrain_record_is_half_the_previous_shared_stride() {
        assert_eq!(std::mem::size_of::<TerrainU>() as u64, 128);
    }

    #[test]
    fn landmark_delta_maps_model_coordinates_between_enu_frames() {
        let landmark = vearth_gen::landmarks::LANDMARKS
            .iter()
            .find(|landmark| landmark.name == "eiffel-tower")
            .unwrap();
        let value = vearth_gen::landmarks::CalibrationOverride {
            name: landmark.name,
            east_m: 7.5,
            north_m: -4.0,
            up_m: 2.25,
            heading_deg: landmark.heading_deg + 23.0,
        };
        let resolved = vearth_gen::landmarks::resolve_calibration(value);
        let source_lat = landmark.lat_deg.to_radians();
        let source_lon = landmark.lon_deg.to_radians();
        let target_lat = resolved.lat_deg.to_radians();
        let target_lon = resolved.lon_deg.to_radians();
        let (source_basis, _) =
            landmark_model_basis(source_lat, source_lon, landmark.heading_deg.to_radians());
        let (target_basis, target_up) =
            landmark_model_basis(target_lat, target_lon, resolved.heading_deg.to_radians());
        let source_origin = vearth_core::ellipsoid::geodetic_to_ecef(source_lat, source_lon, 0.0);
        let target_origin = vearth_core::ellipsoid::geodetic_to_ecef(target_lat, target_lon, 0.0)
            + target_up * resolved.base_offset_m;
        let model_point = DVec3::new(12.0, 31.0, -18.0);
        let actual =
            landmark_delta_ecef(value).transform_point3(source_origin + source_basis * model_point);
        let expected = target_origin + target_basis * model_point;
        assert!(
            actual.distance(expected) < 1.0e-6,
            "{actual:?} != {expected:?}"
        );
    }

    #[test]
    fn flora_shader_rejects_only_whole_absent_primitives_before_expensive_vertex_work() {
        let shader = include_str!("flora.wgsl");
        let start = shader.find("fn vs_flora(").unwrap();
        let end = shader[start..].find("fn pixel_hash(").unwrap() + start;
        let vertex = &shader[start..end];
        let padding_rejection = vertex.find("if (glyph >= f.state.z)").unwrap();
        let glyph_rejection = vertex.find("if (!exists)").unwrap();
        let primitive_rejection = vertex.find("if (!primitive_exists)").unwrap();
        assert!(glyph_rejection < vertex.find("let root_y_m = ground_height").unwrap());
        assert!(padding_rejection < glyph_rejection);
        assert!(primitive_rejection < vertex.find("var shape = box_vertex").unwrap());
        assert!(primitive_rejection < vertex.find("out.color = archetype_color").unwrap());
        assert_eq!(
            vertex
                .matches("return absent_flora(f.params.z, f.params.w, archetype);")
                .count(),
            3
        );
        let existence = &vertex[vertex.find("let exists =").unwrap()..glyph_rejection];
        assert!(
            !existence.contains("primitive_vertex") && !existence.contains("box_corner_vertex")
        );
        let absent = &shader[shader.find("fn absent_flora(").unwrap()..start];
        assert!(absent.contains("out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0)"));
        for field in [
            "color",
            "normal",
            "world_pos",
            "terrain_fade",
            "plant_fade",
            "archetype",
        ] {
            assert!(
                absent.contains(&format!("out.{field} =")),
                "uninitialized {field}"
            );
        }
        assert!(absent.contains("out.terrain_fade = terrain_fade"));
        assert!(absent.contains("out.plant_fade = plant_fade"));
    }

    #[test]
    fn material_atlas_endpoints_preserve_gradients_and_terrain_reuses_its_selector() {
        let shader = include_str!("shader.wgsl");
        let varied_start = shader.find("fn varied_material(").unwrap();
        let varied_end = shader.find("fn sample_material(").unwrap();
        let varied = &shader[varied_start..varied_end];
        let low = varied.find("if (blend <= 0.0)").unwrap();
        let high = varied.find("if (blend >= 1.0)").unwrap();
        let interior = varied.find("let a =").unwrap();
        assert!(varied.contains("smoothstep(0.15, 0.85, fract(selector))"));
        assert!(varied[low..high].contains(
            "return textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index), i32(layer), dx, dy)"
        ));
        assert!(varied[high..interior].contains(
            "return textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index + 1u), i32(layer), dx, dy)"
        ));
        assert_eq!(varied[interior..].matches("textureSampleGrad(").count(), 2);
        assert!(varied[interior..].contains("return mix(a, b, blend)"));
        assert!(!varied.contains("textureSample("));

        let wrapper_start = shader.find("fn sample_material_grad(").unwrap();
        let selected_start = shader.find("fn sample_material_selected_grad(").unwrap();
        let selected_end = shader.find("struct VehicleMaterial").unwrap();
        let wrapper = &shader[wrapper_start..selected_start];
        assert!(
            wrapper.find("if (detail <= 0.0)").unwrap()
                < wrapper.find("material_selector(position_m)").unwrap()
        );
        assert!(!shader[selected_start..selected_end].contains("material_selector("));
        let terrain = include_str!("terrain_material.wgsl");
        assert!(terrain.contains("fn terrain_surface_material("));
        assert!(
            terrain.contains("textureSampleLevel(rock_struct_tex, atlas_samp,")
                || terrain.contains("textureSampleLevel(rock_struct_tex, samp,")
                || terrain.contains("textureSampleGrad(rock_struct_tex, atlas_samp,")
                || terrain.contains("textureSampleGrad(rock_struct_tex, samp,")
        );
        assert!(
            terrain.contains("textureSampleLevel(landscape_noise_tex, smooth_samp,")
                || terrain.contains("textureSampleGrad(landscape_noise_tex, smooth_samp,")
                || terrain.contains("textureSampleGrad(landscape_noise_tex, atlas_samp,")
        );
        assert!(!terrain.contains("textureSample("));
    }

    #[test]
    fn checked_in_shaders_parse_and_validate_without_a_gpu() {
        let world = world_shader_source();
        let flora = flora_shader_source();
        let ribbons = flora_shader_source_with_ribbons(true);
        let atmosphere = atmosphere_shader_source();
        let water_surface = water_surface_shader_source();
        let waterfall = waterfall_shader_source();
        let water_planar = water_planar_shader_source();
        let volumetric_light = volumetric_light_shader_source();
        let terrain_baked = crate::terrain_atlas::terrain_baked_shader_source();
        let terrain_bake = crate::terrain_atlas::terrain_bake_shader_source(&world);
        for (name, source) in [
            ("world", world.as_str()),
            ("terrain baked", terrain_baked.as_str()),
            ("terrain bake", terrain_bake.as_str()),
            ("procedural flora", flora.as_str()),
            ("crop ribbons", ribbons.as_str()),
            ("Sun shadow depth", include_str!("shadow.wgsl")),
            ("night lights", include_str!("night_lights.wgsl")),
            ("aurora curtains", include_str!("aurora.wgsl")),
            ("atmosphere", atmosphere.as_str()),
            ("stars", include_str!("stars.wgsl")),
            ("vehicle exhaust", include_str!("vehicle_effects.wgsl")),
            ("tone map", include_str!("tonemap.wgsl")),
            ("hdr bloom", include_str!("bloom.wgsl")),
            ("gtao", include_str!("gtao.wgsl")),
            ("volumetric light", volumetric_light.as_str()),
            ("taa resolve", include_str!("taa.wgsl")),
            ("ambient micro-life", include_str!("ambient_life.wgsl")),
            ("water surface", water_surface.as_str()),
            ("waterfall", waterfall.as_str()),
            ("water hiz", include_str!("water_hiz.wgsl")),
            ("water depth copy", WATER_DEPTH_COPY_WGSL),
            ("water planar", water_planar.as_str()),
        ] {
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| {
                panic!(
                    "{name} WGSL did not parse:\n{}",
                    error.emit_to_string(source)
                )
            });
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name} WGSL did not validate: {error}"));
        }
    }

    #[test]
    fn planar_chunk_classification_enforces_height_distance_size_and_opaque_bounds() {
        // Below water or flat ground-hugging road/curb (< 2.0 m top): culled.
        assert_eq!(
            classify_planar_chunk(-10.0, 5.0, 200.0_f64.powi(2), 1.0),
            None
        );
        assert_eq!(
            classify_planar_chunk(0.4, 1.5, 100.0_f64.powi(2), 1.0),
            None
        );
        // Low urban chunk (< 180 m top): admitted <= 4600 m, culled > 4600 m.
        assert_eq!(
            classify_planar_chunk(40.0, 20.0, 1_000.0_f64.powi(2), 1.0),
            Some(true)
        );
        assert_eq!(
            classify_planar_chunk(40.0, 60.0, 4_650.0_f64.powi(2), 1.0),
            None
        );
        // Tall mountain peak (>= 180 m top): admitted up to 11 km when large enough.
        assert_eq!(
            classify_planar_chunk(600.0, 180.0, 10_500.0_f64.powi(2), 1.0),
            Some(true)
        );
        assert_eq!(
            classify_planar_chunk(600.0, 180.0, 11_100.0_f64.powi(2), 1.0),
            None
        );
        // Tiny sub-threshold chunk (bound_radius / dist < 0.011): culled.
        assert_eq!(
            classify_planar_chunk(30.0, 10.0, 1_000.0_f64.powi(2), 1.0),
            None
        );
        // Waterline-straddling or fading chunks keep the discard pipeline (`Some(false)`).
        assert_eq!(
            classify_planar_chunk(20.0, 20.0, 500.0_f64.powi(2), 1.0),
            Some(false)
        );
        assert_eq!(
            classify_planar_chunk(40.0, 20.0, 500.0_f64.powi(2), 0.75),
            Some(false)
        );
    }

    #[test]
    fn water_planar_opaque_entry_is_discard_free_and_impostor_band_is_tightened() {
        let src = water_planar_shader_source();
        let opaque_start = src
            .find("fn fs_planar_opaque(")
            .expect("fs_planar_opaque entry point present");
        let discard_start = src
            .find("fn fs_planar(")
            .expect("fs_planar entry point present");
        assert!(opaque_start < discard_start);
        assert!(
            !src[opaque_start..discard_start].contains("discard"),
            "fs_planar_opaque must remain discard-free for Early-Z / TBDR HSR"
        );
        let shade_start = src
            .find("fn planar_shade(")
            .expect("planar_shade helper present");
        assert!(
            !src[shade_start..opaque_start].contains("discard"),
            "planar_shade must remain discard-free"
        );
        assert!(
            !src.contains("card_uv"),
            "dead foliage card_uv path removed"
        );
        assert_eq!(impostor_tree_blend(3_800.0), 1.0);
        assert_eq!(impostor_tree_blend(4_600.0), 0.0);
        assert!(impostor_tree_blend(4_200.0) > 0.45 && impostor_tree_blend(4_200.0) < 0.55);
    }

    #[test]
    fn taa_halton_jitter_and_uniform_layouts_are_bounded_and_aligned() {
        assert_eq!(std::mem::size_of::<TaaUniform>(), 224);
        assert_eq!(std::mem::size_of::<AmbientLifeUniform>(), 80);
        let samples: Vec<[f64; 2]> = (0..TAA_HALTON_SAMPLES as u32)
            .map(taa_halton_jitter_px)
            .collect();
        for [jx, jy] in &samples {
            assert!((-0.5..=0.5).contains(jx), "jitter x out of bounds: {jx}");
            assert!((-0.5..=0.5).contains(jy), "jitter y out of bounds: {jy}");
        }
        // Sequence repeats cleanly every 8 frames and all 8 samples are distinct.
        assert_eq!(taa_halton_jitter_px(TAA_HALTON_SAMPLES as u32), samples[0]);
        for i in 0..samples.len() {
            for j in (i + 1)..samples.len() {
                assert_ne!(samples[i], samples[j]);
            }
        }
    }

    #[test]
    fn post_process_defaults_enable_each_independent_effect() {
        let settings = PostProcessSettings::default();
        assert!(settings.color_grading);
        assert!(settings.filmic_saturation);
        assert_eq!(
            PostProcessUniform::new(settings).flags,
            [1u32, 1u32, 0u32, 0u32]
        );
        assert_eq!(std::mem::size_of::<PostProcessUniform>(), 16);

        let disabled = PostProcessUniform::new(PostProcessSettings {
            color_grading: false,
            filmic_saturation: false,
        });
        assert_eq!(disabled.flags, [0u32; 4]);
    }

    #[test]
    fn color_grade_lut_is_complete_and_creative_not_identity() {
        let lut = build_color_grade_lut();
        assert_eq!(lut.len(), (COLOR_GRADE_LUT_SIZE.pow(3) * 4) as usize);
        assert!(lut.chunks_exact(4).all(|pixel| pixel[3] == 255));

        let middle = COLOR_GRADE_LUT_SIZE / 2;
        let offset = (((middle * COLOR_GRADE_LUT_SIZE + middle) * COLOR_GRADE_LUT_SIZE + middle)
            * 4) as usize;
        let identity = (middle as f32 / (COLOR_GRADE_LUT_SIZE - 1) as f32 * 255.0).round() as u8;
        assert_ne!(&lut[offset..offset + 3], &[identity; 3]);
    }

    #[test]
    fn tone_map_shader_covers_lut_and_perceptual_saturation() {
        let tone = include_str!("tonemap.wgsl");
        assert!(tone.contains("var grade_lut: texture_3d"));
        assert!(tone.contains("fn linear_rgb_to_oklab"));
        assert!(tone.contains("fn compress_gamut"));
        assert!(tone.contains("fn filmic_saturation"));
        assert!(tone.contains("fn apply_painterly_grade"));
        assert!(tone.contains("fn aces_rrt_and_odt_fit"));
        assert!(tone.contains("var bloom_tex: texture_2d"));
        assert!(!tone.contains("heat"));
    }

    #[test]
    fn lookdev_uniform_is_aligned_and_modulates_climate_without_crushing_exposure() {
        assert_eq!(std::mem::size_of::<LookDevUniform>(), 240);
        let noon = evaluate_lookdev(55.0, 0.0, 0.45, 0.0, 0.0, 50_000.0, 0.5);
        let golden = evaluate_lookdev(8.5, 0.0, 0.45, 0.0, 0.0, 50_000.0, 0.5);
        let overcast = evaluate_lookdev(22.0, 1.0, 0.85, 0.0, 0.0, 15_000.0, 0.5);
        let arid = evaluate_lookdev(22.0, 0.0, 0.12, 0.4, 0.0, 80_000.0, 0.5);
        let humid_fjord = evaluate_lookdev(22.0, 0.0, 0.92, 0.0, 0.0, 30_000.0, 0.5);
        let snowy = evaluate_lookdev(55.0, 0.0, 0.45, 0.0, 1.0, 50_000.0, 0.5);

        assert!((noon.sky_zenith[3] - 0.93).abs() < 1e-4);
        assert!((golden.sky_zenith[3] - 0.98).abs() < 1e-4);
        // Snow exposure dip capped at -7%; haze never crushes exposure.
        assert!((snowy.sky_zenith[3] / noon.sky_zenith[3] - 0.93).abs() < 1e-4);
        assert!((overcast.sky_zenith[3] - 0.95).abs() < 1e-4);
        // Overcast softens sun to 0.36x and keeps cloud undersides luminous.
        let clear_morning = evaluate_lookdev(22.0, 0.0, 0.45, 0.0, 0.0, 50_000.0, 0.5);
        assert!(
            (overcast.sun_color_intensity[0] / clear_morning.sun_color_intensity[0] - 0.36).abs()
                < 1e-4
        );
        assert!(
            overcast.cloud_shade[2] > 0.20,
            "overcast cloud shade must remain luminous"
        );
        // Arid deserts stay crisp with minimal valley mist; humid fjords carry mist.
        assert!(arid.fog_away[3] <= 0.00009);
        assert!(humid_fjord.fog_away[3] > arid.fog_away[3] * 3.0);
        // Arid daytime warms ground bounce and shadow toe lift without affecting humid/night scenes.
        assert!(arid.hemi_ground[0] > clear_morning.hemi_ground[0]);
        assert!(arid.hemi_ground[0] > arid.hemi_ground[2]);
        assert!(arid.grade_lift[0] > arid.grade_lift[2]);
        assert!(clear_morning.grade_lift[2] > clear_morning.grade_lift[0]);
        let arid_night = evaluate_lookdev(-20.0, 0.0, 0.12, 0.4, 0.0, 80_000.0, 0.5);
        let humid_night = evaluate_lookdev(-20.0, 0.0, 0.80, 0.0, 0.0, 80_000.0, 0.5);
        assert_eq!(arid_night.hemi_ground, humid_night.hemi_ground);
        assert_eq!(arid_night.grade_lift, humid_night.grade_lift);
    }

    #[test]
    fn world_surfaces_keep_backface_culling_while_player_surfaces_are_two_sided() {
        assert_eq!(
            surface_primitive_state(true).cull_mode,
            Some(wgpu::Face::Back)
        );
        assert_eq!(surface_primitive_state(false).cull_mode, None);
    }

    #[test]
    fn cloud_history_is_half_resolution_and_within_1080p_budget() {
        assert_eq!(cloud_target_dimensions(1920, 1080), (960, 540));
        assert_eq!(cloud_target_dimensions(1919, 1079), (960, 540));
        assert_eq!(cloud_target_dimensions(1, 1), (1, 1));
        assert_eq!(cloud_working_set_bytes(1920, 1080), 17_107_200);
        assert!(cloud_working_set_bytes(1920, 1080) <= 24 * 1024 * 1024);
    }

    #[test]
    fn cloud_lattice_matches_every_generated_voxel_before_byte_quantization() {
        for cells in [4, 5, 8, 10, 16, 20] {
            let lattice = CloudWorleyLattice::new(cells);
            for z in 0..CLOUD_SHAPE_SIZE {
                for y in 0..CLOUD_SHAPE_SIZE {
                    for x in 0..CLOUD_SHAPE_SIZE {
                        let point =
                            [x, y, z].map(|axis| (axis as f32 + 0.5) / CLOUD_SHAPE_SIZE as f32);
                        assert_eq!(
                            lattice.sample(point).to_bits(),
                            cloud_worley_f1_tiled(point, cells as i32).to_bits(),
                            "octave {cells}, voxel {x},{y},{z}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cloud_shape_volume_is_dense_bounded_and_padded_for_upload() {
        let pixels = build_cloud_shape_volume();
        assert_eq!(
            pixels.len(),
            (CLOUD_SHAPE_BYTES_PER_ROW * CLOUD_SHAPE_SIZE * CLOUD_SHAPE_SIZE) as usize
        );
        let mut ranges = [(u8::MAX, u8::MIN); 4];
        let slice_stride = (CLOUD_SHAPE_BYTES_PER_ROW * CLOUD_SHAPE_SIZE) as usize;
        for z in 0..CLOUD_SHAPE_SIZE as usize {
            for y in 0..CLOUD_SHAPE_SIZE as usize {
                for x in 0..CLOUD_SHAPE_SIZE as usize {
                    let offset = z * slice_stride + y * CLOUD_SHAPE_BYTES_PER_ROW as usize + x * 4;
                    for channel in 0..4 {
                        ranges[channel].0 = ranges[channel].0.min(pixels[offset + channel]);
                        ranges[channel].1 = ranges[channel].1.max(pixels[offset + channel]);
                    }
                }
            }
        }
        for (minimum, maximum) in ranges {
            assert!(maximum.saturating_sub(minimum) > 96, "{minimum}..{maximum}");
        }
    }

    #[test]
    fn cloud_shader_calibration_matches_the_generated_shape_volume() {
        let source = include_str!("cloud_common.wgsl");
        let constant = |name: &str| -> f32 {
            source
                .split(&format!("const {name}: f32 = "))
                .nth(1)
                .and_then(|rest| rest.split(';').next())
                .unwrap_or_else(|| panic!("{name}"))
                .trim()
                .parse()
                .unwrap()
        };
        let detail_mean = constant("CLOUD_DETAIL_MEAN");
        let deciles: Vec<f32> = source
            .split("const CLOUD_COVERAGE_DECILES = array<f32, 11>(")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
            .expect("coverage decile table")
            .split(',')
            .map(|value| value.trim().parse().unwrap())
            .collect();
        assert_eq!(deciles.len(), 11);
        let pixels = build_cloud_shape_volume();
        let side = CLOUD_SHAPE_SIZE as usize;
        let row = CLOUD_SHAPE_BYTES_PER_ROW as usize;
        let mut body = Vec::with_capacity(side.pow(3));
        let mut detail_sum = 0.0;
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let offset = (z * side + y) * row + x * 4;
                    let [r, g, _, a] = [0, 1, 2, 3].map(|c| f32::from(pixels[offset + c]) / 255.0);
                    // The shader's body field before height profiles.
                    body.push(r * 0.74 + g * 0.26);
                    detail_sum += a;
                }
            }
        }
        let levels = cloud_shape_mip_chain(pixels.clone());
        let cluster_level = constant("CLOUD_CLUSTER_LOD") as usize;
        let cluster_side = side >> cluster_level;
        let mut cluster: Vec<f32> = (0..cluster_side.pow(3))
            .map(|index| {
                let (x, y, z) = (
                    index % cluster_side,
                    index / cluster_side % cluster_side,
                    index / cluster_side.pow(2),
                );
                f32::from(levels[cluster_level][(z * cluster_side + y) * row + x * 4 + 2]) / 255.0
            })
            .collect();
        cluster.sort_by(f32::total_cmp);
        let cluster_median = cluster[cluster.len() / 2];
        assert!(
            (cluster_median - constant("CLOUD_CLUSTER_MEDIAN")).abs() < 0.01,
            "cluster median {cluster_median}"
        );
        let measured_detail = detail_sum / body.len() as f32;
        assert!(
            (measured_detail - detail_mean).abs() < 0.005,
            "detail mean {measured_detail} != shader {detail_mean}"
        );
        for (index, threshold) in deciles.iter().enumerate().take(10).skip(1) {
            let coverage = index as f32 / 10.0;
            let covered =
                body.iter().filter(|value| **value > *threshold).count() as f32 / body.len() as f32;
            assert!(
                (covered - coverage).abs() < 0.02,
                "threshold {threshold} covers {covered}, expected {coverage}"
            );
        }
    }

    #[test]
    fn cloud_shape_mips_filter_all_three_axes_and_preserve_constant_channels() {
        let side = CLOUD_SHAPE_SIZE as usize;
        let row = CLOUD_SHAPE_BYTES_PER_ROW as usize;
        let mut base = vec![0; row * side * side];
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let offset = (z * side + y) * row + x * 4;
                    base[offset..offset + 4].copy_from_slice(&[
                        ((x & 1) * 255) as u8,
                        ((y & 1) * 255) as u8,
                        ((z & 1) * 255) as u8,
                        64,
                    ]);
                }
            }
        }
        let levels = cloud_shape_mip_chain(base.clone());
        assert_eq!(levels[0], base);
        assert_eq!(levels.len(), CLOUD_SHAPE_MIP_LEVELS as usize);
        for (level, pixels) in levels.iter().enumerate().skip(1) {
            let side = side >> level;
            assert_eq!(pixels.len(), row * side * side);
            for z in 0..side {
                for y in 0..side {
                    for x in 0..side {
                        let offset = (z * side + y) * row + x * 4;
                        assert_eq!(&pixels[offset..offset + 4], &[128, 128, 128, 64]);
                    }
                }
            }
        }
    }

    #[test]
    fn cloud_history_handles_weather_clock_wrap_and_discontinuities() {
        assert!((wrapped_weather_delta(1.0, 65_535.0) - 2.0).abs() < f32::EPSILON);
        assert!((wrapped_weather_delta(65_535.0, 1.0) + 2.0).abs() < f32::EPSILON);

        let camera = DVec3::new(6_371_000.0, 0.0, 2_000.0);
        let mut weather = WeatherRenderState {
            weather0: [0.0; 4],
            weather1: [0.0; 4],
            wind: [0.0; 4],
            surface: [0.0; 4],
            weather2: [1.0, 0.25, 0.0, 0.0],
            weather3: [800.0, 3_200.0, 0.0, 1.0],
            weather4: [0.0; 4],
            weather5: [0.0; 4],
            weather6: [0.0; 4],
            wind_low: [0.0; 4],
            wind_mid: [0.0; 4],
            wind_upper: [0.0; 4],
        };
        let lighting = Lighting {
            direction_ecef: DVec3::X,
            moon_direction_ecef: DVec3::Y,
            moon_illumination: 0.5,
            utc_seconds: 0.0,
        };
        let previous = CloudHistoryState {
            camera_ecef: camera,
            view_proj: DMat4::IDENTITY,
            weather_time: 1.0,
            lightning_flash: 0.0,
            weather,
            lighting,
        };
        assert!(cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather.weather2[0] = 59.0;
        assert!(cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather.weather2[0] = 92.0;
        assert!(!cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather.weather2[0] = 1.0;
        assert!(!cloud_history_compatible(
            previous,
            camera + DVec3::X * 100_001.0,
            weather,
            lighting,
        ));
        weather.weather2[1] = 0.5;
        assert!(!cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather = previous.weather;
        weather.weather5[0] = 0.04;
        assert!(cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather.weather5[0] += 0.04;
        assert!(!cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather = previous.weather;
        weather.weather1[3] = 0.6;
        assert!(!cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather = previous.weather;
        weather.surface[3] = 2.0;
        assert!(!cloud_history_compatible(
            previous, camera, weather, lighting
        ));
        weather = previous.weather;
        let sunset = Lighting {
            direction_ecef: DVec3::new(0.98, 0.2, 0.0).normalize(),
            ..lighting
        };
        assert!(!cloud_history_compatible(previous, camera, weather, sunset));
        let before_wrap = CloudHistoryState {
            weather_time: 65_535.0,
            ..previous
        };
        assert!(!cloud_history_compatible(
            before_wrap,
            camera,
            weather,
            lighting
        ));
        let late = CloudHistoryState {
            weather_time: 50_000.0,
            ..previous
        };
        weather.weather2[0] = 50_000.0;
        assert!(cloud_history_compatible(late, camera, weather, lighting));
        // The drift integrates wind changes, so they no longer move the field
        // away from its reprojected position.
        weather.wind_low[0] = 5.0;
        assert!(cloud_history_compatible(late, camera, weather, lighting));
    }

    #[test]
    fn cloud_drift_integrates_wind_and_wraps_on_every_tiling() {
        let source = include_str!("cloud_common.wgsl");
        for name in [
            "CLOUD_BODY_SCALE_M",
            "CLOUD_DETAIL_SCALE_M",
            "CLOUD_CLUSTER_SCALE_M",
        ] {
            let scale: f64 = source
                .split(&format!("const {name}: f32 = "))
                .nth(1)
                .and_then(|rest| rest.split(';').next())
                .unwrap_or_else(|| panic!("{name}"))
                .trim()
                .parse()
                .unwrap();
            let tiles = CLOUD_DRIFT_PERIOD_M / (4.0 * scale);
            assert!(
                (tiles - tiles.round()).abs() < 1e-9,
                "{name}: the drift wrap must shift whole tiles, got {tiles}"
            );
        }
        let camera = DVec3::new(6_372_000.0, 0.0, 0.0);
        let east = cloud_wind_ecef(camera, [10.0, 0.0, 0.0, 0.0]);
        assert!(east.dot(camera.normalize()).abs() < 1e-9);
        assert!((east.length() - 10.0).abs() < 1e-9);
        // A changing wind moves the field by its integral, one frame at a time.
        let mut drift = DVec3::ZERO;
        let mut previous = drift;
        for frame in 0..600 {
            let wind = cloud_wind_ecef(camera, [8.0 + frame as f32 * 0.01, 3.0, 0.0, 0.0]);
            drift = advance_cloud_drift(drift, wind, 10.0);
            let step = (drift - previous).to_array().map(|axis| {
                let wrapped = axis.rem_euclid(CLOUD_DRIFT_PERIOD_M);
                wrapped.min(CLOUD_DRIFT_PERIOD_M - wrapped)
            });
            assert!(
                DVec3::from_array(step).length() <= wind.length() * 10.0 + 1e-6,
                "frame {frame} moved the field by more than the wind"
            );
            assert!(drift.min_element() >= 0.0 && drift.max_element() < CLOUD_DRIFT_PERIOD_M);
            previous = drift;
        }
    }

    #[test]
    fn fast_time_shortens_cloud_history_instead_of_resetting_it() {
        let camera = DVec3::new(6_372_000.0, 0.0, 0.0);
        let weather = WeatherRenderState {
            weather0: [0.0, 0.6, 20_000.0, 0.0],
            weather1: [0.0; 4],
            wind: [0.0; 4],
            surface: [0.0, 0.0, 0.1, 1.0],
            weather2: [1_000.0, 0.25, 0.0, 0.0],
            weather3: [1_500.0, 3_200.0, 0.0, 1.0],
            weather4: [0.0; 4],
            weather5: [0.4, 0.2, 0.1, 2.0],
            weather6: [0.0; 4],
            wind_low: [8.0, 3.0, 0.0, 0.0],
            wind_mid: [0.0; 4],
            wind_upper: [0.0; 4],
        };
        let lighting = |seconds: f64| {
            let angle = seconds * std::f64::consts::TAU / 86_400.0;
            Lighting {
                direction_ecef: DVec3::new(angle.cos(), angle.sin(), 0.0),
                moon_direction_ecef: DVec3::Y,
                moon_illumination: 0.5,
                utc_seconds: seconds,
            }
        };
        let previous = CloudHistoryState {
            camera_ecef: camera,
            view_proj: DMat4::IDENTITY,
            weather_time: 1_000.0,
            lightning_flash: 0.0,
            weather,
            lighting: lighting(0.0),
        };
        for (rate, (min_cap, max_cap)) in
            [(1.0, (32.0, 32.0)), (60.0, (2.0, 6.0)), (600.0, (1.0, 1.0))]
        {
            let elapsed = rate / 60.0;
            let mut next = weather;
            next.weather2[0] += elapsed as f32;
            let light = lighting(elapsed);
            assert!(
                cloud_history_compatible(previous, camera, next, light),
                "{rate}x must not reset history"
            );
            let cap = cloud_history_sample_cap(cloud_appearance_step(
                previous.weather,
                next,
                previous.lighting,
                light,
            ));
            assert!((min_cap..=max_cap).contains(&cap), "{rate}x cap {cap}");
        }
    }

    #[test]
    fn cloud_shader_has_temporal_integration_and_depth_aware_composite() {
        let source = include_str!("atmosphere.wgsl");
        let terrain_source = include_str!("shader.wgsl");
        let renderer_source = include_str!("gfx.rs");
        assert!(source.contains("fn fs_cloud_march_interleaved"));
        assert!(source.contains("fn fs_cloud_resolve_interleaved"));
        assert!(source.contains("fn coarse_cloud_fallback"));
        assert!(
            source.contains("return coarse_cloud_fallback(coordinate, phase, opaque_distance)")
        );
        assert!(source.contains("let night_stability ="));
        assert!(source.contains("base_feedback = mix(base_feedback, night_feedback"));
        assert!(source.contains("update_coordinate * 4u + cloud_interleave_phase()"));
        assert!(source.contains("fn reproject_cloud_history"));
        assert!(source.contains("fn fs_cloud_composite"));
        assert!(source.contains("encode_cloud_distance(conservative_front)"));
        assert!(source.contains("encode_scene_distance(opaque_distance)"));
        assert!(source.contains("fn reconstruction_depth_weight"));
        assert!(source.contains("textureLoad(cloud_history_color"));
        assert!(source.contains("textureLoad(cloud_history_meta"));
        assert!(source.contains("current_has_terrain != history_has_terrain"));
        assert!(source.contains("let near_occluder_limit = clamp"));
        assert!(source.contains("let orbital_depth_mode = observer_altitude"));
        assert!(!source.contains("let below_or_inside_layer = observer_altitude"));
        assert!(!source.contains("ground_obscuring_weather"));
        assert!(!source.contains("if terrain_pixel && below_or_inside_layer"));
        assert!(source.contains("> max(cloud_top + 20000.0, 30000.0)"));
        let cloud_pass = renderer_source
            .rfind("label: Some(\"full-resolution depth-aware cloud upscale\")")
            .expect("cloud composite pass");
        let player_pass = renderer_source
            .rfind("label: Some(\"player after temporal clouds\")")
            .expect("post-cloud player pass");
        assert!(player_pass > cloud_pass);
        assert!(!source.contains("observer_altitude > cloud_top + 1000.0"));
        assert!(source.contains("let aerial_lod = smoothstep(45000.0, 130000.0"));
        assert!(source.contains("!cloud_common_depth_visible(opaque_distance, front_distance)"));
        assert!(source.contains("let step_budget = select(40u, select(72u, 128u"));
        assert!(
            source.contains("clamp(u32(ceil(span / 50.0)), min(16u, step_budget), step_budget)")
        );
        assert!(source.contains("let step_m = span / f32(steps)"));
        assert!(!source.contains("dense_mode"));
        assert!(source.contains("segment.x + (f32(i) + step_jitter) * step_m"));
        assert!(source.contains("let optical_step_m = min(step_m, 900.0)"));
        assert!(source.contains("var cloud_shape_tex: texture_3d<f32>"));
        assert!(source.contains("fn cloud_sun_visibility"));
        assert!(source.contains("light = cloud_sun_visibility("));
        assert!(source.contains("cloud_sunlight_column(point + light_dir * probe_reach)"));
        assert!(atmosphere_shader_source().contains("fn cloud_sunlight_column"));
        // Segment bounds, including the scene-depth clip, are numerically
        // tested through the shared helper in tests/cloud_material.rs.
        assert!(source.contains("let segment = cloud_common_local_segment(-center, rd,"));
        // Water reflects the sky only; cloud cover shades it without a march.
        assert!(!include_str!("sky_environment.wgsl").contains("cloud_common_"));
        assert!(!source.contains("if inner.x > 0.0 {"));
        assert!(source.contains("fn scene_distance_ndc"));
        assert!(source.contains("opaque_distance, in.pos.xy"));
        assert!(source.contains("relative, ground_r, base_m, top_m, g.weather5.x"));
        assert!(source.contains("direction, ground_r, base_m, top_m, g.weather5.x"));
        assert!(source.contains("if i >= steps"));
        assert!(include_str!("aerial_perspective.wgsl").contains("fn aerial_weather_medium"));
        assert!(terrain_source.contains("apply_aerial_perspective"));
        assert!(include_str!("flora.wgsl").contains("apply_aerial_perspective"));
    }

    #[test]
    fn precipitation_is_world_space_and_earth_down() {
        let source = include_str!("atmosphere.wgsl");
        assert!(source.contains("fn vs_precipitation"));
        assert!(source.contains("fn fs_precipitation_world"));
        assert!(source.contains("g.wind_low.z - effective_fall_speed"));
    }

    #[test]
    fn clear_sky_has_no_radial_solar_or_ice_halo_shapes() {
        let source = include_str!("atmosphere.wgsl");
        assert!(source.contains("textureSampleLevel(atmosphere_lut"));
        assert!(source.contains("fn fitted_sky_channel"));
        assert!(source.contains("fn fitted_clear_sky"));
        assert!(source.contains("let solar_hemisphere"));
        assert!(!source.contains("sun_halo"));
        assert!(!source.contains("let sunward"));
        assert!(!source.contains("halo22"));
        assert!(!source.contains("preetham_"));
        assert!(!source.contains("physical_multi_scattering"));
    }

    #[test]
    fn celestial_discs_project_circularly_without_rectilinear_corner_skew() {
        let source = include_str!("atmosphere.wgsl");
        assert!(source.contains("fn celestial_screen_disc"));
        assert!(source.contains("fn celestial_screen_tangent"));

        // Verify the minimal-twist screen tangent transport matches the WGSL
        // formula and keeps an off-axis corner Moon orthonormal and circular.
        let fov_y = 55.0_f64.to_radians();
        let aspect = 16.0 / 9.0;
        let width = 1920.0_f64;
        let height = 1080.0_f64;
        let tan_y = (fov_y * 0.5).tan();
        let pixel_angle = 2.0 * tan_y / height;
        let proj =
            glam::dcamera::rh::proj::directx::perspective_infinite_reverse(fov_y, aspect, 0.05);
        let dir = DVec3::new(0.84 * aspect * tan_y, 0.78 * tan_y, -1.0).normalize();
        let clip = proj * dir.extend(0.0);
        assert!(clip.w > 0.0);
        let center_ndc = glam::DVec2::new(clip.x / clip.w, clip.y / clip.w);
        let radius = 0.018_f64;
        let radius_px = radius.tan() / pixel_angle;

        // Horizontal and vertical pixel extents of the disc boundary match 1:1.
        let sample_ndc_x = center_ndc + glam::DVec2::new(2.0 * radius_px / width, 0.0);
        let sample_ndc_y = center_ndc + glam::DVec2::new(0.0, 2.0 * radius_px / height);
        let dx_px = (sample_ndc_x - center_ndc) * glam::DVec2::new(0.5 * width, 0.5 * height);
        let dy_px = (sample_ndc_y - center_ndc) * glam::DVec2::new(0.5 * width, 0.5 * height);
        assert!((dx_px.length() - radius_px).abs() < 1e-6);
        assert!((dy_px.length() - radius_px).abs() < 1e-6);

        // Minimal-twist basis transported from cam_fwd = -Z to `dir` is orthonormal.
        let cam_fwd = DVec3::NEG_Z;
        let cam_right = DVec3::X;
        let cam_up = DVec3::Y;
        let denom = 1.0 + cam_fwd.dot(dir);
        let transport = cam_fwd + dir;
        let disc_right = cam_right - (cam_right.dot(dir) / denom) * transport;
        let disc_up = cam_up - (cam_up.dot(dir) / denom) * transport;
        assert!((disc_right.length() - 1.0).abs() < 1e-9);
        assert!((disc_up.length() - 1.0).abs() < 1e-9);
        assert!(disc_right.dot(disc_up).abs() < 1e-9);
        assert!(disc_right.dot(dir).abs() < 1e-9);
        assert!(disc_up.dot(dir).abs() < 1e-9);
    }

    #[test]
    fn facade_shadow_gating_rejects_quantized_normal_false_sunlight() {
        let sun = crate::solar::sun_direction_ecef(1_774_008_000.0 + 3.0 * 3600.0);
        // The stage's south-facing wall at the equinox is geometrically
        // backlit, but 7-bit octahedral encoding tilts its normal into the Sun.
        let decoded = DVec3::new(1.0, 1.0, -125.0).normalize();
        assert!(decoded.dot(sun) > 0.0);
        for triangle in [
            [DVec3::ZERO, DVec3::Y * 4.0, (DVec3::X + DVec3::Y) * 4.0],
            [DVec3::ZERO, (DVec3::X + DVec3::Y) * 4.0, DVec3::X * 4.0],
        ] {
            let plane = (triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]);
            let facing = plane.dot(decoded).signum();
            assert!(plane.dot(sun) * facing / plane.length() < 0.0);
        }
        let shader = include_str!("shader.wgsl");
        assert!(shader.contains("let plane = cross(world_dx, world_dy);"));
        assert!(
            shader.contains("let n = surface_material.normal;")
                || shader.contains("var n = surface_material.normal;")
        );
        assert!(shader.contains(
            "let key_visibility = sun_visibility(in.world_pos, geom_n, shadow_ndl, vec2<u32>(in.clip.xy));"
        ));
    }

    #[test]
    fn display_dither_preserves_dark_pigments_within_one_encoded_step() {
        let srgb = |linear: f64| {
            if linear <= 0.0031308 {
                linear * 12.92
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            }
        };
        let mut worst_old = 0.0_f64;
        for index in 0..=65535 {
            let linear = f64::from(index) / 65535.0;
            let step = (1.0 / 12.92_f64).max(1.3 * linear.sqrt() + 0.9749 * linear);
            let low = srgb((linear - step / 510.0).max(0.0));
            let high = srgb((linear + step / 510.0).min(1.0));
            let encoded_span = (high - low) * 255.0;
            assert!(
                encoded_span <= 1.001,
                "dither exceeds one display code at {linear}"
            );
            if (0.005..0.99).contains(&linear) {
                assert!(
                    encoded_span > 0.70,
                    "dither no longer covers a useful display interval"
                );
            }
            worst_old = worst_old.max(
                (srgb((linear + 0.5 / 255.0).min(1.0)) - srgb((linear - 0.5 / 255.0).max(0.0)))
                    * 255.0,
            );
        }
        assert!(
            worst_old > 12.0,
            "fixture must expose amplified linear-light dither"
        );
        let shader = include_str!("tonemap.wgsl");
        assert!(shader.contains("1.3 * sqrt(max(mapped, vec3<f32>(0.0))) + 0.9749 * mapped"));
        assert!(shader.contains("mapped += display_step *"));
    }

    #[test]
    fn construction_derivatives_keep_subpixel_relief_independent_of_texture_phase() {
        // Four-metre material shown over about 1000 pixels: adding the largest
        // legal world phase before differentiation loses visible slope precision.
        let step = 0.0037_f64;
        let mut shifted_error = 0.0_f32;
        let mut relative_error = 0.0_f32;
        for pixel in 0..1024 {
            let a = (f64::from(pixel) * step) as f32;
            let b = (f64::from(pixel + 1) * step) as f32;
            let expected = step / 4.0;
            let shifted = ((b + 8191.0) / 4.0) - ((a + 8191.0) / 4.0);
            let relative = (b - a) / 4.0;
            shifted_error = shifted_error.max((f64::from(shifted) / expected - 1.0).abs() as f32);
            relative_error =
                relative_error.max((f64::from(relative) / expected - 1.0).abs() as f32);
        }
        assert!(
            shifted_error > 0.10,
            "fixture must expose phase-induced slope noise"
        );
        assert!(relative_error < 0.0002);
        let shader = include_str!("construction_material.wgsl");
        assert!(!shader.contains("dpdx(uv)") && !shader.contains("dpdy(uv)"));
        assert_eq!(shader.matches("textureSampleGrad(").count(), 1);
        for axis in ["xy", "yz", "xz"] {
            assert!(shader.contains(&format!("uv_dx = world_dx.{axis} / 4.0;")));
            assert!(shader.contains(&format!("uv_dy = world_dy.{axis} / 4.0;")));
        }
    }

    #[test]
    fn construction_courses_agree_between_neighbouring_chunk_origins() {
        let phase_distance = |a: f64, b: f64| {
            let d = (a - b).rem_euclid(256.0);
            d.min(256.0 - d)
        };
        for (latitude, longitude) in [
            (0.0_f64, 12.0_f64),
            (45.4, 12.3),
            (35.0, 135.0),
            (-33.9, 18.4),
            (85.0, 179.99999),
            (89.9999, -179.99999),
        ] {
            let point = vearth_core::ellipsoid::geodetic_to_ecef(
                latitude.to_radians(),
                longitude.to_radians(),
                83.25,
            );
            let radial = point.normalize();
            let east = DVec3::new(-radial.y, radial.x, 0.0).normalize();
            let north = radial.cross(east);
            let exact = construction_material_origin(point)[1];
            for offset in [-128.0_f64, -16.0, -0.13, 0.0, 0.13, 16.0, 128.0] {
                let origin = point + east * offset + north * (offset * 0.73) + radial * 8.0;
                let base = construction_material_origin(origin)[1];
                // The geometric ellipsoid gradient is evaluated in f32 by the
                // vertex shader; compare to exact f64 geodetic altitude.
                let origin32 = origin.as_vec3();
                let up = (origin32 * glam::Vec3::new(1.0, 1.0, 1.0067395)).normalize();
                let delta = (point - origin).as_vec3();
                let rise = delta.dot(up);
                let curvature = (delta.length_squared() - rise * rise) / (2.0 * origin32.length());
                let actual = base + rise + curvature;
                assert!(
                    phase_distance(f64::from(actual), f64::from(exact)) < 0.002,
                    "construction course seam at {latitude},{longitude}, offset {offset}"
                );
            }
        }
    }

    #[test]
    fn aerial_horizon_samples_track_solar_direction_and_atmospheric_state() {
        let low = sky_model_lighting(0.04, 0.10, 0.5, 0.0);
        let high = sky_model_lighting(0.85, 0.10, 0.5, 0.0);
        let haze = sky_model_lighting(0.04, 0.5, 0.9, 0.0);
        let luma = |c: [f32; 4]| c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
        assert!(luma(low.horizon_radiance[0]) > luma(low.horizon_radiance[2]));
        assert_ne!(low.horizon_radiance, high.horizon_radiance);
        assert_ne!(low.horizon_radiance, haze.horizon_radiance);
        for state in [low, high, haze] {
            for ray in state.horizon_radiance {
                assert_eq!(ray[3], 0.0);
                assert!(ray[..3].iter().all(|v| v.is_finite() && *v >= 0.0));
            }
        }
    }

    #[test]
    fn fitted_sky_state_tracks_aerosol_and_stays_uniform_aligned() {
        let clean = sky_model_lighting(0.5, 0.04, 0.35, 0.0);
        let polluted = sky_model_lighting(0.5, 0.55, 0.82, 0.0);
        assert_eq!(std::mem::size_of::<SkyModelUniform>(), 128);
        assert_ne!(clean.uniform.values, polluted.uniform.values);
        assert_ne!(clean.daylight_ambient, polluted.daylight_ambient);
    }

    #[test]
    fn sky_ambient_is_finite_bounded_and_leaves_night_fading_to_the_shaders() {
        for solar in [-1.0, 0.0, 0.01, 0.15, 0.5, 0.866, 1.0] {
            for aerosol in [0.0, 0.08, 0.55, 1.0] {
                for humidity in [0.0, 0.85, 1.0] {
                    for snow in [0.0, 1.0] {
                        let lighting = sky_model_lighting(solar, aerosol, humidity, snow);
                        assert!(
                            lighting
                                .uniform
                                .values
                                .iter()
                                .flatten()
                                .all(|v| v.is_finite())
                        );
                        assert!(
                            lighting
                                .daylight_ambient
                                .into_iter()
                                .all(|v| v.is_finite() && v > 0.0 && v <= 0.400_001)
                        );
                    }
                }
            }
        }
        let horizon = sky_model_lighting(0.0, 0.08, 0.5, 0.0);
        let night = sky_model_lighting(-0.8, 0.08, 0.5, 0.0);
        assert_eq!(night.uniform.values, horizon.uniform.values);
        assert_eq!(night.daylight_ambient, horizon.daylight_ambient);
        let fallback = sky_model_lighting(f32::NAN, f32::INFINITY, f32::NAN, f32::NAN);
        let default = sky_model_lighting(0.5, 0.08, 0.5, 0.0);
        assert_eq!(fallback.uniform.values, default.uniform.values);
        assert_eq!(fallback.daylight_ambient, default.daylight_ambient);
    }

    #[test]
    fn sky_ambient_tracks_daylight_haze_and_snow_without_repainting_materials() {
        let luminance = |rgb: [f32; 3]| rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        let noon = sky_model_lighting(0.866, 0.08, 0.45, 0.0).daylight_ambient;
        let dawn = sky_model_lighting(0.035, 0.08, 0.6, 0.0).daylight_ambient;
        let polluted = sky_model_lighting(0.866, 0.55, 0.82, 0.0).daylight_ambient;
        let snow = sky_model_lighting(0.866, 0.08, 0.45, 1.0).daylight_ambient;
        assert!((0.21..0.25).contains(&luminance(noon)));
        assert!(noon[2] > noon[1] && noon[1] > noon[0]);
        assert!(luminance(dawn) < luminance(noon) * 0.7);
        assert!(dawn[2] / dawn[0] < noon[2] / noon[0]);
        assert!(polluted[2] / polluted[0] < (noon[2] / noon[0]) * 0.8);
        assert!(luminance(polluted) > luminance(noon));
        assert!(luminance(snow) > luminance(noon));
        assert!(luminance(snow) < 0.32 && luminance(polluted) < 0.32);
        println!(
            "daylight ambient: noon={noon:.5?}, dawn={dawn:.5?}, polluted={polluted:.5?}, snow={snow:.5?}"
        );
    }

    #[test]
    fn sky_ambient_quadrature_matches_dense_solid_angle_integration() {
        use hw_skymodel::rgb::Channel;
        // Independent uniform-solid-angle integration of L * cos(theta).
        // The production path instead uses nonuniform Gaussian nodes.
        let reference = |state: &SkyState, elevation: f32| {
            let mut sum = [0.0_f64; 3];
            for row in 0..128 {
                let mu = (row as f32 + 0.5) / 128.0;
                let theta = mu.acos();
                let radius = (1.0 - mu * mu).sqrt();
                for column in 0..128 {
                    let phi = (column as f32 + 0.5) * std::f32::consts::TAU / 128.0;
                    let gamma = (mu * elevation.sin() + radius * phi.cos() * elevation.cos())
                        .clamp(-1.0, 1.0)
                        .acos();
                    for (channel, value) in [Channel::R, Channel::G, Channel::B]
                        .into_iter()
                        .zip(&mut sum)
                    {
                        *value +=
                            f64::from(state.radiance(theta, gamma, channel).max(0.0) * 2.0 * mu);
                    }
                }
            }
            sum.map(|v| (v / (128.0 * 128.0)) as f32)
        };
        for solar in [0.0_f32, 0.01, 0.035, 0.15, 0.5, 0.866, 1.0] {
            for turbidity in [1.0, 2.0, 6.0, 10.0] {
                for snow in [0.0, 1.0] {
                    let elevation = solar.asin();
                    let state = SkyState::new(&SkyParams {
                        elevation,
                        turbidity,
                        albedo: [0.12 + 0.63 * snow, 0.13 + 0.65 * snow, 0.15 + 0.67 * snow],
                    })
                    .unwrap();
                    let expected = reference(&state, elevation);
                    let actual = sky_diffuse_average(&state, elevation);
                    for channel in 0..3 {
                        let relative =
                            ((actual[channel] - expected[channel]) / expected[channel]).abs();
                        assert!(
                            relative < 0.025,
                            "solar={solar} turbidity={turbidity} snow={snow} channel={channel}: actual={actual:?}, expected={expected:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn light_lod_fades_partition_parent_energy_by_spatial_bucket() {
        let parent = CellId {
            face: vearth_core::cubesphere::Face(0),
            level: 12,
            i: 17,
            j: 23,
        };
        let child = parent.children()[0];
        let child_draw = DrawCell {
            resident: ResidentId::for_test(0, 1),
            cell: child,
            fade: 0.25,
        };
        let draws = HashMap::from([(child_draw.cell, child_draw.fade)]);
        let parent_weights = effective_light_fades(parent, 1.0, &draws);
        let child_weights = effective_light_fades(child, child_draw.fade, &draws);

        // children()[0] is low j (+v), which maps to high local z because
        // ChunkFrame local +z is -v. It covers the lower-left 2x2 buckets.
        for z in 0..4 {
            for x in 0..4 {
                let covered = z >= 2 && x < 2;
                let expected_parent = if covered { 0.75 } else { 1.0 };
                assert!((parent_weights[z][x] - expected_parent).abs() < 1.0e-6);
                if covered {
                    assert!((parent_weights[z][x] + child_weights[z][x] - 1.0).abs() < 1.0e-6);
                }
            }
        }

        let grandchild = child.children()[0];
        let nested = HashMap::from([(child, 0.5), (grandchild, 0.5)]);
        let parent_nested = effective_light_fades(parent, 1.0, &nested);
        let child_nested = effective_light_fades(child, 0.5, &nested);
        let grandchild_nested = effective_light_fades(grandchild, 0.5, &nested);
        assert!(
            (parent_nested[3][0] + child_nested[3][0] + grandchild_nested[3][0] - 1.0).abs()
                < 1.0e-6,
            "nested transitions must remain a partition of unity"
        );
    }

    #[test]
    fn mesh_accounting_adds_and_removes_exact_footprints() {
        let world = MeshFootprint {
            chunks: 3,
            vertex_buffers: 3,
            index_buffers: 3,
            vertex_bytes: 1_004,
            index_bytes: 508,
            flora_cells: 2,
            flora_descriptor_bytes: 224,
        };
        let player = MeshFootprint {
            chunks: 2,
            vertex_buffers: 2,
            index_buffers: 2,
            vertex_bytes: 128,
            index_bytes: 64,
            ..MeshFootprint::default()
        };

        let mut stats = GpuMeshStats::default();
        stats.add_world_cell(world);
        stats.add_player_parts(player);
        assert_eq!(stats.world_cells, 1);
        assert_eq!(stats.world_chunks, 3);
        assert_eq!(stats.player_parts, 2);
        assert_eq!(stats.buffer_count(), 10);
        assert_eq!(stats.total_bytes(), 1_704);
        assert_eq!(stats.flora_cells, 2);
        assert_eq!(stats.flora_descriptor_bytes, 224);

        stats.remove_world_cell(world);
        assert_eq!(stats.world_cells, 0);
        assert_eq!(stats.world_chunks, 0);
        assert_eq!(stats.player_parts, 2);
        assert_eq!(stats.buffer_count(), 4);
        assert_eq!(stats.total_bytes(), 192);

        stats.remove_player_parts(player);
        assert_eq!(stats, GpuMeshStats::default());
    }

    #[test]
    fn upload_accounting_is_cumulative_until_frame_drain() {
        let world = MeshFootprint {
            chunks: 2,
            vertex_buffers: 2,
            index_buffers: 2,
            vertex_bytes: 400,
            index_bytes: 200,
            ..MeshFootprint::default()
        };
        let player = MeshFootprint {
            chunks: 1,
            vertex_buffers: 1,
            index_buffers: 1,
            vertex_bytes: 80,
            index_bytes: 40,
            ..MeshFootprint::default()
        };
        let mut uploads = GpuUploadStats::default();
        uploads.record_world_cell(world);
        uploads.record_world_cell(world);
        uploads.record_player_parts(player);
        assert_eq!(uploads.world_cells, 2);
        assert_eq!(uploads.world_chunks, 4);
        assert_eq!(uploads.player_parts, 1);
        assert_eq!(uploads.buffer_count(), 10);
        assert_eq!(uploads.total_bytes(), 1_320);

        let drained = std::mem::take(&mut uploads);
        assert_eq!(drained.total_bytes(), 1_320);
        assert_eq!(uploads, GpuUploadStats::default());
    }

    #[test]
    fn draw_admission_reserves_player_capacity_and_reports_every_drop() {
        let admission = admit_draws(MAX_DRAWS + 10, 3);
        assert_eq!(admission.world, MAX_DRAWS - 3);
        assert_eq!(admission.player, 3);
        assert_eq!(admission.dropped_world, 13);
        assert_eq!(admission.dropped_player, 0);

        let admission = admit_draws(12, MAX_DRAWS + 4);
        assert_eq!(admission.world, 0);
        assert_eq!(admission.player, MAX_DRAWS);
        assert_eq!(admission.dropped_world, 12);
        assert_eq!(admission.dropped_player, 4);
    }

    #[test]
    fn timestamp_feature_requires_nonblocking_resolve() {
        let supported = timestamp_query_feature(
            wgpu::Features::TIMESTAMP_QUERY,
            wgpu::DownlevelFlags::NONBLOCKING_QUERY_RESOLVE,
        );
        assert_eq!(supported, wgpu::Features::TIMESTAMP_QUERY);

        assert!(
            timestamp_query_feature(
                wgpu::Features::empty(),
                wgpu::DownlevelFlags::NONBLOCKING_QUERY_RESOLVE,
            )
            .is_empty()
        );
        assert!(
            timestamp_query_feature(
                wgpu::Features::TIMESTAMP_QUERY,
                wgpu::DownlevelFlags::empty(),
            )
            .is_empty()
        );
    }

    #[test]
    fn timestamp_collection_delivers_every_valid_slot_without_regressing_latest() {
        let ticks: [u64; GPU_QUERY_COUNT as usize] = std::array::from_fn(|i| 100 + i as u64 * 10);
        let all_mask = (1u32 << GPU_TIMING_PAIR_COUNT) - 1;
        let mut latest_id = 10;
        let mut latest = decode_gpu_timings(ticks, all_mask, 1.0);
        let mut completed = GpuTimingBatch::default();
        for id in [12, 8, 11] {
            accept_gpu_timing(
                &mut latest_id,
                &mut latest,
                Some(&mut completed),
                id,
                ticks,
                all_mask,
                id as f64,
            );
        }
        assert_eq!(
            completed.iter().map(|sample| sample.id).collect::<Vec<_>>(),
            [12, 8, 11]
        );
        assert_eq!(completed.iter().count(), GPU_TIMING_RING_SIZE);
        assert_eq!(latest_id, 12);
        assert_eq!(latest, decode_gpu_timings(ticks, all_mask, 12.0));
        for sample in completed.iter() {
            assert_eq!(
                Some(sample.timings),
                decode_gpu_timings(ticks, all_mask, sample.id as f64)
            );
        }
        // A later collection can contain an older issued slot. It must still
        // be delivered, while an empty/invalid collection publishes no rows.
        let mut next = GpuTimingBatch::default();
        let mut invalid = ticks;
        invalid[1] = 0;
        accept_gpu_timing(
            &mut latest_id,
            &mut latest,
            Some(&mut next),
            20,
            invalid,
            all_mask,
            1.0,
        );
        assert_eq!(next.iter().count(), 0);
        assert_eq!(latest_id, 12);
        accept_gpu_timing(
            &mut latest_id,
            &mut latest,
            Some(&mut next),
            9,
            ticks,
            all_mask,
            9.0,
        );
        assert_eq!(next.iter().map(|sample| sample.id).collect::<Vec<_>>(), [9]);
        assert_eq!(latest_id, 12);
        assert_eq!(latest, decode_gpu_timings(ticks, all_mask, 12.0));
        assert_eq!(GpuTimingBatch::default().iter().count(), 0);
        // Ordinary rendering retains the existing latest-only HUD behavior.
        accept_gpu_timing(&mut latest_id, &mut latest, None, 7, ticks, all_mask, 7.0);
        assert_eq!(latest_id, 12);
        accept_gpu_timing(&mut latest_id, &mut latest, None, 14, ticks, all_mask, 14.0);
        assert_eq!(latest_id, 14);
        assert_eq!(latest, decode_gpu_timings(ticks, all_mask, 14.0));
    }

    #[test]
    fn timestamp_ticks_decode_combined_world_flora_without_inventing_separate_time() {
        let mut ticks = [0u64; GPU_QUERY_COUNT as usize];
        ticks[SHADOW_BEGIN_QUERY as usize] = 100;
        ticks[SHADOW_END_QUERY as usize] = 600;
        ticks[PLANAR_REFL_BEGIN_QUERY as usize] = 610;
        ticks[PLANAR_REFL_END_QUERY as usize] = 640;
        ticks[WORLD_BEGIN_QUERY as usize] = 650;
        ticks[WORLD_END_QUERY as usize] = 1_250;
        ticks[ATMOSPHERE_BEGIN_QUERY as usize] = 1_300;
        ticks[ATMOSPHERE_END_QUERY as usize] = 1_800;
        ticks[CLOUD_MARCH_BEGIN_QUERY as usize] = 1_850;
        ticks[CLOUD_MARCH_END_QUERY as usize] = 1_950;
        ticks[CLOUD_COMPOSITE_BEGIN_QUERY as usize] = 1_950;
        ticks[CLOUD_COMPOSITE_END_QUERY as usize] = 2_050;
        ticks[PRECIPITATION_BEGIN_QUERY as usize] = 2_100;
        ticks[PRECIPITATION_END_QUERY as usize] = 2_250;
        ticks[TONEMAP_BEGIN_QUERY as usize] = 2_300;
        ticks[TONEMAP_END_QUERY as usize] = 2_500;
        let active_mask = (1u32 << SHADOW_PAIR)
            | (1u32 << PLANAR_REFL_PAIR)
            | (1u32 << WORLD_PAIR)
            | (1u32 << ATMOSPHERE_PAIR)
            | (1u32 << CLOUD_MARCH_PAIR)
            | (1u32 << CLOUD_COMPOSITE_PAIR)
            | (1u32 << PRECIPITATION_PAIR)
            | (1u32 << TONEMAP_PAIR);
        let timings = decode_gpu_timings(ticks, active_mask, 2.0).unwrap();
        assert!((timings.shadow_ms - 0.001).abs() < f64::EPSILON);
        assert!((timings.planar_refl_ms - 0.00006).abs() < 1e-12);
        assert!((timings.world_ms - 0.0012).abs() < f64::EPSILON);
        assert_eq!(timings.flora_ms, None);
        assert!((timings.atmosphere_ms - 0.001).abs() < f64::EPSILON);
        assert!((timings.gtao_ms - 0.0).abs() < f64::EPSILON);
        assert!((timings.water_ms - 0.0).abs() < f64::EPSILON);
        assert!((timings.cloud_ms - 0.0004).abs() < f64::EPSILON);
        assert!((timings.precipitation_ms - 0.0003).abs() < f64::EPSILON);
        assert!((timings.tonemap_ms - 0.0004).abs() < f64::EPSILON);
        assert!((timings.total_ms - 0.0048).abs() < f64::EPSILON);
    }

    #[test]
    fn timestamp_decode_rejects_invalid_period_and_order() {
        let valid: [u64; GPU_QUERY_COUNT as usize] = std::array::from_fn(|i| 100 + i as u64 * 10);
        let all_mask = (1u32 << GPU_TIMING_PAIR_COUNT) - 1;
        for pair in 0..GPU_TIMING_PAIR_COUNT {
            let mut reversed = valid;
            reversed[pair * 2 + 1] = reversed[pair * 2] - 1;
            assert!(decode_gpu_timings(reversed, all_mask, 1.0).is_none());
            // Inactive reversed pairs are ignored cleanly.
            assert!(decode_gpu_timings(reversed, all_mask & !(1u32 << pair), 1.0).is_some());
        }
        assert!(decode_gpu_timings(valid, 0, 1.0).is_none());
        assert!(decode_gpu_timings(valid, all_mask, 0.0).is_none());
        assert!(decode_gpu_timings(valid, all_mask, f64::NAN).is_none());
    }

    #[test]
    fn sun_shadow_policy_has_explicit_night_orbit_overcast_and_fallback_gates() {
        assert_eq!(SUN_SHADOW_WORKING_SET_BYTES, 18 * 1024 * 1024);
        assert_eq!(
            sun_shadow_capacity(MAX_SHADOW_CHUNKS - 1),
            (MAX_SHADOW_CHUNKS - 1, 0)
        );
        assert_eq!(
            sun_shadow_capacity(MAX_SHADOW_CHUNKS + 7),
            (MAX_SHADOW_CHUNKS, 7)
        );
        for shadows in ShadowPreference::ALL {
            assert_eq!(
                sun_shadow_policy_enabled(true, shadows, 0.5, 900.0, 2.0),
                shadows != ShadowPreference::Off,
            );
            assert!(!sun_shadow_policy_enabled(false, shadows, 0.5, 900.0, 2.0));
            assert!(!sun_shadow_policy_enabled(true, shadows, 0.0, 900.0, 2.0));
            assert!(!sun_shadow_policy_enabled(
                true, shadows, 0.5, 25_000.0, 2.0
            ));
            assert!(!sun_shadow_policy_enabled(true, shadows, 0.5, 900.0, 9.0));
        }
    }

    #[test]
    fn sun_shadow_cascades_are_bounded_snapped_and_include_offscreen_casters() {
        let cam = DVec3::new(vearth_core::ellipsoid::WGS84_A + 900.0, 0.0, 0.0);
        let sun = DVec3::new(0.70, 0.35, 0.62).normalize();
        let cascades = build_sun_shadow_cascades(
            cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            sun,
            900.0,
            [cam; SUN_SHADOW_CASCADES],
        )
        .expect("valid regional shadow cascades");
        assert!(cascades[0].split_far_m < cascades[1].split_far_m);
        for cascade in &cascades {
            let center_relative = cascade.center_ecef - cam;
            let projected = cascade.light_view_proj * center_relative.extend(1.0);
            assert!(projected.is_finite());
            assert!(projected.x.abs() < 1e-9 && projected.y.abs() < 1e-9);
            assert!((projected.z - 0.5).abs() < 1e-9);
        }
        assert_ne!(
            sun_shadow_cascade_mask(&cascades, cascades[0].center_ecef, 1.0),
            0
        );
        let outside = cascades[1].center_ecef + cascades[1].right * (cascades[1].radius_m * 2.5);
        assert_eq!(sun_shadow_cascade_mask(&cascades, outside, 1.0), 0);

        // Moving by much less than one shadow texel retains the same snapped
        // ECEF centre. A fixed ECEF receiver therefore projects identically.
        let moved_cam = cam + cascades[0].right * 0.001;
        let moved = build_sun_shadow_cascades(
            moved_cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            sun,
            900.0,
            [cam; SUN_SHADOW_CASCADES],
        )
        .unwrap();
        assert!(moved[0].center_ecef.distance(cascades[0].center_ecef) < 1e-6);
        let receiver = cascades[0].center_ecef + cascades[0].right * 20.0;
        let before = cascades[0].light_view_proj * (receiver - cam).extend(1.0);
        let after = moved[0].light_view_proj * (receiver - moved_cam).extend(1.0);
        assert!(before.distance(after) < 1e-9);

        let rendered = [Some(cascades[0]), Some(cascades[1])];
        assert!(!sun_shadow_requires_full_refresh(&rendered, &moved));
        assert!(!sun_shadow_projection_requires_refresh(
            &cascades[0],
            &moved[0]
        ));
        assert_eq!(
            select_sun_shadow_updates(&rendered, &moved, 0, true, 0, false),
            0
        );
        assert_eq!(
            select_sun_shadow_updates(&rendered, &moved, 0, true, 0, true),
            0b01
        );
        assert_eq!(
            select_sun_shadow_updates(&rendered, &moved, 0b11, true, 0, false),
            0b01
        );
        assert_eq!(
            select_sun_shadow_updates(&rendered, &moved, 0b11, true, 7, false),
            0b10
        );
        assert_eq!(
            select_sun_shadow_updates(&rendered, &moved, 0, false, 3, false),
            0b11
        );

        let translated_cam = cam + cascades[0].right * 10.0;
        let translated = build_sun_shadow_cascades(
            translated_cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            sun,
            900.0,
            [cam; SUN_SHADOW_CASCADES],
        )
        .unwrap();
        assert!(sun_shadow_projection_requires_refresh(
            &cascades[0],
            &translated[0]
        ));
        assert_eq!(
            select_sun_shadow_updates(&rendered, &translated, 0, true, 0, false),
            0b01
        );
        let mut teleported = moved;
        teleported[0].center_ecef += teleported[0].right * teleported[0].radius_m;
        assert!(sun_shadow_requires_full_refresh(&rendered, &teleported));

        let remote_cam = cam + cascades[0].right * (cascades[1].radius_m + 1.0);
        let provisional = build_sun_shadow_cascades(
            remote_cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            sun,
            900.0,
            [cam; SUN_SHADOW_CASCADES],
        )
        .unwrap();
        let rebased_anchors = std::array::from_fn(|index| {
            let cascade = provisional[index];
            let texel_m = 2.0 * cascade.radius_m / f64::from(SUN_SHADOW_RESOLUTION);
            snap_sun_shadow_center(remote_cam, cam, cascade.right, cascade.up, texel_m)
        });
        let rebased = build_sun_shadow_cascades(
            remote_cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            sun,
            900.0,
            rebased_anchors,
        )
        .unwrap();
        for index in 0..SUN_SHADOW_CASCADES {
            let change = sun_shadow_projection_change(&provisional[index], &rebased[index]);
            assert!(change.xy_texels < 1e-6);
            assert!(change.depth_units < 1e-6);
        }
    }

    #[test]
    fn sun_shadow_snap_phase_is_regional_not_earth_radius_scaled() {
        let earth_radius = vearth_core::ellipsoid::WGS84_A;
        let anchor = DVec3::new(earth_radius, 0.0, 0.0);
        let raw_center = anchor + DVec3::new(1_000.0, 2_000.0, 300.0);
        let right = DVec3::Y;
        // One 60 Hz frame of terrestrial rotation at 1x time.
        let angle = std::f64::consts::TAU / 86_164.090_5 / 60.0;
        let rotated_right = DVec3::new(angle.sin(), angle.cos(), 0.0);
        let texel_m = 3.0;

        let regional_phase_delta =
            (rotated_right.dot(raw_center - anchor) - right.dot(raw_center - anchor)) / texel_m;
        let absolute_phase_delta =
            (rotated_right.dot(raw_center) - right.dot(raw_center)) / texel_m;
        assert!(regional_phase_delta.abs() < 0.001);
        assert!(absolute_phase_delta.abs() > 2.0);

        let snapped = snap_sun_shadow_center(raw_center, anchor, right, DVec3::Z, texel_m);
        let relative = snapped - anchor;
        assert!((right.dot(relative) / texel_m).fract().abs() < 1e-9);
        assert!((DVec3::Z.dot(relative) / texel_m).fract().abs() < 1e-9);
    }

    #[test]
    fn sun_shadow_refresh_tracks_projected_change_not_nominal_time_scale() {
        let cam = DVec3::new(vearth_core::ellipsoid::WGS84_A + 900.0, 0.0, 0.0);
        let sun = DVec3::new(0.70, 0.35, 0.62).normalize();
        let rotate_ecef = |direction: DVec3, angle: f64| {
            let (sin, cos) = angle.sin_cos();
            DVec3::new(
                cos * direction.x - sin * direction.y,
                sin * direction.x + cos * direction.y,
                direction.z,
            )
        };
        let initial = build_sun_shadow_cascades(
            cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            sun,
            900.0,
            [cam; SUN_SHADOW_CASCADES],
        )
        .unwrap();
        let earth_rotation_per_second = std::f64::consts::TAU / 86_164.090_5;
        let near_update_interval_seconds = 2.0 / 60.0;
        let one_x = build_sun_shadow_cascades(
            cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            rotate_ecef(
                sun,
                earth_rotation_per_second * near_update_interval_seconds,
            ),
            900.0,
            [cam; SUN_SHADOW_CASCADES],
        )
        .unwrap();
        let accelerated = build_sun_shadow_cascades(
            cam,
            DMat4::IDENTITY,
            1.0,
            16.0 / 9.0,
            rotate_ecef(
                sun,
                earth_rotation_per_second * near_update_interval_seconds * 600.0,
            ),
            900.0,
            [cam; SUN_SHADOW_CASCADES],
        )
        .unwrap();

        let one_x_change = sun_shadow_projection_change(&initial[0], &one_x[0]);
        assert!(one_x_change.xy_texels < SUN_SHADOW_PROJECTION_UPDATE_TEXELS);
        assert!(one_x_change.depth_units < SUN_SHADOW_DEPTH_UPDATE_UNITS);
        assert!(!sun_shadow_projection_requires_refresh(
            &initial[0],
            &one_x[0]
        ));
        assert!(sun_shadow_projection_requires_refresh(
            &initial[0],
            &accelerated[0]
        ));
    }

    fn shadow_key(slot: u32, upload_generation: u64, chunk_index: usize) -> SunShadowCasterKey {
        SunShadowCasterKey {
            resident: ResidentId::for_test(slot, 7),
            upload_generation,
            chunk_index,
        }
    }
    fn shadow_population(
        keys: &[(SunShadowCasterKey, bool)],
        delta: Option<DMat4>,
    ) -> SunShadowCasterPopulation {
        SunShadowCasterPopulation {
            keys: keys.iter().map(|&(key, _)| (key, 0)).collect(),
            landmark_delta: shadow_landmark_delta(
                keys.iter().any(|&(_, landmark)| landmark),
                delta,
            ),
            had_player: false,
        }
    }
    fn population_matches(
        cached: &mut SunShadowCasterPopulation,
        keys: &[(SunShadowCasterKey, bool)],
        epoch: u64,
        delta: Option<DMat4>,
    ) -> bool {
        let mut probe = SunShadowCasterProbe::default();
        for &(key, landmark) in keys {
            probe.observe(cached, key, landmark, epoch);
        }
        probe.matches(cached, delta)
    }
    fn separated_shadow_cascades() -> [SunShadowCascade; 2] {
        [DVec3::ZERO, DVec3::X * 10_000.0].map(|center_ecef| SunShadowCascade {
            light_view_proj: DMat4::IDENTITY,
            center_ecef,
            right: DVec3::X,
            up: DVec3::Y,
            forward: DVec3::Z,
            radius_m: 100.0,
            depth_extent_m: 500.0,
            split_far_m: 100.0,
        })
    }
    #[test]
    fn sun_shadow_population_is_exact_order_independent_and_upload_sensitive() {
        let a = (shadow_key(3, 17, 0), false);
        let b = (shadow_key(4, 18, 2), false);
        let mut cache = shadow_population(&[a, b], None);
        assert!(population_matches(&mut cache, &[b, a, a, b], 1, None));
        assert!(population_matches(&mut cache, &[a, b], 2, None));
        assert!(
            !population_matches(&mut cache, &[a], 3, None),
            "removal must invalidate"
        );
        assert!(
            !population_matches(&mut cache, &[a, (shadow_key(4, 18, 3), false)], 4, None),
            "detail chunk identity must invalidate"
        );
        assert!(
            !population_matches(&mut cache, &[a, (shadow_key(4, 19, 2), false)], 5, None),
            "same resident reupload must invalidate"
        );
        let next_slot = (
            SunShadowCasterKey {
                resident: ResidentId::for_test(4, 8),
                ..b.0
            },
            false,
        );
        assert!(
            !population_matches(&mut cache, &[a, next_slot], 6, None),
            "reused resident slot must invalidate"
        );
        assert!(population_matches(&mut cache, &[b, a], 7, None));
    }
    #[test]
    fn gpu_reupload_under_same_resident_gets_a_new_shadow_generation() {
        let mut residents = ResidentGpuStore::default();
        let id = ResidentId::for_test(2, 3);
        residents.insert(id, empty_cell_gpu());
        let first = residents.get(id).unwrap().upload_generation;
        assert!(residents.insert(id, empty_cell_gpu()).is_some());
        let second = residents.get(id).unwrap().upload_generation;
        assert!(second > first);
        residents.remove(id);
        let reused = ResidentId::for_test(2, 4);
        residents.insert(reused, empty_cell_gpu());
        assert!(residents.get(reused).unwrap().upload_generation > second);
        assert!(residents.get(id).is_none());
    }
    #[test]
    fn sun_shadow_population_changes_are_local_to_admitted_cascades() {
        let cascades = separated_shadow_cascades();
        let near = shadow_key(1, 1, 0);
        let far = shadow_key(2, 2, 0);
        let remote = shadow_key(3, 3, 0);
        let mut caches = [
            shadow_population(&[(near, false)], None),
            shadow_population(&[(far, false)], None),
        ];
        let mut probe_frame = |candidates: &[(SunShadowCasterKey, DVec3, bool)], epoch| {
            let mut probes: [SunShadowCasterProbe; 2] =
                std::array::from_fn(|_| SunShadowCasterProbe::default());
            for &(key, center, admitted) in candidates {
                if !admitted {
                    continue;
                }
                let mask = sun_shadow_cascade_mask(&cascades, center, 1.0);
                for i in 0..2 {
                    if mask & (1 << i) != 0 {
                        probes[i].observe(&mut caches[i], key, false, epoch);
                    }
                }
            }
            (0..2).fold(0_u8, |mask, i| {
                mask | (u8::from(!probes[i].matches(&caches[i], None)) << i)
            })
        };
        let base = [
            (near, cascades[0].center_ecef, true),
            (far, cascades[1].center_ecef, true),
        ];
        assert_eq!(
            probe_frame(&[base[1], (remote, DVec3::Y * 100_000.0, true), base[0]], 1),
            0,
            "distant streaming must not invalidate either map"
        );
        assert_eq!(
            probe_frame(&[(near, cascades[0].center_ecef, false), base[1]], 2),
            1,
            "detail/horizon admission removal must invalidate near only"
        );
        assert_eq!(
            probe_frame(&[base[0], (far, cascades[1].center_ecef, false)], 3),
            2,
            "detail/horizon admission removal must invalidate far only"
        );
        assert_eq!(
            probe_frame(
                &[
                    (shadow_key(1, 9, 0), cascades[0].center_ecef, true),
                    base[1]
                ],
                4
            ),
            1
        );
        assert_eq!(probe_frame(&base, 5), 0);
    }
    #[test]
    fn sun_shadow_cache_uses_rendered_support_until_projection_refresh() {
        let rendered = separated_shadow_cascades();
        let mut desired = rendered;
        desired[0].center_ecef.x += 0.003;
        let point = DVec3::new(100.002, 0.0, 0.0);
        assert_eq!(sun_shadow_cascade_mask(&rendered, point, 0.0), 0);
        assert_eq!(sun_shadow_cascade_mask(&desired, point, 0.0), 1);
        assert!(!sun_shadow_projection_requires_refresh(
            &rendered[0],
            &desired[0]
        ));
        let cached = [Some(rendered[0]), Some(rendered[1])];
        assert_eq!(
            select_sun_shadow_updates(&cached, &desired, 0, true, 0, false),
            0
        );
        assert_eq!(
            select_sun_shadow_updates(&cached, &desired, 1, true, 0, false),
            1,
            "using desired membership too early would spuriously refresh"
        );
    }
    #[test]
    fn sun_shadow_landmark_pose_only_invalidates_maps_with_tagged_casters() {
        let a = (shadow_key(1, 1, 0), false);
        let b = (shadow_key(2, 2, 0), true);
        let mut ordinary = shadow_population(&[a], None);
        let mut landmark = shadow_population(&[b], None);
        let delta = Some(DMat4::from_translation(DVec3::X * 200.0));
        assert!(population_matches(&mut ordinary, &[a], 1, delta));
        assert!(!population_matches(&mut landmark, &[b], 1, delta));
        let (center, radius) = landmark_aware_chunk_bounds(DVec3::ZERO, 3.0, true, delta);
        assert_eq!(center, DVec3::X * 100.0);
        assert_eq!(radius, 103.0);
        assert!(center.distance(DVec3::ZERO) + 3.0 <= radius);
        assert!(center.distance(DVec3::X * 200.0) + 3.0 <= radius);
        assert_eq!(
            landmark_aware_chunk_bounds(DVec3::ZERO, 3.0, false, delta),
            (DVec3::ZERO, 3.0)
        );
        let mut moved = shadow_population(&[b], delta);
        assert!(population_matches(&mut moved, &[b], 2, delta));
        assert!(!population_matches(&mut moved, &[b], 3, None));
    }
    #[test]
    fn sun_shadow_capacity_limits_cannot_make_dropped_population_look_current() {
        let a = (shadow_key(1, 1, 0), false);
        let b = (shadow_key(2, 2, 0), false);
        let mut capped = shadow_population(&[a], None);
        assert!(!population_matches(&mut capped, &[a, b], 1, None));
        assert!(!population_matches(&mut capped, &[b, a], 2, None));
        assert!(population_matches(&mut capped, &[a], 3, None));
        let mut complete = shadow_population(&[a, b], None);
        assert!(population_matches(&mut complete, &[b, a], 4, None));
    }
    #[test]
    fn receiver_escape_admits_new_offscreen_casters_before_certifying_a_full_map() {
        let cascade = SunShadowCascade {
            light_view_proj: DMat4::IDENTITY,
            center_ecef: DVec3::ZERO,
            right: DVec3::Z,
            up: DVec3::Y,
            forward: -DVec3::X,
            radius_m: 20.0,
            depth_extent_m: 1_000.0,
            split_far_m: 10.0,
        };
        let desired = [cascade; SUN_SHADOW_CASCADES];
        let rendered = desired.map(Some);
        let mut supports = desired.map(|cascade| {
            ReceiverSupport::build(&cascade, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0)
        });
        let mut recovery = [None; SUN_SHADOW_CASCADES];
        // A caster along the Sun ray lies outside the old view but shadows a
        // receiver exposed by the turn. A full map must include it immediately.
        let caster = DVec3::new(500.0, 0.0, 5.0);
        let eligible = sun_shadow_cascade_mask(&desired, caster, 0.25);
        assert_eq!(eligible, 3);
        assert_eq!(
            sun_shadow_receiver_mask(&supports, caster, 0.25, None, 0.0, eligible),
            0
        );
        let turned = DMat4::from_rotation_y(std::f64::consts::PI);
        let plan = plan_sun_shadow_receivers(
            &rendered,
            &supports,
            &mut recovery,
            &desired,
            DVec3::ZERO,
            turned,
            1.0,
            1.0,
            1,
        );
        let scheduled = select_sun_shadow_updates(&rendered, &desired, 0, true, 1, false);
        assert_eq!(scheduled, 0);
        assert_eq!(plan.forced_refresh_mask, 3);
        assert!(plan.supports.iter().all(Option::is_none));
        assert_eq!(
            sun_shadow_receiver_mask(&plan.supports, caster, 0.25, None, 0.0, eligible),
            3
        );
        assert!(supports.iter().all(Option::is_some));
        commit_sun_shadow_receivers(
            &mut supports,
            &mut recovery,
            plan,
            scheduled | plan.forced_refresh_mask,
        );
        assert!(supports.iter().all(Option::is_none));
        assert!(recovery.iter().all(Option::is_some));
    }

    #[test]
    fn receiver_recovery_holds_full_maps_through_turns_and_reenters_each_normal_slot() {
        let cascade = SunShadowCascade {
            light_view_proj: DMat4::IDENTITY,
            center_ecef: DVec3::ZERO,
            right: DVec3::Z,
            up: DVec3::Y,
            forward: -DVec3::X,
            radius_m: 20.0,
            depth_extent_m: 1_000.0,
            split_far_m: 10.0,
        };
        let desired = [cascade; SUN_SHADOW_CASCADES];
        let rendered = desired.map(Some);
        let initial_support = desired.map(|cascade| {
            ReceiverSupport::build(&cascade, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0)
        });
        let mut supports = initial_support;
        let mut recovery = [None; SUN_SHADOW_CASCADES];
        for frame in 1..=16 {
            let view = DMat4::from_rotation_y(if frame % 2 == 0 {
                0.0
            } else {
                std::f64::consts::PI
            });
            let plan = plan_sun_shadow_receivers(
                &rendered,
                &supports,
                &mut recovery,
                &desired,
                DVec3::ZERO,
                view,
                1.0,
                1.0,
                frame,
            );
            assert_eq!(plan.forced_refresh_mask, if frame == 1 { 3 } else { 0 });
            assert_eq!(plan.reentry_dirty_mask, 0);
            assert!(plan.supports.iter().all(Option::is_none));
            commit_sun_shadow_receivers(
                &mut supports,
                &mut recovery,
                plan,
                plan.forced_refresh_mask,
            );
        }
        for frame in 17..=31 {
            let plan = plan_sun_shadow_receivers(
                &rendered,
                &supports,
                &mut recovery,
                &desired,
                DVec3::ZERO,
                DMat4::IDENTITY,
                1.0,
                1.0,
                frame,
            );
            assert_eq!(plan.forced_refresh_mask, 0);
            let mask = select_sun_shadow_updates(
                &rendered,
                &desired,
                plan.reentry_dirty_mask,
                true,
                frame,
                false,
            );
            assert_eq!(
                mask,
                match frame {
                    24 => 1,
                    31 => 2,
                    _ => 0,
                }
            );
            commit_sun_shadow_receivers(&mut supports, &mut recovery, plan, mask);
            assert_eq!(supports[0].is_some(), frame >= 24);
            assert_eq!(supports[1].is_some(), frame >= 31);
        }
        assert!(recovery.iter().all(Option::is_none));
        // Recovery must restore the original steady-view admission, including
        // upstream casters, rejected side geometry and conservative bounds.
        for caster in [
            DVec3::new(500.0, 0.0, -5.0),
            DVec3::new(500.0, 0.0, 5.0),
            DVec3::new(500.0, 20.0, -5.0),
        ] {
            for radius in [0.0, 0.25, 10.0] {
                assert_eq!(
                    sun_shadow_receiver_mask(&supports, caster, radius, None, 0.0, 3),
                    sun_shadow_receiver_mask(&initial_support, caster, radius, None, 0.0, 3),
                );
            }
        }
    }

    #[test]
    fn receiver_reentry_probe_resets_on_translation_and_invalid_projection() {
        let cascade = SunShadowCascade {
            light_view_proj: DMat4::IDENTITY,
            center_ecef: DVec3::ZERO,
            right: DVec3::Z,
            up: DVec3::Y,
            forward: -DVec3::X,
            radius_m: 20.0,
            depth_extent_m: 1_000.0,
            split_far_m: 10.0,
        };
        let desired = [cascade; SUN_SHADOW_CASCADES];
        let rendered = desired.map(Some);
        let supports = [None; SUN_SHADOW_CASCADES];
        let initial_probe =
            ReceiverSupport::build(&cascade, DVec3::ZERO, DMat4::IDENTITY, 1.0, 1.0);
        let mut recovery = [Some(SunShadowReceiverRecovery {
            probe: initial_probe,
            stable_since: 0,
        }); SUN_SHADOW_CASCADES];
        let moved = DVec3::Y * 3.0;
        let plan = plan_sun_shadow_receivers(
            &rendered,
            &supports,
            &mut recovery,
            &desired,
            moved,
            DMat4::IDENTITY,
            1.0,
            1.0,
            8,
        );
        assert_eq!(plan.reentry_dirty_mask, 0);
        assert!(plan.supports.iter().all(Option::is_none));
        assert!(
            recovery
                .iter()
                .all(|state| state.unwrap().stable_since == 8)
        );
        let plan = plan_sun_shadow_receivers(
            &rendered,
            &supports,
            &mut recovery,
            &desired,
            moved,
            DMat4::IDENTITY,
            f64::NAN,
            1.0,
            16,
        );
        assert_eq!(plan.reentry_dirty_mask, 0);
        assert!(plan.supports.iter().all(Option::is_none));
        assert!(recovery.iter().all(|state| state.unwrap().probe.is_none()));
        let plan = plan_sun_shadow_receivers(
            &rendered,
            &supports,
            &mut recovery,
            &desired,
            moved,
            DMat4::IDENTITY,
            1.0,
            1.0,
            17,
        );
        assert_eq!(plan.reentry_dirty_mask, 0);
        let plan = plan_sun_shadow_receivers(
            &rendered,
            &supports,
            &mut recovery,
            &desired,
            moved,
            DMat4::IDENTITY,
            1.0,
            1.0,
            25,
        );
        assert_eq!(plan.reentry_dirty_mask, 3);
        assert_eq!(plan.forced_refresh_mask, 0);
    }

    #[test]
    fn sun_shadow_per_cascade_dirty_state_keeps_update_cadence_and_clears_removed_player() {
        let desired = separated_shadow_cascades();
        let rendered = desired.map(Some);
        for frame in 0..16 {
            let eligible = match frame % 8 {
                0 | 2 | 4 | 6 => 1,
                7 => 2,
                _ => 0,
            };
            let possible = select_sun_shadow_updates(&rendered, &desired, 3, true, frame, false);
            assert_eq!(possible, eligible);
            for dirty in 0..4 {
                assert_eq!(
                    select_sun_shadow_updates(&rendered, &desired, dirty, true, frame, false),
                    dirty & eligible
                );
            }
            let mut cached = SunShadowCasterPopulation {
                had_player: true,
                ..Default::default()
            };
            assert_eq!(
                select_sun_shadow_updates(&rendered, &desired, 0, true, frame, cached.had_player),
                eligible & 1,
                "removal must clear on the next existing near slot"
            );
            cached.had_player = false;
            assert_eq!(
                select_sun_shadow_updates(&rendered, &desired, 0, true, frame, cached.had_player),
                0
            );
            assert_eq!(
                select_sun_shadow_updates(&rendered, &desired, 0, false, frame, false),
                3
            );
            for mask in 0..4 {
                assert_eq!(
                    sun_shadow_cascade_mask_for_updates(&desired, DVec3::ZERO, 1.0, mask),
                    1 & mask
                );
            }
        }
    }

    fn ranged_chunk(indices_u16: bool, ranges: Vec<RenderIndexRange>) -> ChunkGpu {
        ChunkGpu {
            detail: None,
            detail_visible: std::cell::Cell::new(false),
            allocation: ArenaAllocation {
                page: 0,
                vertex_offset: 120,
                vertex_bytes: 240,
                index_offset: 48,
                index_bytes: 96,
            },
            vertex_bytes: 240,
            index_bytes: 96,
            index_count: ranges
                .last()
                .map_or(24, |range| range.first_index + range.index_count),
            ranges,
            material_ranges: Vec::new(),
            shadow: None,
            indices_u16,
            packed_vertices: true,
            model: DMat4::IDENTITY,
            construction_height_phase: 0.0,
            axes: [DVec3::X, DVec3::Y, DVec3::Z],
            normal_parameters: [1.0; 4],
            bound_center: DVec3::ZERO,
            bound_radius: 20_000.0,
            bound_box: None,
            has_calibration_landmark: false,
            has_fragment_feedback: false,
            has_rare_surface: false,
            is_terrain_only: false,
            arch_only: false,
            chunk_uid: 0,
            terrain_atlas_eligible: false,
            is_water_batch: false,
            is_deep_open_ocean_batch: false,
            is_waterfall_batch: false,
            water_altitude_m: 0.0,
            water_area_m2: 0.0,
        }
    }

    #[test]
    fn waterfall_batch_detection_separates_face_7_from_water_surface() {
        let water_v = SurfaceVertex {
            pos: [0.0, 0.0, 0.0],
            face_ao: 2 | (u32::from(vearth_gen::material::WATER) << 5),
            rgba: [40, 100, 130, 128],
        };
        let waterfall_v = SurfaceVertex {
            pos: [0.0, 0.0, 0.0],
            face_ao: vearth_core::mesh::encode_surface_normal(
                7 | (1 << 3) | (u32::from(vearth_gen::material::WATER) << 5),
                [0.0, 0.0, 1.0],
            ),
            rgba: [128, 128, 42, 255],
        };
        let water_verts = TerrainVertices::Full(vec![water_v; 6]);
        let waterfall_verts = TerrainVertices::Full(vec![waterfall_v; 6]);
        assert!(is_water_surface_batch(&water_verts, false));
        assert!(!is_waterfall_surface_batch(&water_verts, false));
        assert!(!is_water_surface_batch(&waterfall_verts, false));
        assert!(is_waterfall_surface_batch(&waterfall_verts, false));
    }
    #[test]
    fn material_census_matches_actual_culled_and_coalesced_ranges() {
        let tagged_window = u32::from(vearth_gen::landmarks::CALIBRATION_MATERIAL_FLAG | 15) << 5;
        let vertices = [tagged_window, 12 << 5, 3 << 5, 18 << 5]
            .into_iter()
            .flat_map(|face_ao| {
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(|pos| SurfaceVertex {
                    pos,
                    face_ao,
                    rgba: [80, 90, 100, 255],
                })
            })
            .collect::<Vec<_>>();
        let mut ranges = [0, 6, 9]
            .into_iter()
            .map(|first_index| render_range(first_index, DVec3::ZERO, 1.0))
            .collect::<Vec<_>>();
        ranges[1].index_count = 3;
        ranges[2].index_count = 3;
        let packed = vertices
            .iter()
            .copied()
            .map(PackedSurfaceVertex::try_from_full)
            .collect::<Option<Vec<_>>>()
            .unwrap();
        for vertices in [
            TerrainVertices::Full(vertices),
            TerrainVertices::Packed(packed),
        ] {
            for indices in [
                TerrainIndices::U16((0..12).collect()),
                TerrainIndices::U32((0..12).collect()),
            ] {
                let mut chunk = ranged_chunk(true, ranges.clone());
                chunk.material_ranges = material_range_counts(&vertices, &indices, &ranges);
                let mut draws = Vec::new();
                append_world_draw_ranges(&mut draws, &chunk, 0, false, true, |range| {
                    range.first_index != 6
                });
                let counts = submitted_material_indices(&draws);
                assert_eq!(counts.total(), 9);
                assert_eq!(counts.0[15], 3);
                assert_eq!(counts.0[12], 3);
                assert_eq!(counts.0[3], 0);
                assert_eq!(counts.0[18], 3);
                draws.clear();
                append_world_draw_ranges(&mut draws, &chunk, 0, false, true, |_| true);
                assert_eq!(draws.len(), 1);
                assert_eq!(submitted_material_indices(&draws).total(), 12);
                assert_eq!(submitted_material_indices(&draws).0[3], 3);
                chunk.ranges.clear();
                chunk.material_ranges = material_range_counts(&vertices, &indices, &[]);
                let mut whole = Vec::new();
                append_world_draw_ranges(&mut whole, &chunk, 0, true, false, |_| true);
                assert_eq!(submitted_material_indices(&whole).total(), 12);
            }
        }
    }

    #[test]
    fn opaque_world_eligibility_retains_every_transition_and_special_path() {
        for packed in [false, true] {
            let mut chunk = ranged_chunk(true, Vec::new());
            chunk.packed_vertices = packed;
            for calibration in [false, true] {
                chunk.has_calibration_landmark = calibration;
                for feedback in [false, true] {
                    chunk.has_fragment_feedback = feedback;
                    for fade in [
                        f32::NAN,
                        f32::NEG_INFINITY,
                        -1.0,
                        -0.5,
                        -0.0,
                        0.0,
                        0.5,
                        f32::from_bits(1.0f32.to_bits() - 1),
                        1.0,
                        f32::from_bits(1.0f32.to_bits() + 1),
                        f32::INFINITY,
                    ] {
                        assert_eq!(
                            opaque_world_eligible(&chunk, fade),
                            fade == 1.0 && !calibration && !feedback
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn opaque_world_batches_preserve_the_original_indirect_command_stream() {
        let chunks: Vec<_> = (0..32)
            .map(|i| {
                let mut chunk = ranged_chunk(
                    i & 1 == 0,
                    vec![
                        render_range(0, DVec3::ZERO, 1.0),
                        render_range(6, DVec3::ZERO, 1.0),
                        render_range(12, DVec3::ZERO, 1.0),
                    ],
                );
                chunk.packed_vertices = i & 2 == 0;
                chunk.has_calibration_landmark = i % 11 == 0;
                chunk.has_fragment_feedback = i % 7 == 0;
                chunk.has_rare_surface = i % 5 == 0;
                chunk.allocation.page = i % 3;
                chunk.allocation.vertex_offset =
                    (i as u64 + 1) * if chunk.packed_vertices { 12 } else { 20 };
                chunk.allocation.index_offset = (i as u64 + 1) * 8;
                chunk
            })
            .collect();
        for mask in 0..256u32 {
            let mut grouped = BTreeMap::new();
            // Unsorted source order makes the existing ordered group policy
            // observable independently of the new contiguous-run builder.
            for i in (0..32).map(|n| (n * 13) % 32) {
                let chunk = &chunks[i];
                let fade = if mask & (1 << (i % 8)) != 0 {
                    1.0
                } else {
                    -0.5
                };
                let opaque = opaque_world_eligible(chunk, fade);
                let spec = if opaque && !chunk.has_calibration_landmark && !chunk.has_rare_surface {
                    if chunk.is_terrain_only {
                        WorldSurfaceSpec::TerrainOnly
                    } else if chunk.arch_only {
                        WorldSurfaceSpec::ArchOnly
                    } else {
                        WorldSurfaceSpec::General
                    }
                } else {
                    WorldSurfaceSpec::General
                };
                let key = (
                    chunk.has_calibration_landmark,
                    chunk.has_rare_surface,
                    spec,
                    chunk.packed_vertices,
                    chunk.indices_u16,
                    chunk.allocation.page,
                );
                append_world_draw_ranges(
                    grouped.entry(key).or_insert_with(Vec::new),
                    chunk,
                    i as u32,
                    chunk.has_calibration_landmark,
                    opaque,
                    |range| range.first_index != 6,
                );
            }
            let mut expected_commands = Vec::new();
            let mut expected_flags = Vec::new();
            let mut expected_keys = Vec::new();
            for (&key, draws) in &grouped {
                let (_, _, _, packed, indices_u16, _) = key;
                let stride = if packed { 12 } else { 20 };
                let index_stride = if indices_u16 { 2 } else { 4 };
                for draw in draws {
                    expected_commands.push(wgpu::util::DrawIndexedIndirectArgs {
                        index_count: draw.index_count,
                        instance_count: 1,
                        first_index: (draw.chunk.allocation.index_offset / index_stride) as u32
                            + draw.first_index,
                        base_vertex: (draw.chunk.allocation.vertex_offset / stride) as i32
                            + draw.base_vertex,
                        first_instance: draw.slot,
                    });
                    expected_flags.push(draw.opaque_pipeline);
                    expected_keys.push(key);
                }
            }
            let expected_opaque: u64 = expected_commands
                .iter()
                .zip(&expected_flags)
                .filter(|(_, opaque)| **opaque)
                .map(|(c, _)| u64::from(c.index_count))
                .sum();
            let (commands, _, batches, opaque_indices) =
                build_world_indirect_batches(grouped, expected_commands.len(), 20, 12, DVec3::ZERO);
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&commands),
                bytemuck::cast_slice::<_, u8>(&expected_commands)
            );
            assert_eq!(opaque_indices, expected_opaque);
            assert!(batches.len() <= commands.len());
            let mut end = 0;
            for (i, batch) in batches.iter().enumerate() {
                assert_eq!(batch.command_start, end);
                end += batch.command_count as usize;
                let key = (
                    batch.landmark,
                    batch.rare_surfaces,
                    batch.spec,
                    batch.packed,
                    batch.indices_u16,
                    batch.page,
                );
                assert!(
                    expected_keys[batch.command_start..end]
                        .iter()
                        .all(|k| *k == key)
                );
                assert!(
                    expected_flags[batch.command_start..end]
                        .iter()
                        .all(|flag| *flag == batch.opaque)
                );
                assert!(!batch.landmark || !batch.opaque);
                if i > 0 {
                    let previous = &batches[i - 1];
                    let previous_key = (
                        previous.landmark,
                        previous.rare_surfaces,
                        previous.spec,
                        previous.packed,
                        previous.indices_u16,
                        previous.page,
                    );
                    if previous_key == key {
                        assert_ne!(previous.opaque, batch.opaque);
                    }
                }
            }
            assert_eq!(end, commands.len());
        }
    }

    #[test]
    fn opaque_world_contiguous_runs_do_not_reorder_alternating_coverage() {
        let chunk = ranged_chunk(false, Vec::new());
        for flags in [
            vec![],
            vec![true],
            vec![false; 8],
            vec![true; 8],
            vec![true, false, true, false, true, false, true, false],
            vec![true, true, false, false, true],
        ] {
            let mut draws = Vec::new();
            for (slot, opaque) in flags.iter().copied().enumerate() {
                append_world_draw_ranges(&mut draws, &chunk, slot as u32, false, opaque, |_| true);
            }
            let mut grouped = BTreeMap::new();
            grouped.insert(
                (false, false, WorldSurfaceSpec::General, true, false, 0),
                draws,
            );
            let (commands, _, batches, opaque_indices) =
                build_world_indirect_batches(grouped, flags.len(), 20, 12, DVec3::ZERO);
            assert_eq!(
                commands
                    .iter()
                    .map(|c| c.first_instance)
                    .collect::<Vec<_>>(),
                (0..flags.len() as u32).collect::<Vec<_>>()
            );
            assert_eq!(
                batches.len(),
                flags
                    .iter()
                    .enumerate()
                    .filter(|(i, flag)| *i == 0 || flags[*i - 1] != **flag)
                    .count()
            );
            assert_eq!(
                opaque_indices,
                24 * flags.iter().filter(|flag| **flag).count() as u64
            );
        }
    }

    fn render_range(first_index: u32, center: DVec3, radius_m: f64) -> RenderIndexRange {
        RenderIndexRange {
            first_index,
            index_count: 6,
            bounds: crate::prepared_render::RenderBounds {
                center_ecef: center.to_array(),
                radius_m,
            },
        }
    }
    #[test]
    fn render_ranges_cull_only_rejected_spans_and_share_the_parent_model() {
        let projection =
            glam::dcamera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.6, 0.05);
        let planes = frustum_planes(&projection);
        let camera = DVec3::new(6_378_137.0, 100.0, -70.0);
        for indices_u16 in [false, true] {
            let chunk = ranged_chunk(
                indices_u16,
                vec![
                    render_range(0, camera + DVec3::new(0.0, 0.0, -100.0), 2.0),
                    render_range(6, camera + DVec3::new(1000.0, 0.0, -100.0), 2.0),
                    render_range(12, camera + DVec3::new(10.0, 0.0, -100.0), 2.0),
                    // A large triangle may cross the grouping cut: its complete
                    // bound keeps it even when its center is outside the frustum.
                    render_range(18, camera + DVec3::new(1000.0, 0.0, -100.0), 1100.0),
                ],
            );
            let mut draws = Vec::new();
            append_world_draw_ranges(&mut draws, &chunk, 31, false, false, |range| {
                sphere_visible(
                    &planes,
                    DVec3::from_array(range.bounds.center_ecef) - camera,
                    range.bounds.radius_m,
                )
            });
            assert_eq!(
                draws
                    .iter()
                    .map(|draw| (draw.first_index, draw.index_count))
                    .collect::<Vec<_>>(),
                [(0, 6), (12, 12)]
            );
            assert!(draws.iter().all(|draw| draw.slot == 31
                && draw.base_vertex == 0
                && std::ptr::eq(draw.chunk, &chunk)));
            assert_eq!(draws.iter().map(|draw| draw.index_count).sum::<u32>(), 18);
            let mut all = Vec::new();
            append_world_draw_ranges(&mut all, &chunk, 31, false, false, |_| true);
            assert_eq!(all.len(), 1);
            assert_eq!((all[0].first_index, all[0].index_count), (0, 24));
            let mut none = Vec::new();
            append_world_draw_ranges(&mut none, &chunk, 31, false, false, |_| false);
            assert!(none.is_empty());
        }
    }
    #[test]
    fn render_ranges_keep_unsplit_calibration_batches_and_never_merge_parent_slots() {
        let mut legacy = ranged_chunk(false, Vec::new());
        legacy.has_calibration_landmark = true;
        let split = ranged_chunk(true, vec![render_range(0, DVec3::ZERO, 1.0)]);
        let mut draws = Vec::new();
        append_world_draw_ranges(&mut draws, &legacy, 7, true, false, |_| {
            panic!("unsplit bounds were already admitted")
        });
        append_world_draw_ranges(&mut draws, &split, 8, false, false, |_| true);
        assert_eq!(draws.len(), 2);
        assert_eq!(
            (draws[0].slot, draws[0].first_index, draws[0].index_count),
            (7, 0, 24)
        );
        assert!(draws[0].landmark_pipeline);
        assert_eq!(
            (draws[1].slot, draws[1].first_index, draws[1].index_count),
            (8, 0, 6)
        );
        assert!(!draws[1].landmark_pipeline);
    }
    #[test]
    fn render_ranges_shadow_culling_uses_each_actual_layer_without_changing_parent_identity() {
        let layers = separated_shadow_cascades();
        let chunk = ranged_chunk(
            false,
            vec![
                render_range(0, layers[0].center_ecef, 1.0),
                render_range(6, layers[1].center_ecef, 1.0),
                render_range(12, DVec3::Y * 20_000.0, 1.0),
                render_range(18, DVec3::X * 5000.0, 5001.0),
            ],
        );
        let mut layers_draws: [Vec<WorldDrawRange<'_>>; 2] = std::array::from_fn(|_| Vec::new());
        for (cascade, draws) in layers_draws.iter_mut().enumerate() {
            append_world_draw_ranges(draws, &chunk, 4, false, false, |range| {
                sun_shadow_cascade_mask_for_updates(
                    &layers,
                    DVec3::from_array(range.bounds.center_ecef),
                    range.bounds.radius_m,
                    1 << cascade,
                ) != 0
            });
        }
        assert_eq!(
            layers_draws[0]
                .iter()
                .map(|draw| (draw.first_index, draw.index_count))
                .collect::<Vec<_>>(),
            [(0, 6), (18, 6)]
        );
        assert_eq!(
            layers_draws[1]
                .iter()
                .map(|draw| (draw.first_index, draw.index_count))
                .collect::<Vec<_>>(),
            [(6, 6), (18, 6)]
        );
        assert!(layers_draws.iter().flatten().all(|draw| draw.slot == 4));
        let parent = (shadow_key(3, 7, 0), false);
        let mut cache = shadow_population(&[parent], None);
        assert!(population_matches(&mut cache, &[parent], 1, None));
        assert!(!population_matches(
            &mut cache,
            &[(shadow_key(3, 8, 0), false)],
            2,
            None
        ));
    }
    #[test]
    fn render_ranges_cover_camera_relative_roundoff_at_large_distances() {
        let range = render_range(0, DVec3::new(6_378_137.125, 12.34, -98.76), 0.05);
        let center = DVec3::from_array(range.bounds.center_ecef);
        let mut unpadded_failures = 0;
        for camera in [
            center + DVec3::new(10.0, 20.0, -30.0),
            DVec3::new(-6_378_137.0, 5_432_198.0, -3_456_789.0),
            DVec3::new(-1.0e9, 2.0e9, -3.0e9),
        ] {
            let (actual_center, radius) = render_range_bounds(&range, camera);
            assert_eq!(
                (actual_center, radius),
                camera_relative_render_bounds(center, range.bounds.radius_m, camera)
            );
            assert_eq!(actual_center, center);
            assert!(radius >= range.bounds.radius_m);
            for direction in [
                DVec3::ZERO,
                DVec3::X,
                -DVec3::X,
                DVec3::Y,
                -DVec3::Y,
                DVec3::Z,
                -DVec3::Z,
            ] {
                let relative_vertex = center + direction * range.bounds.radius_m - camera;
                let projected_f32 = relative_vertex.as_vec3().as_dvec3();
                let distance = projected_f32.distance(center - camera);
                unpadded_failures += usize::from(distance > range.bounds.radius_m);
                assert!(
                    distance <= radius,
                    "camera-relative conversion escaped the tight range"
                );
            }
        }
        assert!(
            unpadded_failures > 0,
            "fixture must exercise actual f32 translation loss"
        );
    }

    #[test]
    fn tight_parent_bounds_cover_camera_relative_models_and_landmark_union() {
        use crate::prepared_render::{pack_surface_cell, test_surface};
        use vearth_core::{cell::ChunkAddr, cubesphere::Face, frame::ChunkFrame};
        for face in 0..6 {
            for level in [0, 17, 30] {
                let cell = CellId {
                    face: Face(face),
                    level,
                    i: (1 << level) - 1,
                    j: 0,
                };
                for large in [false, true] {
                    let mut source = test_surface(cell);
                    source.batches[0].addr.k = -3;
                    let factor = if large { 1.0e6 } else { 1.0 };
                    for (i, vertex) in source.batches[0].mesh.vertices.iter_mut().enumerate() {
                        vertex.pos = [
                            (i as f32 * 0.0625 - 0.25) * factor,
                            (i as f32 * 0.03125 + 0.5) * factor,
                            (i as f32 * 0.125 - 0.375) * factor,
                        ];
                        if i % 2 == 0 {
                            vertex.face_ao |= 128 << 5;
                        }
                    }
                    let vertices = source.batches[0].mesh.vertices.clone();
                    let prepared = pack_surface_cell(source).unwrap();
                    let chunk = &prepared.chunks[0];
                    let frame = ChunkFrame::of(ChunkAddr { cell, k: -3 });
                    let model = frame.model_matrix();
                    let delta = DMat4::from_translation(DVec3::new(100.25, -200.125, 300.5))
                        * DMat4::from_rotation_z(0.3);
                    for landmark in [None, Some(delta)] {
                        let (center, radius) = landmark_aware_chunk_bounds(
                            DVec3::from_array(chunk.bounds.center_ecef),
                            chunk.bounds.radius_m,
                            chunk.has_calibration_landmark,
                            landmark,
                        );
                        for camera in [
                            frame.origin + DVec3::new(10.0, 20.0, -30.0),
                            -frame.origin,
                            DVec3::new(-1.0e9, 2.0e9, -3.0e9),
                        ] {
                            let projection_padding =
                                camera_relative_render_padding(center, radius, camera);
                            let (_, radius) = camera_relative_render_bounds(center, radius, camera);
                            for vertex in &vertices {
                                let mut actual_model = if vertex.face_ao & (128 << 5) != 0 {
                                    landmark.map_or(model, |delta| delta * model)
                                } else {
                                    model
                                };
                                actual_model.w_axis -= camera.extend(0.0);
                                let actual = glam::Mat4::from_cols_array(
                                    &actual_model.to_cols_array().map(|value| value as f32),
                                )
                                .transform_point3(glam::Vec3::from_array(vertex.pos))
                                .as_dvec3();
                                assert!(
                                    actual.distance(center - camera) <= radius,
                                    "{cell:?} large={large}: rounded model escaped parent bound"
                                );
                                if landmark.is_none() {
                                    let bounds = RenderBoxGpu::new(&frame, chunk.local_bounds);
                                    for i in 0..32 {
                                        let normal = DVec3::new(
                                            (i as f64 * 0.7).sin(),
                                            (i as f64 * 0.3).cos(),
                                            (i as f64 * 1.1).sin(),
                                        )
                                        .normalize();
                                        assert!(
                                            normal.dot(actual - (center - camera)).abs()
                                                <= bounds.support(normal, projection_padding),
                                            "{cell:?} large={large}: rounded vertex escaped box support"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn render_box_rejects_flat_offscreen_geometry_inside_its_sphere() {
        use crate::prepared_render::{pack_surface_cell, test_surface};
        let cell = CellId {
            face: vearth_core::cubesphere::Face(4),
            level: 13,
            i: 7530,
            j: 4449,
        };
        let mut source = test_surface(cell);
        source.batches[0].mesh.vertices = [
            [0.0, 0.0, 0.0],
            [32.0, 0.0, 0.0],
            [32.0, 0.0, 32.0],
            [0.0, 0.0, 32.0],
        ]
        .into_iter()
        .map(|pos| SurfaceVertex {
            pos,
            face_ao: 2,
            rgba: [30, 40, 50, 255],
        })
        .collect();
        source.batches[0].mesh.indices = vec![0, 1, 2, 0, 2, 3];
        let vertices = source.batches[0].mesh.vertices.clone();
        let chunk = &pack_surface_cell(source).unwrap().chunks[0];
        let frame = ChunkFrame::of(ChunkAddr { cell, k: 0 });
        let camera = crate::camera::Camera {
            lat: 52.369_f64.to_radians(),
            lon: 4.908_f64.to_radians(),
            alt_m: 250.0,
            heading: 90_f64.to_radians(),
            pitch: 55_f64.to_radians(),
            fov_y: 55_f64.to_radians(),
            aspect: 1600.0 / 909.0,
        };
        let projection = glam::dcamera::rh::proj::directx::perspective_infinite_reverse(
            camera.fov_y,
            camera.aspect,
            0.05,
        );
        let planes = frustum_planes(&(projection * camera.view_rotation()));
        let center = DVec3::from_array(chunk.bounds.center_ecef);
        let relative = center - camera.eye_ecef();
        let padding =
            camera_relative_render_padding(center, chunk.bounds.radius_m, camera.eye_ecef());
        let bounds = RenderBoxGpu::new(&frame, chunk.local_bounds);
        assert!(sphere_visible(
            &planes,
            relative,
            chunk.bounds.radius_m + padding
        ));
        assert!(!bounds.visible(&planes, relative, padding));
        assert!(planes.iter().any(|(normal, offset)| {
            vertices.iter().all(|vertex| {
                normal.dot(
                    frame.local_to_ecef(DVec3::from_array(vertex.pos.map(f64::from)))
                        - camera.eye_ecef(),
                ) + offset
                    < -400.0
            })
        }));
        // Moving one source vertex into view must expand the source box;
        // the sphere regression cannot justify dropping an entire owner.
        let inside = camera.eye_ecef() + camera.forward_ecef() * 500.0;
        let mut source = test_surface(cell);
        source.batches[0].mesh.vertices[0].pos = frame.ecef_to_local(inside).as_vec3().to_array();
        let chunk = &pack_surface_cell(source).unwrap().chunks[0];
        let center = DVec3::from_array(chunk.bounds.center_ecef);
        let padding =
            camera_relative_render_padding(center, chunk.bounds.radius_m, camera.eye_ecef());
        assert!(RenderBoxGpu::new(&frame, chunk.local_bounds).visible(
            &planes,
            center - camera.eye_ecef(),
            padding
        ));
    }

    #[test]
    fn render_box_shadow_masks_use_exact_slabs_and_retained_projection() {
        let rendered = separated_shadow_cascades();
        let bounds = RenderBoxGpu {
            half_axes: [DVec3::X * 80.0, DVec3::Y * 0.25, DVec3::Z * 80.0],
            padding_m: 0.01,
        };
        let center = DVec3::Y * 150.0;
        let radius = 114.0;
        assert_eq!(
            sun_shadow_cascade_mask_for_updates(&rendered, center, radius, 3),
            1
        );
        assert_eq!(
            sun_shadow_box_mask_for_updates(&rendered, center, radius, Some(&bounds), 0.01, 3),
            0
        );
        let mut desired = rendered;
        desired[0].center_ecef.y += 100.0;
        assert_eq!(
            sun_shadow_box_mask_for_updates(&desired, center, radius, Some(&bounds), 0.01, 3),
            1
        );
        for mask in 0..4 {
            assert_eq!(
                sun_shadow_box_mask_for_updates(&rendered, center, radius, None, 0.01, mask),
                sun_shadow_cascade_mask_for_updates(&rendered, center, radius, mask)
            );
        }
        let bounds = RenderBoxGpu {
            half_axes: [
                DVec3::new(80.0, 20.0, 0.0),
                DVec3::new(-1.0, 4.0, 2.0),
                DVec3::new(8.0, 0.0, 70.0),
            ],
            padding_m: 0.01,
        };
        for center in [
            DVec3::ZERO,
            DVec3::new(100.0, 100.0, -500.0),
            DVec3::new(-100.0, -100.0, 100.0),
            DVec3::new(10_100.0, 100.0, 100.0),
        ] {
            let mask =
                sun_shadow_box_mask_for_updates(&rendered, center, 200.0, Some(&bounds), 0.01, 3);
            for x in [-1.0, 1.0] {
                for y in [-1.0, 1.0] {
                    for z in [-1.0, 1.0] {
                        let point = center
                            + bounds.half_axes[0] * x
                            + bounds.half_axes[1] * y
                            + bounds.half_axes[2] * z;
                        let point_mask =
                            sun_shadow_cascade_mask_for_updates(&rendered, point, 0.0, 3);
                        assert_eq!(mask & point_mask, point_mask);
                    }
                }
            }
        }
    }

    #[test]
    fn render_ranges_expand_command_capacity_without_spending_parent_admission_slots() {
        let count = MAX_RENDER_INDEX_RANGES;
        let chunk = ranged_chunk(
            false,
            (0..count)
                .map(|i| render_range(i as u32 * 6, DVec3::ZERO, 1.0))
                .collect(),
        );
        let admitted = admit_draws(MAX_DRAWS, 5);
        assert_eq!(admitted.world, MAX_DRAWS - 5);
        assert_eq!(admitted.dropped_world, 5);
        assert_eq!(admitted.player, 5);
        let mut draws = Vec::new();
        for slot in 0..admitted.world {
            append_world_draw_ranges(&mut draws, &chunk, slot as u32, false, false, |range| {
                range.first_index / 6 % 2 == 0
            });
        }
        assert_eq!(draws.len(), admitted.world * count.div_ceil(2));
        assert_eq!(draws.len(), admitted.world * MAX_COMMANDS_PER_PARENT);
        assert!(draws.len() <= MAX_WORLD_COMMANDS);
        assert!(draws.len() * SUN_SHADOW_CASCADES <= MAX_SHADOW_COMMANDS);
        assert_eq!(draws.last().unwrap().slot, admitted.world as u32 - 1);
        assert_eq!(
            sun_shadow_capacity(MAX_SHADOW_CHUNKS),
            (MAX_SHADOW_CHUNKS, 0)
        );
        assert_eq!(MAX_SHADOW_MODELS, MAX_DRAWS + 1);
    }

    #[test]
    fn render_ranges_command_bound_holds_for_every_small_visibility_pattern() {
        for count in 1..=12 {
            let chunk = ranged_chunk(
                false,
                (0..count)
                    .map(|i| render_range(i * 6, DVec3::ZERO, 1.0))
                    .collect(),
            );
            let mut maximum = 0;
            for mask in 0..(1u32 << count) {
                let mut draws = Vec::new();
                append_world_draw_ranges(&mut draws, &chunk, 7, false, false, |range| {
                    mask & (1 << (range.first_index / 6)) != 0
                });
                maximum = maximum.max(draws.len());
                assert!(draws.len() <= (count as usize).div_ceil(2));
                assert!(draws.iter().all(|draw| draw.slot == 7));
            }
            assert_eq!(maximum, (count as usize).div_ceil(2));
        }
    }

    #[test]
    fn shadow_subset_keeps_world_geometry_and_uses_the_actual_cascade_resolution() {
        let mut chunk = ranged_chunk(true, vec![render_range(0, DVec3::ZERO, 1.0)]);
        chunk.shadow = Some(ShadowIndexGpu {
            first_index: 6,
            index_count: 3,
            ranges: Vec::new(),
            max_deviation_m: 0.03125,
        });
        let mut layer = separated_shadow_cascades()[0];
        layer.radius_m = 96.0;
        assert!(shadow_proxy_resolved(layer.radius_m, 0.03125));
        let mut world = Vec::new();
        append_world_draw_ranges(&mut world, &chunk, 7, false, false, |_| true);
        assert_eq!((world[0].first_index, world[0].index_count), (0, 6));
        let mut far = Vec::new();
        append_shadow_draw_ranges(&mut far, &chunk, 7, &layer, |_| true);
        assert_eq!((far[0].first_index, far[0].index_count), (6, 3));
        // A future desired projection cannot change an already rendered layer's
        // proxy selection. Its actual radius remains the deciding scale.
        layer.radius_m -= 0.001;
        let mut near = Vec::new();
        append_shadow_draw_ranges(&mut near, &chunk, 7, &layer, |_| true);
        assert_eq!((near[0].first_index, near[0].index_count), (0, 6));
        assert!(
            world
                .iter()
                .chain(&far)
                .chain(&near)
                .all(|draw| draw.slot == 7
                    && draw.base_vertex == 0
                    && std::ptr::eq(draw.chunk, &chunk))
        );
    }

    #[test]
    fn shadow_subset_ranges_share_vertices_and_apply_the_index_stream_offset_once() {
        for indices_u16 in [true, false] {
            let stride = if indices_u16 { 2 } else { 4 };
            let mut chunk = ranged_chunk(indices_u16, Vec::new());
            chunk.index_count = 27;
            let (byte_offset, total) = index_stream_layout(27 * stride, 24 * stride);
            chunk.index_bytes = total;
            chunk.allocation.index_bytes = total;
            chunk.shadow = Some(ShadowIndexGpu {
                first_index: (byte_offset / stride) as u32,
                index_count: 24,
                ranges: (0..4)
                    .map(|i| render_range(i * 6, DVec3::ZERO, 1.0))
                    .collect(),
                max_deviation_m: 0.025,
            });
            let mut draws = Vec::new();
            append_shadow_draw_ranges(
                &mut draws,
                &chunk,
                19,
                &separated_shadow_cascades()[0],
                |range| range.first_index != 6,
            );
            let stream_index = (byte_offset / stride) as u32;
            assert_eq!(
                draws
                    .iter()
                    .map(|draw| (draw.first_index, draw.index_count))
                    .collect::<Vec<_>>(),
                [(stream_index, 6), (stream_index + 12, 12)]
            );
            let base_vertex =
                chunk.allocation.vertex_offset / std::mem::size_of::<PackedSurfaceVertex>() as u64;
            for draw in &draws {
                let page_first_index =
                    chunk.allocation.index_offset / stride + u64::from(draw.first_index);
                assert!(page_first_index * stride >= chunk.allocation.index_offset + byte_offset);
                assert!(u64::from(draw.first_index + draw.index_count) * stride <= total);
                assert_eq!(base_vertex + draw.base_vertex as u64, base_vertex);
                assert_eq!(draw.slot, 19);
            }
            let footprint = MeshFootprint::from_chunks(std::slice::from_ref(&chunk));
            assert_eq!(footprint.index_bytes, total);
            assert_eq!(footprint.vertex_bytes, chunk.vertex_bytes);
            assert_eq!(footprint.chunks, 1);
        }
    }

    #[test]
    fn shadow_subset_upload_alignment_and_release_cover_both_streams() {
        for stride in [2, 4] {
            for world_count in [3, 6, 9, 12] {
                for shadow_count in [0, 3, 6] {
                    let world_bytes = world_count * stride;
                    let shadow_bytes = shadow_count * stride;
                    let (offset, total) = index_stream_layout(world_bytes, shadow_bytes);
                    assert_eq!(offset % wgpu::COPY_BUFFER_ALIGNMENT, 0);
                    assert!(offset >= world_bytes);
                    if shadow_bytes == 0 {
                        assert_eq!(total, world_bytes);
                    } else {
                        assert_eq!(total, offset + shadow_bytes);
                        assert!(align_up(world_bytes, 4) <= offset);
                    }
                    let mut allocator = RangeAllocator::new(1024);
                    let first = allocator.allocate(total, stride).unwrap();
                    let next = allocator.allocate(12, 4).unwrap();
                    assert!(next >= first + align_up(total, 4));
                    if shadow_bytes != 0 {
                        assert!(first + offset + align_up(shadow_bytes, 4) <= next);
                    }
                    allocator.free(first, total);
                    allocator.free(next, 12);
                    assert!(
                        allocator.is_empty(),
                        "both index streams must release with their parent"
                    );
                }
            }
        }
    }

    #[test]
    fn shadow_subset_empty_is_distinct_from_absent() {
        let mut chunk = ranged_chunk(false, Vec::new());
        let layer = separated_shadow_cascades()[0];
        let mut full = Vec::new();
        append_shadow_draw_ranges(&mut full, &chunk, 4, &layer, |_| true);
        assert_eq!(full[0].index_count, 24);
        drop(full);
        chunk.shadow = Some(ShadowIndexGpu {
            first_index: 24,
            index_count: 0,
            ranges: Vec::new(),
            max_deviation_m: 0.025,
        });
        let mut empty = Vec::new();
        append_shadow_draw_ranges(&mut empty, &chunk, 4, &layer, |_| true);
        assert!(empty.is_empty());
        let mut world = Vec::new();
        append_world_draw_ranges(&mut world, &chunk, 4, false, false, |_| true);
        assert_eq!(world[0].index_count, 24);
    }

    #[test]
    fn building_detail_hysteresis_prevents_threshold_chatter() {
        assert!(!building_detail_visible(71.0, 72.0, false));
        assert!(building_detail_visible(72.0, 72.0, false));
        assert!(building_detail_visible(66.0, 72.0, true));
        assert!(!building_detail_visible(62.0, 72.0, true));
    }

    #[test]
    fn frustum_accepts_ahead_rejects_behind() {
        let proj = glam::dcamera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.6, 0.05);
        // Camera at origin looking down -Z (glam view identity).
        let planes = frustum_planes(&proj);
        assert!(sphere_visible(&planes, DVec3::new(0.0, 0.0, -100.0), 1.0));
        assert!(!sphere_visible(&planes, DVec3::new(0.0, 0.0, 100.0), 1.0));
        assert!(!sphere_visible(
            &planes,
            DVec3::new(1000.0, 0.0, -100.0),
            1.0
        ));
        // Huge sphere enclosing the camera is visible.
        assert!(sphere_visible(
            &planes,
            DVec3::new(0.0, 0.0, 500.0),
            10_000.0
        ));
        // No NaNs anywhere.
        for (n, d) in &planes {
            assert!(n.is_finite() && d.is_finite());
        }
    }
}

#[cfg(test)]
#[path = "surface_normal_tests.rs"]
mod surface_normal_tests;

#[cfg(test)]
#[path = "opaque_shader_tests.rs"]
mod opaque_shader_tests;

#[cfg(test)]
#[path = "world_interface_tests.rs"]
mod world_interface_tests;

#[cfg(test)]
#[path = "city_lighting_tests.rs"]
mod city_lighting_tests;

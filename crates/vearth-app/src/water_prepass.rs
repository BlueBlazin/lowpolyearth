//! Quarter-resolution Jump-Flood shoreline SDF, half-resolution Hi-Z water SSR,
//! and visible-water GPU coverage feedback prepass.
//!
//! Runs after opaque scene depth/color snapshots, Hi-Z mip construction, and
//! cloud resolution, and before the dedicated physical water surface pass.
//!
//! Outputs consumed by `water_surface.wgsl` (`@group(2)`):
//! - `@binding(10)` `shore_sdf_tex` (`Rgba16Float`, `render_w/4 x render_h/4`):
//!   - `.r` = 3D horizontal shoreline distance in metres (`0..120`, `120` = open water)
//!   - `.g` = coastal enclosure factor (`0..1`, `0` = open beach, `1` = enclosed cove/slip)
//!   - `.b` = nearest shore elevation above water datum in metres (`0..64`)
//!   - `.a` = validity flag (`1.0` = valid SDF, `0.0` = fallback)
//! - `@binding(11)` `water_ssr_tex` (`Rgba16Float`, `render_w/2 x render_h/2`):
//!   - `.rgb` = premultiplied reflected HDR radiance (`color * alpha`)
//!   - `.a` = hit weight / edge-faded alpha (`0..1`)

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4};

use crate::water_reflection::WaterFrameUniform;
use crate::water_textures::f32_to_f16_bits;

/// Eight Jump-Flood step sizes covering `128 + 64 + 32 + 16 + 8 + 4 + 2 + 1 = 255`
/// quarter-res texels (1,020 full-res pixels) in every direction so close-up
/// beaches always locate the shoreline across the full viewport.
pub const JFA_STEPS: [u32; 8] = [128, 64, 32, 16, 8, 4, 2, 1];

/// Maximum shoreline distance encoded in `shore_sdf_tex.r` (metres).
pub const SHORE_SDF_MAX_DIST_M: f32 = 120.0;

const READBACK_RING_SIZE: usize = 2;
const READBACK_IDLE: u8 = 0;
const READBACK_PENDING: u8 = 1;
const READBACK_READY: u8 = 2;
const READBACK_FAILED: u8 = 3;

/// Computes quarter-resolution dimensions (`render_w / 4 x render_h / 4`, min `1`).
pub fn quarter_dimensions(render_w: u32, render_h: u32) -> (u32, u32) {
    ((render_w / 4).max(1), (render_h / 4).max(1))
}

/// Computes half-resolution dimensions (`render_w / 2 x render_h / 2`, min `1`).
pub fn half_dimensions(render_w: u32, render_h: u32) -> (u32, u32) {
    ((render_w / 2).max(1), (render_h / 2).max(1))
}

/// Converts raw visible quarter-res water tile count into a clamped `[0, 1]`
/// screen coverage fraction.
pub fn visible_water_fraction(visible_tiles: u32, total_tiles: u32) -> f32 {
    if total_tiles == 0 {
        return 0.0;
    }
    (visible_tiles as f32 / total_tiles as f32).clamp(0.0, 1.0)
}

/// 304-byte uniform payload shared by the shoreline SDF and half-res SSR
/// compute passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct WaterPrepassUniform {
    /// Main camera view-projection matrix (camera-relative ECEF -> clip).
    pub view_proj: [[f32; 4]; 4],
    /// Inverse of `view_proj` (clip -> camera-relative ECEF).
    pub inv_view_proj: [[f32; 4]; 4],
    /// Mirrored virtual camera view-projection matrix from `WaterFrameUniform`.
    pub planar_view_proj: [[f32; 4]; 4],
    /// `xyz` = camera-relative planet center, `w` = local WGS84 ground radius (m).
    pub planet_center: [f32; 4],
    /// `xyz` = camera-relative point `P_w` on dominant water plane,
    /// `w` = signed camera height above the water plane (m).
    pub water_plane_origin_h: [f32; 4],
    /// `xyz` = unit outward normal `U_w` of dominant water plane,
    /// `w` = ellipsoidal altitude of the dominant water datum (m).
    pub water_plane_normal_alt: [f32; 4],
    /// `[render_w, render_h, inv_render_w, inv_render_h]`
    pub render_size: [f32; 4],
    /// `[quarter_w, quarter_h, half_w, half_h]`
    pub grid_sizes: [f32; 4],
    /// `[hiz_w, hiz_h, hiz_mip_count, near_plane]`
    pub hiz_params: [f32; 4],
    /// `[has_water_plane (0/1), planar_enabled (0/1), 0.0, 0.0]`
    pub flags: [f32; 4],
}

impl WaterPrepassUniform {
    /// Builds a uniform payload from camera matrices, planet center, water
    /// frame data, and an optional dominant water plane `(origin_rel, normal, altitude_m)`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        view_proj: [[f32; 4]; 4],
        inv_view_proj: [[f32; 4]; 4],
        planet_center: [f32; 4],
        water_frame: &WaterFrameUniform,
        dominant_plane: Option<(DVec3, DVec3, f64)>,
        render_w: u32,
        render_h: u32,
        near_plane: f32,
    ) -> Self {
        let rw = render_w.max(1);
        let rh = render_h.max(1);
        let (qw, qh) = quarter_dimensions(rw, rh);
        let (hw, hh) = half_dimensions(rw, rh);
        let (origin_h, normal_alt, has_water_plane) =
            if let Some((origin_rel, normal, alt_m)) = dominant_plane {
                let n = normal.normalize_or_zero();
                if n.length_squared() > 0.5 && origin_rel.is_finite() && alt_m.is_finite() {
                    let cam_h = (-origin_rel.dot(n)) as f32;
                    (
                        [
                            origin_rel.x as f32,
                            origin_rel.y as f32,
                            origin_rel.z as f32,
                            cam_h,
                        ],
                        [n.x as f32, n.y as f32, n.z as f32, alt_m as f32],
                        1.0,
                    )
                } else {
                    ([0.0; 4], [0.0, 0.0, 1.0, 0.0], 0.0)
                }
            } else if water_frame.plane_origin_enabled[3] > 0.5 {
                let ox = f64::from(water_frame.plane_origin_enabled[0]);
                let oy = f64::from(water_frame.plane_origin_enabled[1]);
                let oz = f64::from(water_frame.plane_origin_enabled[2]);
                let nx = f64::from(water_frame.plane_normal_pad[0]);
                let ny = f64::from(water_frame.plane_normal_pad[1]);
                let nz = f64::from(water_frame.plane_normal_pad[2]);
                let cam_h = -(ox * nx + oy * ny + oz * nz) as f32;
                let pc = DVec3::new(
                    f64::from(planet_center[0]),
                    f64::from(planet_center[1]),
                    f64::from(planet_center[2]),
                );
                let p_rel = DVec3::new(ox, oy, oz);
                let alt_m = ((p_rel - pc).length() - f64::from(planet_center[3])) as f32;
                (
                    [ox as f32, oy as f32, oz as f32, cam_h],
                    [nx as f32, ny as f32, nz as f32, alt_m],
                    1.0,
                )
            } else {
                ([0.0; 4], [0.0, 0.0, 1.0, 0.0], 0.0)
            };
        let planar_enabled = if water_frame.plane_origin_enabled[3] > 0.5 {
            1.0
        } else {
            0.0
        };
        Self {
            view_proj,
            inv_view_proj,
            planar_view_proj: water_frame.planar_view_proj,
            planet_center,
            water_plane_origin_h: origin_h,
            water_plane_normal_alt: normal_alt,
            render_size: [rw as f32, rh as f32, 1.0 / rw as f32, 1.0 / rh as f32],
            grid_sizes: [qw as f32, qh as f32, hw as f32, hh as f32],
            hiz_params: [
                water_frame.hiz_params[0],
                water_frame.hiz_params[1],
                water_frame.hiz_params[2],
                near_plane.max(1e-4),
            ],
            flags: [has_water_plane, planar_enabled, 0.0, 0.0],
        }
    }

    /// Disabled uniform payload (marks all prepass outputs invalid/zero).
    pub fn disabled(render_w: u32, render_h: u32) -> Self {
        let rw = render_w.max(1);
        let rh = render_h.max(1);
        let (qw, qh) = quarter_dimensions(rw, rh);
        let (hw, hh) = half_dimensions(rw, rh);
        Self {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            planar_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            planet_center: [0.0, 0.0, -6_371_000.0, 6_371_000.0],
            water_plane_origin_h: [0.0; 4],
            water_plane_normal_alt: [0.0, 0.0, 1.0, 0.0],
            render_size: [rw as f32, rh as f32, 1.0 / rw as f32, 1.0 / rh as f32],
            grid_sizes: [qw as f32, qh as f32, hw as f32, hh as f32],
            hiz_params: [hw as f32, hh as f32, 1.0, 0.1],
            flags: [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct JfaStepUniform {
    step: i32,
    _pad: [i32; 3],
}

/// Borrowed frame snapshot views required by [`WaterPrepass::encode`].
pub struct WaterPrepassInputs<'a> {
    pub scene_depth_view: &'a wgpu::TextureView,
    pub scene_hiz_view: &'a wgpu::TextureView,
    pub scene_color_view: &'a wgpu::TextureView,
    pub cloud_color_view: &'a wgpu::TextureView,
    pub linear_clamp_sampler: &'a wgpu::Sampler,
}

struct ReadbackSlot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    total_quarter_tiles: u32,
    frame_id: u64,
}

struct SizedTargets {
    render_w: u32,
    render_h: u32,
    quarter_w: u32,
    quarter_h: u32,
    half_w: u32,
    half_h: u32,
    _jfa_a_tex: wgpu::Texture,
    jfa_a_view: wgpu::TextureView,
    _jfa_b_tex: wgpu::Texture,
    jfa_b_view: wgpu::TextureView,
    _shore_sdf_tex: wgpu::Texture,
    shore_sdf_view: wgpu::TextureView,
    _water_ssr_tex: wgpu::Texture,
    water_ssr_view: wgpu::TextureView,
    jfa_bgs: [wgpu::BindGroup; JFA_STEPS.len()],
}

impl SizedTargets {
    /// Returns the ping-pong JFA view holding the converged Voronoi field after
    /// `cs_shore_seed` (writes A) followed by `JFA_STEPS.len()` ping-pong passes.
    fn jfa_result_view(&self) -> &wgpu::TextureView {
        if JFA_STEPS.len().is_multiple_of(2) {
            &self.jfa_a_view
        } else {
            &self.jfa_b_view
        }
    }
}

struct CachedSeedResolve {
    depth_view: wgpu::TextureView,
    seed_bg: wgpu::BindGroup,
    resolve_bg: wgpu::BindGroup,
}

struct CachedSsr {
    depth_view: wgpu::TextureView,
    hiz_view: wgpu::TextureView,
    color_view: wgpu::TextureView,
    cloud_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    ssr_bg: wgpu::BindGroup,
}

/// Self-contained GPU prepass computing quarter-res Jump-Flood shoreline SDF,
/// half-res Hi-Z water SSR, and non-blocking visible-water coverage feedback.
pub struct WaterPrepass {
    seed_bgl: wgpu::BindGroupLayout,
    jfa_bgl: wgpu::BindGroupLayout,
    resolve_bgl: wgpu::BindGroupLayout,
    ssr_bgl: wgpu::BindGroupLayout,
    seed_pipeline: wgpu::ComputePipeline,
    jfa_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::ComputePipeline,
    ssr_pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    counter_buf: wgpu::Buffer,
    jfa_step_bufs: [wgpu::Buffer; JFA_STEPS.len()],
    targets: SizedTargets,
    _fallback_shore_sdf_tex: wgpu::Texture,
    fallback_shore_sdf_view: wgpu::TextureView,
    _fallback_ssr_tex: wgpu::Texture,
    fallback_ssr_view: wgpu::TextureView,
    cached_seed_resolve: Option<CachedSeedResolve>,
    cached_ssr: [Option<CachedSsr>; 4],
    next_ssr_cache_slot: usize,
    readback_slots: [ReadbackSlot; READBACK_RING_SIZE],
    next_readback_slot: usize,
    next_frame_id: u64,
    latest_frame_id: u64,
    last_fraction: Option<f32>,
    poll_failure_reported: bool,
    map_failure_reported: bool,
}

impl WaterPrepass {
    /// Creates pipelines, persistent uniforms, 1x1 fallback views, readback
    /// ring, and sized prepass render targets for `(render_w, render_h)`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, render_w: u32, render_h: u32) -> Self {
        let uniform_size = wgpu::BufferSize::new(std::mem::size_of::<WaterPrepassUniform>() as u64);
        let step_size = wgpu::BufferSize::new(std::mem::size_of::<JfaStepUniform>() as u64);

        let seed_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water prepass shore seed"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(4),
                    },
                    count: None,
                },
            ],
        });

        let jfa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water prepass shore JFA"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: step_size,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water prepass shore resolve"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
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
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let ssr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water prepass half-res SSR"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let seed_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water prepass shore seed"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shore_seed_wgsl())),
        });
        let jfa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water prepass shore JFA"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHORE_JFA_WGSL)),
        });
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water prepass shore resolve"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shore_resolve_wgsl())),
        });
        let ssr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water prepass half-res SSR"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(water_ssr_wgsl())),
        });

        let seed_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water prepass shore seed"),
            bind_group_layouts: &[Some(&seed_bgl)],
            immediate_size: 0,
        });
        let seed_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("water prepass shore seed"),
            layout: Some(&seed_layout),
            module: &seed_shader,
            entry_point: Some("cs_shore_seed"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let jfa_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water prepass shore JFA"),
            bind_group_layouts: &[Some(&jfa_bgl)],
            immediate_size: 0,
        });
        let jfa_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("water prepass shore JFA"),
            layout: Some(&jfa_layout),
            module: &jfa_shader,
            entry_point: Some("cs_shore_jfa"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water prepass shore resolve"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("water prepass shore resolve"),
            layout: Some(&resolve_layout),
            module: &resolve_shader,
            entry_point: Some("cs_shore_resolve"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let ssr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water prepass half-res SSR"),
            bind_group_layouts: &[Some(&ssr_bgl)],
            immediate_size: 0,
        });
        let ssr_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("water prepass half-res SSR"),
            layout: Some(&ssr_layout),
            module: &ssr_shader,
            entry_point: Some("cs_water_ssr"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water prepass uniform"),
            size: std::mem::size_of::<WaterPrepassUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &uniform_buf,
            0,
            bytemuck::bytes_of(&WaterPrepassUniform::disabled(render_w, render_h)),
        );

        let counter_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water prepass visible counter"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let jfa_step_bufs = std::array::from_fn(|i| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("water prepass JFA step"),
                size: std::mem::size_of::<JfaStepUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let payload = JfaStepUniform {
                step: JFA_STEPS[i] as i32,
                _pad: [0; 3],
            };
            queue.write_buffer(&buf, 0, bytemuck::bytes_of(&payload));
            buf
        });

        let targets =
            Self::create_sized_targets(device, &jfa_bgl, &jfa_step_bufs, render_w, render_h);

        let (fallback_shore_sdf_tex, fallback_shore_sdf_view) = create_rgba16f_1x1(
            device,
            queue,
            "water prepass fallback shore SDF",
            [SHORE_SDF_MAX_DIST_M, 0.0, 0.0, 0.0],
        );
        let (fallback_ssr_tex, fallback_ssr_view) = create_rgba16f_1x1(
            device,
            queue,
            "water prepass fallback SSR",
            [0.0, 0.0, 0.0, 0.0],
        );

        let readback_slots = std::array::from_fn(|_| ReadbackSlot {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("water prepass visible counter readback"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(READBACK_IDLE)),
            total_quarter_tiles: 0,
            frame_id: 0,
        });

        Self {
            seed_bgl,
            jfa_bgl,
            resolve_bgl,
            ssr_bgl,
            seed_pipeline,
            jfa_pipeline,
            resolve_pipeline,
            ssr_pipeline,
            uniform_buf,
            counter_buf,
            jfa_step_bufs,
            targets,
            _fallback_shore_sdf_tex: fallback_shore_sdf_tex,
            fallback_shore_sdf_view,
            _fallback_ssr_tex: fallback_ssr_tex,
            fallback_ssr_view,
            cached_seed_resolve: None,
            cached_ssr: [None, None, None, None],
            next_ssr_cache_slot: 0,
            readback_slots,
            next_readback_slot: 0,
            next_frame_id: 1,
            latest_frame_id: 0,
            last_fraction: None,
            poll_failure_reported: false,
            map_failure_reported: false,
        }
    }

    fn create_sized_targets(
        device: &wgpu::Device,
        jfa_bgl: &wgpu::BindGroupLayout,
        jfa_step_bufs: &[wgpu::Buffer; JFA_STEPS.len()],
        render_w: u32,
        render_h: u32,
    ) -> SizedTargets {
        let rw = render_w.max(1);
        let rh = render_h.max(1);
        let (quarter_w, quarter_h) = quarter_dimensions(rw, rh);
        let (half_w, half_h) = half_dimensions(rw, rh);

        let make_jfa = |label| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: quarter_w,
                    height: quarter_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Uint,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (jfa_a_tex, jfa_a_view) = make_jfa("water prepass shore JFA A");
        let (jfa_b_tex, jfa_b_view) = make_jfa("water prepass shore JFA B");

        let shore_sdf_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water prepass quarter-res shore SDF"),
            size: wgpu::Extent3d {
                width: quarter_w,
                height: quarter_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shore_sdf_view = shore_sdf_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let water_ssr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water prepass half-res Hi-Z SSR"),
            size: wgpu::Extent3d {
                width: half_w,
                height: half_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let water_ssr_view = water_ssr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Ping-pong passes: seed writes A -> pass 0 (A->B), pass 1 (B->A), ...,
        // leaving the converged Voronoi field in `jfa_result_view()` (`jfa_b_view`
        // for the 5-step schedule `[16, 8, 4, 2, 1]`).
        let jfa_bgs = std::array::from_fn(|i| {
            let (src, dst) = if i % 2 == 0 {
                (&jfa_a_view, &jfa_b_view)
            } else {
                (&jfa_b_view, &jfa_a_view)
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water prepass shore JFA"),
                layout: jfa_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: jfa_step_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                ],
            })
        });

        SizedTargets {
            render_w: rw,
            render_h: rh,
            quarter_w,
            quarter_h,
            half_w,
            half_h,
            _jfa_a_tex: jfa_a_tex,
            jfa_a_view,
            _jfa_b_tex: jfa_b_tex,
            jfa_b_view,
            _shore_sdf_tex: shore_sdf_tex,
            shore_sdf_view,
            _water_ssr_tex: water_ssr_tex,
            water_ssr_view,
            jfa_bgs,
        }
    }

    /// Reallocates internal quarter-res and half-res textures if the render
    /// resolution changed. No-op when `(render_w, render_h)` is unchanged.
    pub fn resize(&mut self, device: &wgpu::Device, render_w: u32, render_h: u32) {
        let rw = render_w.max(1);
        let rh = render_h.max(1);
        if self.targets.render_w == rw && self.targets.render_h == rh {
            return;
        }
        self.targets =
            Self::create_sized_targets(device, &self.jfa_bgl, &self.jfa_step_bufs, rw, rh);
        self.cached_seed_resolve = None;
        self.cached_ssr = [None, None, None, None];
    }

    /// Non-blocking poll that collects any completed 4-byte visible-water
    /// counter readbacks without stalling the CPU or GPU.
    pub fn poll_readback(&mut self, device: &wgpu::Device) {
        if let Err(error) = device.poll(wgpu::PollType::Poll)
            && !self.poll_failure_reported
        {
            log::warn!("non-blocking water coverage readback poll failed: {error}");
            self.poll_failure_reported = true;
        }
        self.collect_ready_readbacks();
    }

    /// Most recent post-occlusion visible-water screen fraction (`0.0..=1.0`),
    /// or `None` before the first non-blocking GPU readback completes.
    pub fn last_visible_water_fraction(&self) -> Option<f32> {
        self.last_fraction
    }

    /// Quarter-res `Rgba16Float` shoreline SDF view for `@group(2) @binding(10)`.
    pub fn shore_sdf_view(&self) -> &wgpu::TextureView {
        &self.targets.shore_sdf_view
    }

    /// Half-res `Rgba16Float` premultiplied Hi-Z SSR view for `@group(2) @binding(11)`.
    pub fn ssr_view(&self) -> &wgpu::TextureView {
        &self.targets.water_ssr_view
    }

    /// 1x1 `Rgba16Float` fallback shoreline SDF view (`valid = 0.0`) for when
    /// the prepass is disabled or uninitialized.
    pub fn fallback_shore_sdf_view(&self) -> &wgpu::TextureView {
        &self.fallback_shore_sdf_view
    }

    /// 1x1 `Rgba16Float` fallback SSR view (`alpha = 0.0`) for when the prepass
    /// is disabled or uninitialized.
    pub fn fallback_ssr_view(&self) -> &wgpu::TextureView {
        &self.fallback_ssr_view
    }

    pub fn render_size(&self) -> (u32, u32) {
        (self.targets.render_w, self.targets.render_h)
    }

    pub fn quarter_size(&self) -> (u32, u32) {
        (self.targets.quarter_w, self.targets.quarter_h)
    }

    pub fn half_size(&self) -> (u32, u32) {
        (self.targets.half_w, self.targets.half_h)
    }

    /// Encodes all prepass compute stages:
    /// 1. `cs_shore_seed` (quarter-res land seeding + visible-water atomic count)
    /// 2. 5x `cs_shore_jfa` (`step = 16, 8, 4, 2, 1`)
    /// 3. `cs_shore_resolve` (quarter-res 3D shoreline distance + enclosure SDF)
    /// 4. `cs_water_ssr` (half-res Hi-Z DDA reflection + sky/cloud fallback)
    /// 5. Non-blocking 4-byte copy + `map_buffer_on_submit` into the 2-slot
    ///    readback ring.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        uniform: &WaterPrepassUniform,
        inputs: &WaterPrepassInputs<'_>,
    ) {
        self.poll_readback(device);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniform));
        encoder.clear_buffer(&self.counter_buf, 0, None);

        let needs_seed_resolve = self
            .cached_seed_resolve
            .as_ref()
            .is_none_or(|c| c.depth_view != *inputs.scene_depth_view);
        if needs_seed_resolve {
            let seed_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water prepass shore seed"),
                layout: &self.seed_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(inputs.scene_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            self.targets.jfa_result_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.counter_buf.as_entire_binding(),
                    },
                ],
            });
            let resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water prepass shore resolve"),
                layout: &self.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(inputs.scene_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            self.targets.jfa_result_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.targets.shore_sdf_view),
                    },
                ],
            });
            self.cached_seed_resolve = Some(CachedSeedResolve {
                depth_view: inputs.scene_depth_view.clone(),
                seed_bg,
                resolve_bg,
            });
        }

        let ssr_cache_idx = if let Some(idx) = self.cached_ssr.iter().position(|entry| {
            entry.as_ref().is_some_and(|c| {
                c.depth_view == *inputs.scene_depth_view
                    && c.hiz_view == *inputs.scene_hiz_view
                    && c.color_view == *inputs.scene_color_view
                    && c.cloud_view == *inputs.cloud_color_view
                    && c.sampler == *inputs.linear_clamp_sampler
            })
        }) {
            idx
        } else {
            let slot = self.next_ssr_cache_slot;
            self.next_ssr_cache_slot = (self.next_ssr_cache_slot + 1) % self.cached_ssr.len();
            let ssr_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water prepass half-res SSR"),
                layout: &self.ssr_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(inputs.scene_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(inputs.scene_hiz_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(inputs.scene_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(inputs.cloud_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(inputs.linear_clamp_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&self.targets.water_ssr_view),
                    },
                ],
            });
            self.cached_ssr[slot] = Some(CachedSsr {
                depth_view: inputs.scene_depth_view.clone(),
                hiz_view: inputs.scene_hiz_view.clone(),
                color_view: inputs.scene_color_view.clone(),
                cloud_view: inputs.cloud_color_view.clone(),
                sampler: inputs.linear_clamp_sampler.clone(),
                ssr_bg,
            });
            slot
        };

        let qx = self.targets.quarter_w.div_ceil(8);
        let qy = self.targets.quarter_h.div_ceil(8);
        let hx = self.targets.half_w.div_ceil(8);
        let hy = self.targets.half_h.div_ceil(8);

        let seed_resolve = self
            .cached_seed_resolve
            .as_ref()
            .expect("seed/resolve bind groups cached above");
        let ssr_cached = self.cached_ssr[ssr_cache_idx]
            .as_ref()
            .expect("SSR bind group cached above");

        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("water prepass shore seed + JFA + resolve + SSR"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.seed_pipeline);
            cp.set_bind_group(0, &seed_resolve.seed_bg, &[]);
            cp.dispatch_workgroups(qx, qy, 1);

            cp.set_pipeline(&self.jfa_pipeline);
            for bg in &self.targets.jfa_bgs {
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(qx, qy, 1);
            }

            cp.set_pipeline(&self.resolve_pipeline);
            cp.set_bind_group(0, &seed_resolve.resolve_bg, &[]);
            cp.dispatch_workgroups(qx, qy, 1);

            cp.set_pipeline(&self.ssr_pipeline);
            cp.set_bind_group(0, &ssr_cached.ssr_bg, &[]);
            cp.dispatch_workgroups(hx, hy, 1);
        }

        self.schedule_counter_readback(encoder);
    }

    fn collect_ready_readbacks(&mut self) {
        for slot in &self.readback_slots {
            match slot.state.load(Ordering::Acquire) {
                READBACK_READY => {
                    let mapped = match slot.buffer.slice(..).get_mapped_range() {
                        Ok(mapped) => mapped,
                        Err(error) => {
                            slot.buffer.unmap();
                            slot.state.store(READBACK_IDLE, Ordering::Release);
                            if !self.map_failure_reported {
                                log::warn!(
                                    "water coverage readback range failed ({error}); later frames will retry"
                                );
                                self.map_failure_reported = true;
                            }
                            continue;
                        }
                    };
                    let count = u32::from_le_bytes(
                        mapped[0..4]
                            .try_into()
                            .expect("counter readback buffer has exactly four bytes"),
                    );
                    drop(mapped);
                    slot.buffer.unmap();
                    if slot.frame_id > self.latest_frame_id {
                        self.latest_frame_id = slot.frame_id;
                        self.last_fraction =
                            Some(visible_water_fraction(count, slot.total_quarter_tiles));
                    }
                    slot.state.store(READBACK_IDLE, Ordering::Release);
                }
                READBACK_FAILED => {
                    slot.buffer.unmap();
                    slot.state.store(READBACK_IDLE, Ordering::Release);
                    if !self.map_failure_reported {
                        log::warn!("water coverage readback failed; later frames will retry");
                        self.map_failure_reported = true;
                    }
                }
                _ => {}
            }
        }
    }

    fn schedule_counter_readback(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let total_tiles = self
            .targets
            .quarter_w
            .saturating_mul(self.targets.quarter_h);
        for offset in 0..READBACK_RING_SIZE {
            let idx = (self.next_readback_slot + offset) % READBACK_RING_SIZE;
            let slot = &mut self.readback_slots[idx];
            if slot
                .state
                .compare_exchange(
                    READBACK_IDLE,
                    READBACK_PENDING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                slot.total_quarter_tiles = total_tiles;
                slot.frame_id = self.next_frame_id;
                self.next_frame_id += 1;
                self.next_readback_slot = (idx + 1) % READBACK_RING_SIZE;

                encoder.copy_buffer_to_buffer(&self.counter_buf, 0, &slot.buffer, 0, 4);
                let state = Arc::clone(&slot.state);
                encoder.map_buffer_on_submit(
                    &slot.buffer,
                    wgpu::MapMode::Read,
                    ..,
                    move |result| {
                        state.store(
                            if result.is_ok() {
                                READBACK_READY
                            } else {
                                READBACK_FAILED
                            },
                            Ordering::Release,
                        );
                    },
                );
                return;
            }
        }
    }
}

fn create_rgba16f_1x1(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: [f32; 4],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let half_bits = [
        f32_to_f16_bits(rgba[0]),
        f32_to_f16_bits(rgba[1]),
        f32_to_f16_bits(rgba[2]),
        f32_to_f16_bits(rgba[3]),
    ];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&half_bits),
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
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

const PREPASS_COMMON_WGSL: &str = r#"
const NO_SEED: u32 = 0xffffffffu;

struct WaterPrepassUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    planar_view_proj: mat4x4<f32>,
    planet_center: vec4<f32>,
    water_plane_origin_h: vec4<f32>,
    water_plane_normal_alt: vec4<f32>,
    render_size: vec4<f32>,
    grid_sizes: vec4<f32>,
    hiz_params: vec4<f32>,
    flags: vec4<f32>,
};

fn reconstruct_world_pos(inv_vp: mat4x4<f32>, uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = inv_vp * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

fn project_clip_to_uvz(clip: vec4<f32>) -> vec4<f32> {
    let inv_w = 1.0 / max(abs(clip.w), 1e-6);
    let ndc = clip.xy * inv_w;
    return vec4<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, clip.z * inv_w, clip.w);
}

struct WaterRayHit {
    pos: vec3<f32>,
    ray_dir: vec3<f32>,
    dist: f32,
    valid: bool,
};

fn intersect_water_datum(u: WaterPrepassUniform, uv: vec2<f32>, max_dist: f32) -> WaterRayHit {
    let miss = WaterRayHit(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 0.0, false);
    if (u.flags.x <= 0.5) {
        return miss;
    }
    let cam_h = u.water_plane_origin_h.w;
    if (cam_h <= 0.25) {
        return miss;
    }
    let p_far = reconstruct_world_pos(u.inv_view_proj, uv, 0.0001);
    let far_len = length(p_far);
    if (far_len <= 1e-4) {
        return miss;
    }
    let ray_dir = p_far / far_len;
    let denom = -dot(ray_dir, u.water_plane_normal_alt.xyz);
    if (denom <= 1e-4) {
        return miss;
    }
    let t0 = cam_h / denom;
    if (t0 <= 0.05 || t0 > max_dist * 1.15) {
        return miss;
    }
    let p0 = ray_dir * t0;
    let r_earth = max(u.planet_center.w, 1000.0);
    let sag = dot(p0, p0) / (2.0 * r_earth);
    let t_water = (cam_h + sag) / denom;
    if (t_water <= 0.05 || t_water > max_dist) {
        return miss;
    }
    return WaterRayHit(ray_dir * t_water, ray_dir, t_water, true);
}
"#;

fn shore_seed_wgsl() -> String {
    format!(
        "{PREPASS_COMMON_WGSL}\n{}",
        r#"
struct WaterCounter {
    visible_water_tiles: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: WaterPrepassUniform;
@group(0) @binding(1) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(2) var jfa_out: texture_storage_2d<r32uint, write>;
@group(0) @binding(3) var<storage, read_write> counter: WaterCounter;

var<workgroup> wg_water_count: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_shore_seed(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    if (local_idx == 0u) {
        atomicStore(&wg_water_count, 0u);
    }
    workgroupBarrier();

    let q_dims = vec2<u32>(u.grid_sizes.xy);
    if (id.x < q_dims.x && id.y < q_dims.y) {
        let full_dims = vec2<i32>(u.render_size.xy);
        let full_max = max(full_dims - vec2<i32>(1), vec2<i32>(0));
        let inv_full = u.render_size.zw;
        let base = vec2<i32>(id.xy * 4u);

        let tap_offsets = array<vec2<i32>, 4>(
            vec2<i32>(1, 1),
            vec2<i32>(3, 1),
            vec2<i32>(1, 3),
            vec2<i32>(3, 3),
        );

        var best_seed = NO_SEED;
        var best_elev = 1e9;
        var tap0_d = 0.0;
        var tap0_elev = 0.0;

        let r_earth = max(u.planet_center.w, 1000.0);
        for (var i = 0u; i < 4u; i += 1u) {
            let px = clamp(base + tap_offsets[i], vec2<i32>(0), full_max);
            let d = textureLoad(scene_depth_tex, px, 0);
            var rel_elev = -1000.0;
            if (d > 1e-6) {
                let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * inv_full;
                let p = reconstruct_world_pos(u.inv_view_proj, uv, d);
                let cam_dist = length(p);
                // Measure elevation relative to the local tangent water plane
                // plus spherical curvature sag (cancels WGS84 oblateness drift
                // across multi-km North-South views).
                let d_plane = p - u.water_plane_origin_h.xyz;
                rel_elev = dot(d_plane, u.water_plane_normal_alt.xyz)
                    + dot(d_plane, d_plane) / (2.0 * r_earth);
                let min_land_up = max(0.08, cam_dist * 0.00030);
                // Prefer dry shoreline pixels closest to the waterline (< 64 m)
                // so tall skyscrapers or distant ridges never overwrite shore edges.
                if (rel_elev > min_land_up && rel_elev < 64.0 && rel_elev < best_elev) {
                    best_elev = rel_elev;
                    best_seed = (u32(px.x) & 0xffffu) | ((u32(px.y) & 0xffffu) << 16u);
                }
            }
            if (i == 0u) {
                tap0_d = d;
                tap0_elev = rel_elev;
            }
        }

        textureStore(jfa_out, vec2<i32>(id.xy), vec4<u32>(best_seed, 0u, 0u, 0u));

        // Count post-occlusion visible water tiles within the planar reflection
        // range (<= 4200 m) using an unbiased tap against the dominant water plane.
        // Do not clamp seabed depth so deep ocean, calderas, and fjords always
        // register as visible water.
        if (u.flags.x > 0.5) {
            let px0 = clamp(base + tap_offsets[0], vec2<i32>(0), full_max);
            let uv0 = (vec2<f32>(px0) + vec2<f32>(0.5)) * inv_full;
            let hit = intersect_water_datum(u, uv0, 4200.0);
            if (hit.valid) {
                let clip_w_pt = u.view_proj * vec4<f32>(hit.pos, 1.0);
                if (clip_w_pt.w > 0.05) {
                    let z_water = clip_w_pt.z / clip_w_pt.w;
                    let unoccluded_bed = tap0_d > 1e-6
                        && tap0_d <= z_water * 1.0005
                        && tap0_elev <= 0.25;
                    let deep_open_water = tap0_d <= 1e-6;
                    if (unoccluded_bed || deep_open_water) {
                        atomicAdd(&wg_water_count, 1u);
                    }
                }
            }
        }
    }

    workgroupBarrier();
    if (local_idx == 0u) {
        let wg_total = atomicLoad(&wg_water_count);
        if (wg_total > 0u) {
            atomicAdd(&counter.visible_water_tiles, wg_total);
        }
    }
}
"#
    )
}

const SHORE_JFA_WGSL: &str = r#"
const NO_SEED: u32 = 0xffffffffu;

struct JfaStepUniform {
    step: i32,
    _pad0: i32,
    _pad1: i32,
    _pad2: i32,
};

@group(0) @binding(0) var<uniform> step_u: JfaStepUniform;
@group(0) @binding(1) var jfa_src: texture_2d<u32>;
@group(0) @binding(2) var jfa_dst: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_shore_jfa(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(jfa_dst);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let max_coord = vec2<i32>(dims) - vec2<i32>(1);
    let q = vec2<i32>(id.xy);
    let my_full = vec2<f32>(id.xy * 4u) + vec2<f32>(2.0);
    let step = step_u.step;

    var best_seed = NO_SEED;
    var best_d2 = 1e30;

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let nq = clamp(q + vec2<i32>(dx * step, dy * step), vec2<i32>(0), max_coord);
            let s = textureLoad(jfa_src, nq, 0).x;
            if (s != NO_SEED) {
                let sp = vec2<f32>(f32(s & 0xffffu) + 0.5, f32((s >> 16u) & 0xffffu) + 0.5);
                let diff = sp - my_full;
                let d2 = dot(diff, diff);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_seed = s;
                }
            }
        }
    }

    textureStore(jfa_dst, q, vec4<u32>(best_seed, 0u, 0u, 0u));
}
"#;

fn shore_resolve_wgsl() -> String {
    format!(
        "{PREPASS_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: WaterPrepassUniform;
@group(0) @binding(1) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(2) var jfa_tex: texture_2d<u32>;
@group(0) @binding(3) var shore_sdf_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_shore_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let q_dims = textureDimensions(shore_sdf_out);
    if (id.x >= q_dims.x || id.y >= q_dims.y) {
        return;
    }
    let q = vec2<i32>(id.xy);
    if (u.flags.x <= 0.5) {
        textureStore(shore_sdf_out, q, vec4<f32>(120.0, 0.0, 0.0, 0.0));
        return;
    }

    let q_max = vec2<i32>(q_dims) - vec2<i32>(1);
    let inv_full = u.render_size.zw;
    let q_uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / max(u.grid_sizes.xy, vec2<f32>(1.0));
    let hit = intersect_water_datum(u, q_uv, 4500.0);
    if (!hit.valid) {
        textureStore(shore_sdf_out, q, vec4<f32>(120.0, 0.0, 0.0, 0.0));
        return;
    }

    let center_s = textureLoad(jfa_tex, q, 0).x;
    if (center_s != NO_SEED) {
        let csx = center_s & 0xffffu;
        let csy = (center_s >> 16u) & 0xffffu;
        // Dry-land quarter-res texels write 0 m distance so bilinear sampling
        // right across the shoreline interpolates smoothly to 0 without halos.
        if ((csx >> 2u) == id.x && (csy >> 2u) == id.y) {
            let sd = textureLoad(scene_depth_tex, vec2<i32>(i32(csx), i32(csy)), 0);
            var land_up = 0.5;
            if (sd > 1e-6) {
                let suv = (vec2<f32>(f32(csx), f32(csy)) + vec2<f32>(0.5)) * inv_full;
                let sp = reconstruct_world_pos(u.inv_view_proj, suv, sd);
                let d_plane = sp - u.water_plane_origin_h.xyz;
                land_up = dot(d_plane, u.water_plane_normal_alt.xyz)
                    + dot(d_plane, d_plane) / (2.0 * max(u.planet_center.w, 1000.0));
            }
            textureStore(
                shore_sdf_out,
                q,
                vec4<f32>(0.0, 0.0, clamp(land_up, 0.0, 64.0), 1.0),
            );
            return;
        }
    }

    let p_water = hit.pos;
    let up = normalize(p_water - u.planet_center.xyz);
    let min_land_up = max(0.08, hit.dist * 0.00030);

    // Sample center plus cardinal and diagonal JFA neighbors to recover exact
    // minimum 3D horizontal shore distance even under steep perspective
    // foreshortening where screen-space Euclidean nearest != 3D nearest.
    let offsets = array<vec2<i32>, 9>(
        vec2<i32>(0, 0),
        vec2<i32>(4, 0),
        vec2<i32>(-4, 0),
        vec2<i32>(0, 4),
        vec2<i32>(0, -4),
        vec2<i32>(9, 9),
        vec2<i32>(-9, 9),
        vec2<i32>(9, -9),
        vec2<i32>(-9, -9),
    );

    var best_dist = 120.0;
    var best_land_up = 0.0;

    var cached_s = NO_SEED;
    var cached_valid = false;
    var cached_h = 120.0;
    var cached_up = 0.0;

    for (var i = 0u; i < 9u; i += 1u) {
        let nq = clamp(q + offsets[i], vec2<i32>(0), q_max);
        let s = textureLoad(jfa_tex, nq, 0).x;
        if (s == NO_SEED) {
            continue;
        }
        if (s != cached_s) {
            cached_s = s;
            cached_valid = false;
            let sx = i32(s & 0xffffu);
            let sy = i32((s >> 16u) & 0xffffu);
            let seed_d = textureLoad(scene_depth_tex, vec2<i32>(sx, sy), 0);
            if (seed_d > 1e-6) {
                let seed_uv = (vec2<f32>(f32(sx), f32(sy)) + vec2<f32>(0.5)) * inv_full;
                let p_seed = reconstruct_world_pos(u.inv_view_proj, seed_uv, seed_d);
                let rel = p_seed - p_water;
                let rel_up = dot(rel, up);
                if (rel_up > min_land_up && rel_up < 64.0) {
                    let rel_horiz = rel - up * rel_up;
                    let rel_h = length(rel_horiz);
                    if (rel_h < 120.0) {
                        cached_valid = true;
                        cached_h = rel_h;
                        cached_up = rel_up;
                    }
                }
            }
        }
        if (cached_valid && cached_h < best_dist) {
            best_dist = cached_h;
            best_land_up = cached_up;
        }
    }

    // Compute true world-space directional coastal enclosure using 8 radial
    // world-space probes around `p_water` (strictly for coastal pixels within
    // 64 m of shore). Using JFA neighbor seeds for enclosure falsely marks
    // straight open beaches as enclosed because offsets left/right along the
    // same beach point ~180 deg apart and cancel in `dir_sum`. World-space
    // radial probing hits land only on the landward semicircle on open beaches
    // (coherence ~ 0.80 => enclosure = 0.0) and hits opposing shores in narrow
    // harbors, canals, and coves (coherence < 0.45 => enclosure -> 1.0).
    var enclosure = 0.0;
    if (best_dist < 64.0) {
        var east = vec3<f32>(-up.y, up.x, 0.0);
        if (dot(east, east) < 1e-8) {
            east = vec3<f32>(0.0, 1.0, 0.0);
        }
        east = normalize(east);
        let north = cross(up, east);

        let full_dims_f = max(u.render_size.xy, vec2<f32>(1.0));
        let full_max_i = max(vec2<i32>(full_dims_f) - vec2<i32>(1), vec2<i32>(0));
        let c_center = u.view_proj * vec4<f32>(p_water, 1.0);
        let c_east = u.view_proj * vec4<f32>(east, 0.0);
        let c_north = u.view_proj * vec4<f32>(north, 0.0);
        let r_enc = clamp(best_dist + 18.0, 24.0, 52.0);
        let max_enc_h = r_enc * 1.45;
        let radial_dirs = array<vec2<f32>, 8>(
            vec2<f32>(1.0, 0.0),
            vec2<f32>(0.70710678, 0.70710678),
            vec2<f32>(0.0, 1.0),
            vec2<f32>(-0.70710678, 0.70710678),
            vec2<f32>(-1.0, 0.0),
            vec2<f32>(-0.70710678, -0.70710678),
            vec2<f32>(0.0, -1.0),
            vec2<f32>(0.70710678, -0.70710678),
        );
        var enc_dir_sum = vec2<f32>(0.0);
        var enc_hits = 0u;
        for (var k = 0u; k < 8u; k += 1u) {
            let d2 = radial_dirs[k];
            let c_tap = c_center + (c_east * d2.x + c_north * d2.y) * r_enc;
            if (c_tap.w <= 0.05) {
                continue;
            }
            let tuv = project_clip_to_uvz(c_tap).xy;
            if (tuv.x <= 0.002 || tuv.x >= 0.998 || tuv.y <= 0.002 || tuv.y >= 0.998) {
                continue;
            }
            let tpx = clamp(vec2<i32>(floor(tuv * full_dims_f)), vec2<i32>(0), full_max_i);
            let td = textureLoad(scene_depth_tex, tpx, 0);
            if (td <= 1e-6) {
                continue;
            }
            let tap_uv_c = (vec2<f32>(tpx) + vec2<f32>(0.5)) * inv_full;
            let p_tap = reconstruct_world_pos(u.inv_view_proj, tap_uv_c, td);
            let rel = p_tap - p_water;
            let rel_up = dot(rel, up);
            if (rel_up > min_land_up && rel_up < 64.0) {
                let rel_h = length(rel - up * rel_up);
                if (rel_h < max_enc_h) {
                    enc_hits += 1u;
                    enc_dir_sum += d2;
                    if (rel_h < best_dist) {
                        best_dist = rel_h;
                        best_land_up = rel_up;
                    }
                }
            }
        }
        if (enc_hits >= 4u) {
            let coherence = length(enc_dir_sum) / f32(enc_hits);
            enclosure = 1.0 - smoothstep(0.24, 0.62, coherence);
            if (enc_hits >= 6u && coherence < 0.50) {
                enclosure = max(enclosure, 0.85);
            }
        }
    }

    textureStore(
        shore_sdf_out,
        q,
        vec4<f32>(
            clamp(best_dist, 0.0, 120.0),
            clamp(enclosure, 0.0, 1.0),
            clamp(best_land_up, 0.0, 64.0),
            1.0,
        ),
    );
}
"#
    )
}

fn water_ssr_wgsl() -> String {
    format!(
        "{PREPASS_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: WaterPrepassUniform;
@group(0) @binding(1) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(2) var scene_hiz_tex: texture_2d<f32>;
@group(0) @binding(3) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(4) var cloud_color_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_clamp_samp: sampler;
@group(0) @binding(6) var ssr_out: texture_storage_2d<rgba16float, write>;

fn ssr_edge_fade(uv: vec2<f32>) -> f32 {
    let x = smoothstep(0.0, 0.10, uv.x) * smoothstep(0.0, 0.10, 1.0 - uv.x);
    let y = smoothstep(0.0, 0.08, uv.y) * smoothstep(0.0, 0.06, 1.0 - uv.y);
    return x * y;
}

@compute @workgroup_size(8, 8, 1)
fn cs_water_ssr(@builtin(global_invocation_id) id: vec3<u32>) {
    let h_dims = textureDimensions(ssr_out);
    if (id.x >= h_dims.x || id.y >= h_dims.y) {
        return;
    }
    let out_px = vec2<i32>(id.xy);
    if (u.flags.x <= 0.5) {
        textureStore(ssr_out, out_px, vec4<f32>(0.0));
        return;
    }

    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / max(u.grid_sizes.zw, vec2<f32>(1.0));
    let ray_hit = intersect_water_datum(u, uv, 28000.0);
    if (!ray_hit.valid) {
        textureStore(ssr_out, out_px, vec4<f32>(0.0));
        return;
    }

    let world_pos = ray_hit.pos;
    let cam_dist = ray_hit.dist;
    let sky_dist_fade = 1.0 - smoothstep(16000.0, 28000.0, cam_dist);
    if (sky_dist_fade <= 0.005) {
        textureStore(ssr_out, out_px, vec4<f32>(0.0));
        return;
    }

    let up = normalize(world_pos - u.planet_center.xyz);
    let view = -ray_hit.ray_dir;
    let v_up = max(dot(view, up), 0.0);
    // Steep downward incidence keeps Fresnel below the SSR gate even with waves.
    if (v_up > 0.90) {
        textureStore(ssr_out, out_px, vec4<f32>(0.0));
        return;
    }

    // Skip pixels already >= 90% covered by planar mirror reflections before touching
    // full-res `scene_depth_tex` or running 12-step Hi-Z DDA rays.
    if (u.flags.y > 0.5 && cam_dist < 3100.0) {
        let planar_dist_fade = 1.0 - smoothstep(2800.0, 4200.0, cam_dist);
        if (planar_dist_fade >= 0.90) {
            let d_plane = world_pos - u.water_plane_origin_h.xyz;
            let r_earth = max(u.planet_center.w, 1000.0);
            let plane_dist = abs(
                dot(d_plane, u.water_plane_normal_alt.xyz)
                    + dot(d_plane, d_plane) / (2.0 * r_earth),
            );
            let plane_w = 1.0 - smoothstep(1.5, 6.0, plane_dist);
            if (plane_w * planar_dist_fade >= 0.90) {
                let p_planar = project_clip_to_uvz(u.planar_view_proj * vec4<f32>(world_pos, 1.0));
                if (p_planar.w > 0.0) {
                    let p_edge = smoothstep(0.0, 0.05, p_planar.x)
                        * smoothstep(0.0, 0.05, 1.0 - p_planar.x)
                        * smoothstep(0.0, 0.05, p_planar.y)
                        * smoothstep(0.0, 0.05, 1.0 - p_planar.y);
                    if (plane_w * p_edge * planar_dist_fade >= 0.90) {
                        textureStore(ssr_out, out_px, vec4<f32>(0.0));
                        return;
                    }
                }
            }
        }
    }

    let full_dims = vec2<i32>(u.render_size.xy);
    let full_dims_f = u.render_size.xy;
    let full_max = max(full_dims - vec2<i32>(1), vec2<i32>(0));

    // Skip half-res pixels fully occluded by opaque terrain or buildings.
    let clip_water = u.view_proj * vec4<f32>(world_pos, 1.0);
    if (clip_water.w <= 0.05) {
        textureStore(ssr_out, out_px, vec4<f32>(0.0));
        return;
    }
    let z_water = clip_water.z / clip_water.w;
    let base_full = vec2<i32>(id.xy * 2u);
    let d00 = textureLoad(scene_depth_tex, clamp(base_full, vec2<i32>(0), full_max), 0);
    let d11 = textureLoad(
        scene_depth_tex,
        clamp(base_full + vec2<i32>(1, 1), vec2<i32>(0), full_max),
        0,
    );
    if (min(d00, d11) > z_water * 1.0005) {
        textureStore(ssr_out, out_px, vec4<f32>(0.0));
        return;
    }

    var r_dir = reflect(ray_hit.ray_dir, up);
    let r_up = dot(r_dir, up);
    if (r_up < 0.008) {
        r_dir = normalize(r_dir + up * (0.008 - r_up));
    }

    let ign = fract(
        52.9829189 * fract(dot(vec2<f32>(id.xy), vec2<f32>(0.06711056, 0.00583715))),
    );
    let march_dist_fade = 1.0 - smoothstep(2200.0, 4200.0, cam_dist);
    if (march_dist_fade > 0.005) {
        let hiz_base_f = max(u.hiz_params.xy, vec2<f32>(1.0));
        let hiz_base_u = vec2<u32>(hiz_base_f);
        let max_mip = clamp(i32(u.hiz_params.z) - 1, 0, 6);
        let start_mip = min(5, max_mip);

        let p0 = world_pos + up * max(0.05, cam_dist * 0.0005);
        let max_ray_m = min(max(cam_dist * 2.5, 480.0), 18000.0);
        let c0 = u.view_proj * vec4<f32>(p0, 1.0);
        if (c0.w > 0.05) {
            let near_z = max(c0.z, 1e-4);
            var c1 = u.view_proj * vec4<f32>(p0 + r_dir * max_ray_m, 1.0);
            if (c1.w < 0.05) {
                let clip_t = clamp((c0.w - 0.05) / max(c0.w - c1.w, 1e-5), 0.0, 1.0);
                c1 = mix(c0, c1, clip_t);
            }

            let s0 = project_clip_to_uvz(c0).xyz;
            let s1 = project_clip_to_uvz(c1).xyz;
            let ds = s1 - s0;
            if (dot(ds.xy, ds.xy) >= 1e-8) {
                var t_max = 1.0;
                if (ds.x > 1e-7) {
                    t_max = min(t_max, (1.0 - s0.x) / ds.x);
                } else if (ds.x < -1e-7) {
                    t_max = min(t_max, -s0.x / ds.x);
                }
                if (ds.y > 1e-7) {
                    t_max = min(t_max, (1.0 - s0.y) / ds.y);
                } else if (ds.y < -1e-7) {
                    t_max = min(t_max, -s0.y / ds.y);
                }
                if (t_max > 0.0) {
                    let min_step_t = max(
                        1.0 / max(max(abs(ds.x) * hiz_base_f.x, abs(ds.y) * hiz_base_f.y), 1.0),
                        1e-5,
                    );
                    var t = min_step_t * (1.25 + 0.85 * ign);
                    var mip = start_mip;

                    var hit = false;
                    var hit_uv = vec2<f32>(0.0);
                    var hit_dist = 0.0;
                    var hit_depth = 0.0;

                    for (var iter = 0u; iter < 16u; iter += 1u) {
                        if (t >= t_max) {
                            break;
                        }
                        let pos = s0 + ds * t;
                        if (pos.z <= 0.0 || pos.x <= 0.0 || pos.x >= 1.0 || pos.y <= 0.0 || pos.y >= 1.0) {
                            break;
                        }

                        let mip_dims_u = max(hiz_base_u >> vec2<u32>(u32(mip)), vec2<u32>(1u));
                        let mip_dims = vec2<f32>(mip_dims_u);
                        let cell = clamp(
                            vec2<i32>(floor(pos.xy * mip_dims)),
                            vec2<i32>(0),
                            vec2<i32>(mip_dims_u) - vec2<i32>(1),
                        );
                        // Accepts both R32Float (`max_z` in .r, .g = 0) and unified RG32Float
                        // (`min_z` in .r, `max_z` in .g, where max_z >= min_z >= 0).
                        let hiz_texel = textureLoad(scene_hiz_tex, cell, mip);
                        let hiz_d = max(hiz_texel.r, hiz_texel.g);

                        var tx = 1e9;
                        if (ds.x > 1e-7) {
                            tx = ((f32(cell.x) + 1.0) / mip_dims.x - s0.x) / ds.x;
                        } else if (ds.x < -1e-7) {
                            tx = (f32(cell.x) / mip_dims.x - s0.x) / ds.x;
                        }
                        var ty = 1e9;
                        if (ds.y > 1e-7) {
                            ty = ((f32(cell.y) + 1.0) / mip_dims.y - s0.y) / ds.y;
                        } else if (ds.y < -1e-7) {
                            ty = (f32(cell.y) / mip_dims.y - s0.y) / ds.y;
                        }
                        let t_exit = min(min(tx, ty), t_max);
                        let t_advance = max(t_exit + min_step_t * 0.06, t + min_step_t * 1.5);
                        let exit_z = s0.z + ds.z * t_exit;

                        if (min(pos.z, exit_z) > hiz_d) {
                            t = t_advance;
                            mip = min(mip + 1, start_mip);
                            continue;
                        }

                        if (mip > 0) {
                            mip -= 1;
                            continue;
                        }

                        var t_test = t;
                        if (pos.z > hiz_d && ds.z < -1e-7) {
                            t_test = clamp((hiz_d - s0.z) / ds.z, t, t_exit);
                        }
                        let test_pos = s0 + ds * t_test;
                        let full_px = clamp(vec2<i32>(test_pos.xy * full_dims_f), vec2<i32>(0), full_max);
                        let full_d = textureLoad(scene_depth_tex, full_px, 0);
                        if (full_d > 0.0 && test_pos.z <= full_d) {
                            let ray_lin_z = near_z / max(test_pos.z, 1e-7);
                            let hit_lin_z = near_z / max(full_d, 1e-7);
                            let behind_z = ray_lin_z - hit_lin_z;
                            let max_thick_fast = max(24.0, (hit_lin_z + cam_dist) * 0.18 + cam_dist * 0.03);
                            if (behind_z <= max_thick_fast) {
                                let p_hit = reconstruct_world_pos(u.inv_view_proj, test_pos.xy, full_d);
                                let above_water = dot(p_hit - world_pos, up) > -1.2;
                                let hit_d = length(p_hit - world_pos);
                                let behind = length(p_hit) * (full_d / max(test_pos.z, 1e-7) - 1.0);
                                let max_thick = max(18.0, hit_d * 0.14 + cam_dist * 0.025);
                                if (above_water && behind >= -1.8 && behind <= max_thick) {
                                    hit = true;
                                    hit_uv = test_pos.xy;
                                    hit_dist = hit_d;
                                    hit_depth = full_d;
                                    break;
                                }
                            }
                        }
                        t = t_advance;
                        mip = min(1, start_mip);
                    }

                    if (hit) {
                        let weight = clamp(ssr_edge_fade(hit_uv) * march_dist_fade, 0.0, 1.0);
                        let spread = clamp(
                            0.006 * (0.45 + 0.55 * smoothstep(10.0, 380.0, hit_dist)),
                            0.001,
                            0.012,
                        );
                        let offsets = array<f32, 2>(-0.5, 0.5);
                        var col_sum = vec3<f32>(0.0);
                        var w_sum = 0.0;
                        let max_allowed_d = hit_depth * 1.18;
                        for (var k = 0u; k < 2u; k += 1u) {
                            let suv = clamp(
                                hit_uv + vec2<f32>(0.0, offsets[k] * spread),
                                vec2<f32>(0.001),
                                vec2<f32>(0.999),
                            );
                            let tap_px = clamp(vec2<i32>(suv * full_dims_f), vec2<i32>(0), full_max);
                            let tap_d = textureLoad(scene_depth_tex, tap_px, 0);
                            if (tap_d <= 0.0) {
                                let tap_col = textureSampleLevel(scene_color_tex, linear_clamp_samp, suv, 0.0).rgb;
                                let cloud = textureSampleLevel(cloud_color_tex, linear_clamp_samp, suv, 0.0);
                                col_sum += max(mix(tap_col, cloud.rgb, cloud.a), vec3<f32>(0.0)) * 0.5;
                                w_sum += 0.5;
                            } else if (tap_d <= max_allowed_d) {
                                let tap_col = textureSampleLevel(scene_color_tex, linear_clamp_samp, suv, 0.0).rgb;
                                col_sum += max(tap_col, vec3<f32>(0.0)) * 0.5;
                                w_sum += 0.5;
                            }
                        }
                        var hit_col = vec3<f32>(0.0);
                        if (w_sum > 1e-4) {
                            hit_col = col_sum / w_sum;
                        } else {
                            let clamped_uv = clamp(hit_uv, vec2<f32>(0.001), vec2<f32>(0.999));
                            hit_col = max(
                                textureSampleLevel(scene_color_tex, linear_clamp_samp, clamped_uv, 0.0).rgb,
                                vec3<f32>(0.0),
                            );
                        }
                        // Store premultiplied radiance so bilinear filtering across
                        // water/land boundaries never creates dark halos.
                        textureStore(ssr_out, out_px, vec4<f32>(hit_col * weight, weight));
                        return;
                    }
                }
            }
        }
    }

    // No opaque terrain hit (or beyond SSR march range): check on-screen sky + clouds.
    let sky_proj = project_clip_to_uvz(u.view_proj * vec4<f32>(world_pos + r_dir * 24000.0, 1.0));
    if (sky_proj.w > 0.0
        && sky_proj.x > 0.01 && sky_proj.x < 0.99
        && sky_proj.y > 0.01 && sky_proj.y < 0.99) {
        let sky_px = clamp(vec2<i32>(sky_proj.xy * full_dims_f), vec2<i32>(0), full_max);
        let sky_d = textureLoad(scene_depth_tex, sky_px, 0);
        if (sky_d <= 0.0) {
            let sky_rgb = max(
                textureSampleLevel(scene_color_tex, linear_clamp_samp, sky_proj.xy, 0.0).rgb,
                vec3<f32>(0.0),
            );
            let cloud = textureSampleLevel(cloud_color_tex, linear_clamp_samp, sky_proj.xy, 0.0);
            let sky_with_clouds = mix(
                sky_rgb,
                max(cloud.rgb, vec3<f32>(0.0)),
                clamp(cloud.a, 0.0, 1.0),
            );
            let weight = clamp(ssr_edge_fade(sky_proj.xy) * sky_dist_fade, 0.0, 1.0);
            textureStore(ssr_out, out_px, vec4<f32>(sky_with_clouds * weight, weight));
            return;
        }
    }

    textureStore(ssr_out, out_px, vec4<f32>(0.0));
}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jfa_step_schedule_is_strictly_halving_and_converges_into_result_buffer() {
        assert_eq!(JFA_STEPS, [128, 64, 32, 16, 8, 4, 2, 1]);
        // Even pass count (8) ping-pongs seed A -> B -> ... -> A,
        // so `SizedTargets::jfa_result_view()` selects `jfa_a_view`.
        assert_eq!(JFA_STEPS.len() % 2, 0);
        for pair in JFA_STEPS.windows(2) {
            assert_eq!(pair[0], pair[1] * 2);
        }
        let max_quarter_reach: u32 = JFA_STEPS.iter().sum();
        assert_eq!(max_quarter_reach, 255);
        assert_eq!(max_quarter_reach * 4, 1020);
    }

    #[test]
    fn resize_dimensions_match_quarter_and_half_res_with_floor_one() {
        assert_eq!(quarter_dimensions(1920, 1080), (480, 270));
        assert_eq!(half_dimensions(1920, 1080), (960, 540));
        assert_eq!(quarter_dimensions(2560, 1440), (640, 360));
        assert_eq!(half_dimensions(2560, 1440), (1280, 720));
        assert_eq!(quarter_dimensions(3, 2), (1, 1));
        assert_eq!(half_dimensions(1, 0), (1, 1));
    }

    #[test]
    fn visible_water_fraction_clamps_and_handles_zero_tiles() {
        assert_eq!(visible_water_fraction(0, 0), 0.0);
        assert_eq!(visible_water_fraction(10, 0), 0.0);
        assert_eq!(visible_water_fraction(0, 480 * 270), 0.0);
        let half = visible_water_fraction(480 * 135, 480 * 270);
        assert!((half - 0.5).abs() < 1e-6);
        let occluded_river = visible_water_fraction(500, 480 * 270);
        assert!(occluded_river < 0.005);
        assert_eq!(visible_water_fraction(999_999, 100), 1.0);
    }

    #[test]
    fn uniform_layout_is_16_byte_aligned_and_populates_plane_height() {
        assert_eq!(std::mem::size_of::<WaterPrepassUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<WaterPrepassUniform>(), 304);
        assert_eq!(std::mem::size_of::<JfaStepUniform>(), 16);

        let wf = WaterFrameUniform::disabled(1920, 1080, 960, 540, 7, 1.732);
        let u = WaterPrepassUniform::build(
            Mat4::IDENTITY.to_cols_array_2d(),
            Mat4::IDENTITY.to_cols_array_2d(),
            [0.0, 0.0, -6_371_000.0, 6_371_000.0],
            &wf,
            Some((DVec3::new(0.0, 0.0, -85.0), DVec3::Z, 0.0)),
            1920,
            1080,
            0.1,
        );
        assert_eq!(u.flags[0], 1.0);
        assert_eq!(u.flags[1], 0.0);
        assert!((u.water_plane_origin_h[3] - 85.0).abs() < 1e-4);
        assert_eq!(u.grid_sizes, [480.0, 270.0, 960.0, 540.0]);
    }

    #[test]
    fn prepass_compute_shaders_parse_and_validate_with_naga() {
        let seed = shore_seed_wgsl();
        let resolve = shore_resolve_wgsl();
        let ssr = water_ssr_wgsl();
        for (name, src) in [
            ("cs_shore_seed", seed.as_str()),
            ("cs_shore_jfa", SHORE_JFA_WGSL),
            ("cs_shore_resolve", resolve.as_str()),
            ("cs_water_ssr", ssr.as_str()),
        ] {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|error| {
                panic!("{name} WGSL did not parse:\n{}", error.emit_to_string(src))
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
    fn water_surface_uses_isotropic_wave_lods_and_aerial_lut() {
        let src = include_str!("water_surface.wgsl");
        let code: String = src
            .lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !code.contains("textureSampleGrad"),
            "water_surface.wgsl must use explicit textureSampleLevel instead of 4x anisotropic textureSampleGrad"
        );
        assert!(code.contains("@group(0) @binding(8) var aerial_trans_lut"));
        assert!(code.contains("@group(0) @binding(9) var aerial_inscatter_lut"));
        assert!(code.contains("@group(0) @binding(10) var aerial_lut_samp"));
        assert!(code.contains("sample_water_aerial_lut("));
        assert_eq!(
            code.matches("sample_reflected_environment(").count(),
            1,
            "water_surface.wgsl must collapse reflected sky lookup to a single sample_reflected_environment call"
        );
        assert_eq!(
            code.matches("log2(").count(),
            1,
            "water_surface.wgsl must precompute a single log2() for all wave/noise/foam LODs"
        );
        let ssr = water_ssr_wgsl();
        assert!(ssr.contains("max(hiz_texel.r, hiz_texel.g)"));
    }
}

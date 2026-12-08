//! On-demand GPU-baked 8-view tree impostor atlas and instanced billboard renderer.
//!
//! Photographs each `TreeProfileId`'s `LOD 0` leaf-card mesh from 8 azimuths at
//! 2x supersampling (`64x96` per view, `512x96` atlas, 5 mips) into
//! tintable material-channel `albedo` and `normal` `texture_2d_array` atlases,
//! shaded at runtime via a calibrated 48-entry `FoliagePaletteGpu` uniform table.

use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use vearth_core::mesh::SurfaceVertex;
use vearth_gen::vegetation::{TREE_PROFILE_COUNT, TREE_PROFILES, TreeProfileId, foliage_palette};
use wgpu::util::DeviceExt;

const VIEWS: u32 = 8;
const CELL_W: u32 = 64;
const CELL_H: u32 = 96;
const ATLAS_W: u32 = CELL_W * VIEWS; // 512
const ATLAS_H: u32 = CELL_H; // 96
const MIP_LEVELS: u32 = 5; // 512x96 -> 256x48 -> 128x24 -> 64x12 -> 32x6
const BAKE_SS: u32 = 2;
const BAKE_W: u32 = ATLAS_W * BAKE_SS; // 1024
const BAKE_H: u32 = ATLAS_H * BAKE_SS; // 192
const BAKE_ELEVATION_RAD: f32 = 10.0 * std::f32::consts::PI / 180.0;

pub const MAX_TREE_IMPOSTORS: usize = 262_144;
const INITIAL_INSTANCE_CAPACITY: usize = 8_192;
const INITIAL_ARENA_CAPACITY: u32 = 65_536;
const MAX_ARENA_CAPACITY: u32 = 1_048_576;
const INITIAL_ACTIVE_CELLS_CAPACITY: usize = 256;
const CULL_WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct ImpostorFrameGpu {
    pub half_w: f32,
    pub half_h: f32,
    pub centre_y: f32,
    pub canonical_h: f32,
}

/// Uniform-aligned 48-entry filmic foliage palette uploaded to GPU shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct FoliagePaletteGpu {
    /// xyz: linear dark shadow core, w: per-instance autumn turn probability
    pub col_a_autumn_prob: [f32; 4],
    /// xyz: linear warm sunlit tips, w: silhouette_group (0..4)
    pub col_b_silhouette: [f32; 4],
    /// xyz: linear bark/twig reflectance, w: unused
    pub bark_pad: [f32; 4],
    /// xyz: linear autumn core reflectance, w: unused
    pub autumn_a_pad: [f32; 4],
    /// xyz: linear autumn sunlit tip reflectance, w: unused
    pub autumn_b_pad: [f32; 4],
}

/// Builds the 48-entry GPU uniform palette table from `vearth_gen::vegetation::foliage_palette`.
pub fn foliage_palettes_gpu() -> [FoliagePaletteGpu; TREE_PROFILE_COUNT] {
    std::array::from_fn(|idx| {
        let p = foliage_palette(TREE_PROFILES[idx].id);
        FoliagePaletteGpu {
            col_a_autumn_prob: [p.col_a[0], p.col_a[1], p.col_a[2], p.autumn_prob],
            col_b_silhouette: [
                p.col_b[0],
                p.col_b[1],
                p.col_b[2],
                f32::from(p.silhouette_group),
            ],
            bark_pad: [p.bark[0], p.bark[1], p.bark[2], 0.0],
            autumn_a_pad: [p.autumn_a[0], p.autumn_a[1], p.autumn_a[2], 0.0],
            autumn_b_pad: [p.autumn_b[0], p.autumn_b[1], p.autumn_b[2], 0.0],
        }
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TreeImpostorInstanceGpu {
    pub origin_scale: [f32; 4],
    pub axis_x_rnd: [f32; 4],
    pub axis_y_color: [f32; 4],
    pub axis_z_pad: [f32; 4],
    pub fade_meta: [f32; 4],
}

/// Cell-relative persistent GPU arena record for one tree impostor (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct CompactTreeImpostorGpu {
    /// xyz: tree.origin - cell_center_ecef as f32, w: scale (height_m / canonical_h)
    pub local_pos_scale: [f32; 4],
    /// xyz: tree local X axis (east rotated by yaw), w: per-tree random [0, 1)
    pub axis_x_rnd: [f32; 4],
    /// xyz: tree local Y axis (globe up), w: color_scale
    pub axis_y_color: [f32; 4],
    /// xyz: tree local Z axis (south rotated by yaw), w: f32::from_bits(profile_id | (season_class << 8))
    pub axis_z_meta: [f32; 4],
}

/// Per-frame active cell descriptor uploaded to GPU compute culling (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct ActiveImpostorCellGpu {
    /// xyz: (cell_center_ecef - cam_pos) as `vec3<f32>`, w: cell LOD fade
    pub cell_center_rel_fade: [f32; 4],
    /// x: impostor_blend, y: near_3d_blend,
    /// z: f32::from_bits(arena_offset), w: f32::from_bits(record_count)
    pub blend_and_range: [f32; 4],
    /// x: prefix_sum_start, y: total_candidate_count, z: 0, w: 0
    pub prefix_pad: [u32; 4],
}

/// Allocation handle inside [`TreeImpostorSystem`]'s persistent GPU arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpostorArenaHandle {
    pub offset: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct VisibleImpostorRefGpu {
    record_idx: u32,
    cell_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ImpostorCullParamsGpu {
    cell_count: u32,
    total_candidates: u32,
    max_visible: u32,
    min_screen_px: f32,
    max_dist_m: f32,
    viewport_h: f32,
    proj_y: f32,
    _pad: u32,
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

const IMPOSTOR_CULL_WGSL: &str = r#"
struct CullParams {
    cell_count: u32,
    total_candidates: u32,
    max_visible: u32,
    min_screen_px: f32,
    max_dist_m: f32,
    viewport_h: f32,
    proj_y: f32,
    _pad: u32,
    frustum_planes: array<vec4<f32>, 6>,
};

struct ImpostorFrame {
    half_w: f32,
    half_h: f32,
    centre_y: f32,
    canonical_h: f32,
};

struct CompactTreeImpostor {
    local_pos_scale: vec4<f32>,
    axis_x_rnd: vec4<f32>,
    axis_y_color: vec4<f32>,
    axis_z_meta: vec4<f32>,
};

struct ActiveImpostorCell {
    cell_center_rel_fade: vec4<f32>,
    blend_and_range: vec4<f32>,
    prefix_pad: vec4<u32>,
};

struct VisibleImpostorRef {
    record_idx: u32,
    cell_idx: u32,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var<uniform> frames: array<ImpostorFrame, 48>;
@group(0) @binding(2) var<storage, read> arena: array<CompactTreeImpostor>;
@group(0) @binding(3) var<storage, read> active_cells: array<ActiveImpostorCell>;
@group(0) @binding(4) var<storage, read_write> visible_refs: array<VisibleImpostorRef>;
@group(0) @binding(5) var<storage, read_write> indirect: DrawIndirectArgs;

@compute @workgroup_size(64)
fn cs_cull_impostors(@builtin(global_invocation_id) gid_vec: vec3<u32>) {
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
    let record_count = bitcast<u32>(cell.blend_and_range.w);
    if (local_idx >= record_count) {
        return;
    }

    let cell_fade = cell.cell_center_rel_fade.w;
    let impostor_blend = cell.blend_and_range.x;
    let near_3d_blend = cell.blend_and_range.y;
    if (cell_fade == 0.0 || impostor_blend <= 0.0 || near_3d_blend >= 1.0 || impostor_blend <= near_3d_blend) {
        return;
    }

    let arena_offset = bitcast<u32>(cell.blend_and_range.z);
    let record_idx = arena_offset + local_idx;
    let rec = arena[record_idx];

    let root_rel = cell.cell_center_rel_fade.xyz + rec.local_pos_scale.xyz;
    let dist_sq = dot(root_rel, root_rel);
    if (dist_sq > params.max_dist_m * params.max_dist_m) {
        return;
    }

    let meta_bits = bitcast<u32>(rec.axis_z_meta.w);
    let profile_id = min(meta_bits & 255u, 47u);
    let frame = frames[profile_id];
    let scale = rec.local_pos_scale.w;
    let height_m = frame.canonical_h * scale;
    let dist = max(sqrt(dist_sq), 1.0);
    let px_h = (height_m * params.proj_y * params.viewport_h * 0.5) / dist;
    if (px_h < params.min_screen_px) {
        return;
    }

    let up = rec.axis_y_color.xyz;
    let sphere_center = root_rel + up * (frame.centre_y * scale);
    let cull_radius = max(max(frame.half_w, frame.half_h) * scale * 1.15, height_m * 0.65);
    for (var p = 0u; p < 6u; p = p + 1u) {
        let plane = params.frustum_planes[p];
        if (dot(plane.xyz, sphere_center) + plane.w + cull_radius < 0.0) {
            return;
        }
    }

    if (atomicLoad(&indirect.instance_count) >= params.max_visible) {
        return;
    }
    let out_idx = atomicAdd(&indirect.instance_count, 1u);
    if (out_idx < params.max_visible) {
        visible_refs[out_idx] = VisibleImpostorRef(record_idx, cell_idx);
    }
}

@compute @workgroup_size(1)
fn cs_finalize_impostors() {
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BakeU {
    view_proj: [f32; 16],
    /// x: canonical_h, y: crown_base_y, z: 0.0, w: 0.0
    params: [f32; 4],
}

pub struct TreeImpostorSystem {
    albedo_tex: wgpu::Texture,
    normal_tex: wgpu::Texture,
    albedo_array_view: wgpu::TextureView,
    normal_array_view: wgpu::TextureView,
    sampler: wgpu::Sampler,

    bake_u_bgl: wgpu::BindGroupLayout,
    bake_src_bgl: wgpu::BindGroupLayout,

    bake_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    mip_pipeline: wgpu::RenderPipeline,

    render_bgl: wgpu::BindGroupLayout,
    render_pipeline: wgpu::RenderPipeline,
    frames: [ImpostorFrameGpu; TREE_PROFILE_COUNT],
    frames_buf: wgpu::Buffer,
    palettes_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    instance_capacity: usize,
    render_bg: wgpu::BindGroup,
    baked: [bool; TREE_PROFILE_COUNT],
    hdr_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,

    // Persistent GPU arena + compute culling + indirect draw path.
    render_indirect_bgl: wgpu::BindGroupLayout,
    render_indirect_pipeline: wgpu::RenderPipeline,
    render_indirect_bg: wgpu::BindGroup,
    cull_bgl: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    cull_bg: wgpu::BindGroup,
    cull_params_buf: wgpu::Buffer,
    arena_buf: wgpu::Buffer,
    arena_mirror: Vec<CompactTreeImpostorGpu>,
    arena_allocator: RangeAllocator,
    active_cells_buf: wgpu::Buffer,
    active_cells_capacity: usize,
    active_cells_scratch: Vec<ActiveImpostorCellGpu>,
    visible_refs_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    last_cull_candidates: u32,
}

impl TreeImpostorSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        globals_bgl: &wgpu::BindGroupLayout,
        atlas_bgl: &wgpu::BindGroupLayout,
        sun_shadow_receiver_bgl: &wgpu::BindGroupLayout,
        hdr_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        multisample: wgpu::MultisampleState,
        render_shader_source: &str,
    ) -> Self {
        let array_desc = |label| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: TREE_PROFILE_COUNT as u32,
            },
            mip_level_count: MIP_LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        };
        let albedo_tex = device.create_texture(&array_desc("tree-impostor-albedo"));
        let normal_tex = device.create_texture(&array_desc("tree-impostor-normal"));
        let array_view_desc = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        };
        let albedo_array_view = albedo_tex.create_view(&array_view_desc);
        let normal_array_view = normal_tex.create_view(&array_view_desc);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tree-impostor-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 1,
            ..Default::default()
        });

        let bake_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tree-impostor-bake"),
            source: wgpu::ShaderSource::Wgsl(include_str!("tree_impostor_bake.wgsl").into()),
        });

        let bake_u_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tree-impostor-bake-u"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<BakeU>() as u64),
                },
                count: None,
            }],
        });

        let bake_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tree-impostor-bake-layout"),
            bind_group_layouts: &[Some(&bake_u_bgl), Some(atlas_bgl)],
            immediate_size: 0,
        });
        let bake_targets = [
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ];
        let bake_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tree-impostor-bake"),
            layout: Some(&bake_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &bake_shader,
                entry_point: Some("vs_bake"),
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
                module: &bake_shader,
                entry_point: Some("fs_bake"),
                compilation_options: Default::default(),
                targets: &bake_targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let bake_src_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tree-impostor-src"),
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let fs_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tree-impostor-mip-layout"),
            bind_group_layouts: &[Some(&bake_src_bgl)],
            immediate_size: 0,
        });
        let make_fs_pipeline = |label, entry| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&fs_layout),
                vertex: wgpu::VertexState {
                    module: &bake_shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &bake_shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &bake_targets,
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let downsample_pipeline = make_fs_pipeline("tree-impostor-downsample", "fs_downsample");
        let mip_pipeline = make_fs_pipeline("tree-impostor-mip", "fs_mip");

        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tree-impostor-render"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            (std::mem::size_of::<ImpostorFrameGpu>() * TREE_PROFILE_COUNT) as u64,
                        ),
                    },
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
                        view_dimension: wgpu::TextureViewDimension::D2Array,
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
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            (std::mem::size_of::<FoliagePaletteGpu>() * TREE_PROFILE_COUNT) as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });

        let render_indirect_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tree-impostor-render-indirect"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                (std::mem::size_of::<ImpostorFrameGpu>() * TREE_PROFILE_COUNT)
                                    as u64,
                            ),
                        },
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
                            view_dimension: wgpu::TextureViewDimension::D2Array,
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
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                (std::mem::size_of::<FoliagePaletteGpu>() * TREE_PROFILE_COUNT)
                                    as u64,
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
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

        let (render_pipeline, render_indirect_pipeline) = Self::create_render_pipelines(
            device,
            globals_bgl,
            &render_bgl,
            &render_indirect_bgl,
            sun_shadow_receiver_bgl,
            hdr_format,
            depth_format,
            multisample,
            render_shader_source,
        );

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tree-impostor-cull-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            ImpostorCullParamsGpu,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            (std::mem::size_of::<ImpostorFrameGpu>() * TREE_PROFILE_COUNT) as u64,
                        ),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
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
            label: Some("tree-impostor-cull"),
            source: wgpu::ShaderSource::Wgsl(IMPOSTOR_CULL_WGSL.into()),
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tree-impostor-cull-layout"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tree-impostor-cull"),
            layout: Some(&cull_layout),
            module: &cull_shader,
            entry_point: Some("cs_cull_impostors"),
            compilation_options: Default::default(),
            cache: None,
        });
        let finalize_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tree-impostor-cull-finalize"),
            layout: Some(&cull_layout),
            module: &cull_shader,
            entry_point: Some("cs_finalize_impostors"),
            compilation_options: Default::default(),
            cache: None,
        });

        let frames: [ImpostorFrameGpu; TREE_PROFILE_COUNT] = std::array::from_fn(|idx| {
            let canonical_h =
                vearth_gen::tree_render::canonical_height(TREE_PROFILES[idx].id).max(0.5);
            ImpostorFrameGpu {
                half_w: (canonical_h * 0.35).max(0.5),
                half_h: (canonical_h * 0.55).max(0.5),
                centre_y: canonical_h * 0.5,
                canonical_h,
            }
        });
        let frames_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree-impostor-frames"),
            contents: bytemuck::cast_slice(&frames),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let palettes = foliage_palettes_gpu();
        let palettes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree-impostor-palettes"),
            contents: bytemuck::cast_slice(&palettes),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree-impostor-instances"),
            size: (INITIAL_INSTANCE_CAPACITY * std::mem::size_of::<TreeImpostorInstanceGpu>())
                as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let render_bg = Self::build_render_bg(
            device,
            &render_bgl,
            &instance_buf,
            &frames_buf,
            &albedo_array_view,
            &normal_array_view,
            &sampler,
            &palettes_buf,
        );

        let cull_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree-impostor-cull-params"),
            contents: bytemuck::bytes_of(&ImpostorCullParamsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let arena_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree-impostor-arena"),
            size: (INITIAL_ARENA_CAPACITY as usize * std::mem::size_of::<CompactTreeImpostorGpu>())
                as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let active_cells_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree-impostor-active-cells"),
            size: (INITIAL_ACTIVE_CELLS_CAPACITY * std::mem::size_of::<ActiveImpostorCellGpu>())
                as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_refs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree-impostor-visible-refs"),
            size: (MAX_TREE_IMPOSTORS * std::mem::size_of::<VisibleImpostorRefGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let init_args = DrawIndirectArgsGpu {
            vertex_count: 6,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        let indirect_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree-impostor-indirect-args"),
            contents: bytemuck::bytes_of(&init_args),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });

        let render_indirect_bg = Self::build_render_indirect_bg(
            device,
            &render_indirect_bgl,
            &frames_buf,
            &albedo_array_view,
            &normal_array_view,
            &sampler,
            &palettes_buf,
            &arena_buf,
            &active_cells_buf,
            &visible_refs_buf,
        );
        let cull_bg = Self::build_cull_bg(
            device,
            &cull_bgl,
            &cull_params_buf,
            &frames_buf,
            &arena_buf,
            &active_cells_buf,
            &visible_refs_buf,
            &indirect_args_buf,
        );

        Self {
            albedo_tex,
            normal_tex,
            albedo_array_view,
            normal_array_view,
            sampler,
            bake_u_bgl,
            bake_src_bgl,
            bake_pipeline,
            downsample_pipeline,
            mip_pipeline,
            render_bgl,
            render_pipeline,
            frames,
            frames_buf,
            palettes_buf,
            instance_buf,
            instance_capacity: INITIAL_INSTANCE_CAPACITY,
            render_bg,
            baked: [false; TREE_PROFILE_COUNT],
            hdr_format,
            depth_format,
            render_indirect_bgl,
            render_indirect_pipeline,
            render_indirect_bg,
            cull_bgl,
            cull_pipeline,
            finalize_pipeline,
            cull_bg,
            cull_params_buf,
            arena_buf,
            arena_mirror: vec![CompactTreeImpostorGpu::default(); INITIAL_ARENA_CAPACITY as usize],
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
        render_bgl: &wgpu::BindGroupLayout,
        render_indirect_bgl: &wgpu::BindGroupLayout,
        sun_shadow_receiver_bgl: &wgpu::BindGroupLayout,
        hdr_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        multisample: wgpu::MultisampleState,
        render_shader_source: &str,
    ) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tree-impostor"),
            source: wgpu::ShaderSource::Wgsl(render_shader_source.into()),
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
                    entry_point: Some("fs_impostor"),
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
        let render_pipeline = make_pipeline("tree-impostor", render_bgl, "vs_impostor");
        let render_indirect_pipeline = make_pipeline(
            "tree-impostor-indirect",
            render_indirect_bgl,
            "vs_impostor_indirect",
        );
        (render_pipeline, render_indirect_pipeline)
    }

    pub fn rebuild_pipeline_for_aa(
        &mut self,
        device: &wgpu::Device,
        globals_bgl: &wgpu::BindGroupLayout,
        sun_shadow_receiver_bgl: &wgpu::BindGroupLayout,
        multisample: wgpu::MultisampleState,
        render_shader_source: &str,
    ) {
        let (render_pipeline, render_indirect_pipeline) = Self::create_render_pipelines(
            device,
            globals_bgl,
            &self.render_bgl,
            &self.render_indirect_bgl,
            sun_shadow_receiver_bgl,
            self.hdr_format,
            self.depth_format,
            multisample,
            render_shader_source,
        );
        self.render_pipeline = render_pipeline;
        self.render_indirect_pipeline = render_indirect_pipeline;
    }

    #[allow(clippy::too_many_arguments)]
    fn build_render_indirect_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frames_buf: &wgpu::Buffer,
        albedo_view: &wgpu::TextureView,
        normal_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        palettes_buf: &wgpu::Buffer,
        arena_buf: &wgpu::Buffer,
        active_cells_buf: &wgpu::Buffer,
        visible_refs_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tree-impostor-render-indirect-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frames_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: palettes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: arena_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: active_cells_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: visible_refs_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cull_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        cull_params_buf: &wgpu::Buffer,
        frames_buf: &wgpu::Buffer,
        arena_buf: &wgpu::Buffer,
        active_cells_buf: &wgpu::Buffer,
        visible_refs_buf: &wgpu::Buffer,
        indirect_args_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tree-impostor-cull-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cull_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frames_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: arena_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: active_cells_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: visible_refs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: indirect_args_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn rebuild_arena_bgs(&mut self, device: &wgpu::Device) {
        self.render_indirect_bg = Self::build_render_indirect_bg(
            device,
            &self.render_indirect_bgl,
            &self.frames_buf,
            &self.albedo_array_view,
            &self.normal_array_view,
            &self.sampler,
            &self.palettes_buf,
            &self.arena_buf,
            &self.active_cells_buf,
            &self.visible_refs_buf,
        );
        self.cull_bg = Self::build_cull_bg(
            device,
            &self.cull_bgl,
            &self.cull_params_buf,
            &self.frames_buf,
            &self.arena_buf,
            &self.active_cells_buf,
            &self.visible_refs_buf,
            &self.indirect_args_buf,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn build_render_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        instance_buf: &wgpu::Buffer,
        frames_buf: &wgpu::Buffer,
        albedo_view: &wgpu::TextureView,
        normal_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        palettes_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tree-impostor-render-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: instance_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frames_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: palettes_buf.as_entire_binding(),
                },
            ],
        })
    }

    pub fn canonical_height(&self, profile: TreeProfileId) -> f32 {
        let idx = profile as usize;
        if self.baked[idx] {
            self.frames[idx].canonical_h
        } else {
            vearth_gen::tree_render::canonical_height(profile)
        }
    }

    pub fn frame_of(&self, profile: TreeProfileId) -> ImpostorFrameGpu {
        self.frames[profile as usize]
    }

    /// Bake any requested profiles not yet in the GPU atlas. Runs on-demand
    /// before the main world pass with zero CPU readbacks.
    pub fn ensure_profiles_baked(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas_bg: &wgpu::BindGroup,
        profiles: &[TreeProfileId],
    ) {
        let mut to_bake = Vec::new();
        for &profile in profiles {
            let idx = profile as usize;
            if idx < TREE_PROFILE_COUNT && !self.baked[idx] {
                self.baked[idx] = true;
                to_bake.push(profile);
            }
        }
        if to_bake.is_empty() {
            return;
        }

        let mut bake_jobs = Vec::with_capacity(to_bake.len());
        let mut uniform_bytes = vec![0u8; 256 * VIEWS as usize * to_bake.len()];
        let (sin_e, cos_e) = BAKE_ELEVATION_RAD.sin_cos();
        for profile in to_bake {
            let idx = profile as usize;
            let asset = vearth_gen::tree_mesh::build_tree_mesh(profile, 0);
            if asset.mesh.vertices.is_empty() || asset.mesh.indices.is_empty() {
                continue;
            }
            let half_w = (asset.radius_m * 1.06).max(0.5);
            let half_h =
                (asset.height_m * 0.5 * cos_e + asset.radius_m * sin_e * 0.85 + 0.18).max(0.5);
            let centre_y = asset.height_m * 0.5;
            let canonical_h = asset.height_m.max(0.1);
            let crown_base_y = canonical_h * TREE_PROFILES[idx].crown_base;
            self.frames[idx] = ImpostorFrameGpu {
                half_w,
                half_h,
                centre_y,
                canonical_h,
            };

            let job_idx = bake_jobs.len();
            let cam_dist = (half_w.max(half_h) * 4.0).max(40.0);
            let ortho = glam::camera::rh::proj::directx::orthographic(
                -half_w,
                half_w,
                -half_h,
                half_h,
                0.1,
                cam_dist * 2.5,
            );
            let target = Vec3::new(0.0, centre_y, 0.0);
            for view in 0..VIEWS {
                let angle = view as f32 * (TAU / VIEWS as f32);
                let (sa, ca) = angle.sin_cos();
                let eye = target + Vec3::new(sa * cos_e, sin_e, ca * cos_e) * cam_dist;
                let view_mat = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
                let vp = ortho * view_mat;
                let u = BakeU {
                    view_proj: vp.to_cols_array(),
                    params: [canonical_h, crown_base_y, 0.0, 0.0],
                };
                let off = (job_idx * VIEWS as usize + view as usize) * 256;
                uniform_bytes[off..off + std::mem::size_of::<BakeU>()]
                    .copy_from_slice(bytemuck::bytes_of(&u));
            }
            bake_jobs.push((idx, asset));
        }
        if bake_jobs.is_empty() {
            return;
        }
        uniform_bytes.truncate(256 * VIEWS as usize * bake_jobs.len());

        // Lazy-allocate temporary supersampled bake targets for this batch and
        // drop them after submission so they do not occupy permanent VRAM.
        let bake_desc = |label| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: BAKE_W,
                height: BAKE_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        };
        let bake_albedo_tex = device.create_texture(&bake_desc("tree-impostor-bake-albedo"));
        let bake_normal_tex = device.create_texture(&bake_desc("tree-impostor-bake-normal"));
        let bake_albedo_view = bake_albedo_tex.create_view(&Default::default());
        let bake_normal_view = bake_normal_tex.create_view(&Default::default());
        let bake_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tree-impostor-bake-depth"),
            size: wgpu::Extent3d {
                width: BAKE_W,
                height: BAKE_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let bake_depth_view = bake_depth_tex.create_view(&Default::default());
        let bake_downsample_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tree-impostor-downsample-bg"),
            layout: &self.bake_src_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&bake_albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bake_normal_view),
                },
            ],
        });
        let bake_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree-impostor-bake-u-buf"),
            contents: &uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bake_u_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tree-impostor-bake-u-bg"),
            layout: &self.bake_u_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &bake_u_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<BakeU>() as u64),
                }),
            }],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tree-impostor-bake-enc"),
        });

        for (job_idx, (idx, asset)) in bake_jobs.into_iter().enumerate() {
            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tree-impostor-bake-vb"),
                contents: bytemuck::cast_slice(&asset.mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tree-impostor-bake-ib"),
                contents: bytemuck::cast_slice(&asset.mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

            // 1. Render 8 azimuth views into the 2x supersampled MRT.
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tree-impostor-bake-views"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &bake_albedo_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &bake_normal_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.5,
                                    g: 0.85,
                                    b: 0.5,
                                    a: 0.5,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &bake_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&self.bake_pipeline);
                rp.set_bind_group(1, atlas_bg, &[]);
                rp.set_vertex_buffer(0, vbuf.slice(..));
                rp.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                let vp_w = (CELL_W * BAKE_SS) as f32;
                let vp_h = BAKE_H as f32;
                let base_offset = (job_idx as u32) * VIEWS * 256;
                for view in 0..VIEWS {
                    let x = view * CELL_W * BAKE_SS;
                    rp.set_viewport(x as f32, 0.0, vp_w, vp_h, 0.0, 1.0);
                    rp.set_scissor_rect(x, 0, CELL_W * BAKE_SS, BAKE_H);
                    rp.set_bind_group(0, &bake_u_bg, &[base_offset + view * 256]);
                    rp.draw_indexed(0..asset.mesh.indices.len() as u32, 0, 0..1);
                }
            }

            // 2. Downsample 2x supersampled MRT -> mip 0 of layer `idx`.
            let layer = idx as u32;
            let mip_view = |tex: &wgpu::Texture, mip: u32| {
                tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            };
            let mut prev_albedo_view = mip_view(&self.albedo_tex, 0);
            let mut prev_normal_view = mip_view(&self.normal_tex, 0);
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tree-impostor-downsample"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &prev_albedo_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &prev_normal_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&self.downsample_pipeline);
                rp.set_bind_group(0, &bake_downsample_bg, &[]);
                rp.draw(0..3, 0..1);
            }

            // 3. Generate coverage-preserving mips 1..MIP_LEVELS clamped inside each view.
            for mip in 1..MIP_LEVELS {
                let dst_albedo = mip_view(&self.albedo_tex, mip);
                let dst_normal = mip_view(&self.normal_tex, mip);
                let src_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tree-impostor-mip-src"),
                    layout: &self.bake_src_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&prev_albedo_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&prev_normal_view),
                        },
                    ],
                });
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tree-impostor-mip"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &dst_albedo,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &dst_normal,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&self.mip_pipeline);
                rp.set_bind_group(0, &src_bg, &[]);
                rp.draw(0..3, 0..1);
                prev_albedo_view = dst_albedo;
                prev_normal_view = dst_normal;
            }
        }

        queue.submit(std::iter::once(enc.finish()));
        queue.write_buffer(&self.frames_buf, 0, bytemuck::cast_slice(&self.frames));
    }

    /// Uploads a cell's compact impostor records once into the persistent GPU arena.
    pub fn allocate_cell(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        records: &[CompactTreeImpostorGpu],
    ) -> Option<ImpostorArenaHandle> {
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
                    .resize(new_cap as usize, CompactTreeImpostorGpu::default());
                self.arena_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tree-impostor-arena"),
                    size: (new_cap as usize * std::mem::size_of::<CompactTreeImpostorGpu>()) as u64,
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
            (start * std::mem::size_of::<CompactTreeImpostorGpu>()) as u64,
            bytemuck::cast_slice(records),
        );
        Some(ImpostorArenaHandle { offset, count })
    }

    /// Returns a cell's arena range to the coalescing free list.
    pub fn free_cell(&mut self, handle: ImpostorArenaHandle) {
        self.arena_allocator.free(handle.offset, handle.count);
    }

    pub fn arena_bytes(&self) -> u64 {
        (self.arena_allocator.capacity() as usize * std::mem::size_of::<CompactTreeImpostorGpu>())
            as u64
    }

    /// Uploads only the active cell table and dispatches GPU frustum/distance/sub-pixel culling.
    /// Returns `(total_candidates, upload_bytes)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        active_cells: &[ActiveImpostorCellGpu],
        frustum_planes: [[f32; 4]; 6],
        max_dist_m: f32,
        min_screen_px: f32,
        viewport_h: f32,
        proj_y: f32,
    ) -> (u32, u64) {
        self.active_cells_scratch.clear();
        let mut total_candidates = 0u32;
        for &cell in active_cells {
            let count = cell.blend_and_range[3].to_bits();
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
            vertex_count: 6,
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
                label: Some("tree-impostor-active-cells"),
                size: (new_cap * std::mem::size_of::<ActiveImpostorCellGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.active_cells_capacity = new_cap;
            self.rebuild_arena_bgs(device);
        }

        let cell_bytes = bytemuck::cast_slice(&self.active_cells_scratch);
        queue.write_buffer(&self.active_cells_buf, 0, cell_bytes);
        upload_bytes += cell_bytes.len() as u64;

        let cull_params = ImpostorCullParamsGpu {
            cell_count: self.active_cells_scratch.len() as u32,
            total_candidates,
            max_visible: MAX_TREE_IMPOSTORS as u32,
            min_screen_px,
            max_dist_m,
            viewport_h,
            proj_y,
            _pad: 0,
            frustum_planes,
        };
        queue.write_buffer(&self.cull_params_buf, 0, bytemuck::bytes_of(&cull_params));
        upload_bytes += std::mem::size_of::<ImpostorCullParamsGpu>() as u64;

        let workgroups = total_candidates.div_ceil(CULL_WORKGROUP_SIZE).min(65_535);
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tree-impostor-cull"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.cull_pipeline);
            cp.set_bind_group(0, &self.cull_bg, &[]);
            cp.dispatch_workgroups(workgroups, 1, 1);
        }
        if total_candidates > MAX_TREE_IMPOSTORS as u32 {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tree-impostor-cull-finalize"),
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
        rp.set_pipeline(&self.render_indirect_pipeline);
        rp.set_bind_group(0, globals_bg, &[]);
        rp.set_bind_group(1, &self.render_indirect_bg, &[]);
        rp.set_bind_group(2, sun_shadow_receiver_bg, &[]);
        rp.draw_indirect(&self.indirect_args_buf, 0);
    }

    pub fn upload_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[TreeImpostorInstanceGpu],
    ) {
        if instances.is_empty() {
            return;
        }
        if instances.len() > self.instance_capacity {
            let new_cap = instances.len().next_power_of_two().min(MAX_TREE_IMPOSTORS);
            self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tree-impostor-instances"),
                size: (new_cap * std::mem::size_of::<TreeImpostorInstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_capacity = new_cap;
            self.render_bg = Self::build_render_bg(
                device,
                &self.render_bgl,
                &self.instance_buf,
                &self.frames_buf,
                &self.albedo_array_view,
                &self.normal_array_view,
                &self.sampler,
                &self.palettes_buf,
            );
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
        instance_count: u32,
    ) {
        if instance_count == 0 {
            return;
        }
        let count = instance_count.min(self.instance_capacity as u32);
        rp.set_pipeline(&self.render_pipeline);
        rp.set_bind_group(0, globals_bg, &[]);
        rp.set_bind_group(1, &self.render_bg, &[]);
        rp.set_bind_group(2, sun_shadow_bg, &[]);
        rp.draw(0..6, 0..count);
    }

    pub fn pack_meta(profile: TreeProfileId) -> f32 {
        let season = TREE_PROFILES[profile as usize].foliage.season as u32;
        let bits = (profile as u32 & 0xff) | ((season & 0x0f) << 8);
        f32::from_bits(bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foliage_palettes_gpu_is_uniform_aligned_and_valid() {
        assert_eq!(std::mem::size_of::<FoliagePaletteGpu>(), 80);
        let palettes = foliage_palettes_gpu();
        assert_eq!(palettes.len(), TREE_PROFILE_COUNT);
        for pal in palettes {
            assert!(pal.col_b_silhouette[3] >= 0.0 && pal.col_b_silhouette[3] <= 4.0);
            assert!(pal.col_a_autumn_prob[3] >= 0.0 && pal.col_a_autumn_prob[3] <= 0.98);
        }
    }

    #[test]
    fn impostor_wgsl_shaders_parse_and_validate() {
        let bake_src = include_str!("tree_impostor_bake.wgsl");
        let bake_mod = naga::front::wgsl::parse_str(bake_src).expect("parse tree_impostor_bake");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&bake_mod)
        .expect("validate tree_impostor_bake");

        let render_src = [
            "diagnostic(off, derivative_uniformity);",
            include_str!("lookdev_uniform.wgsl"),
            include_str!("aerial_perspective.wgsl"),
            include_str!("cloud_shadow_common.wgsl"),
            include_str!("cloud_shadow_sample.wgsl"),
            include_str!("tree_impostor.wgsl"),
        ]
        .join("\n");
        let render_mod =
            naga::front::wgsl::parse_str(&render_src).expect("parse tree_impostor render");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&render_mod)
        .expect("validate tree_impostor render");

        let cull_mod = naga::front::wgsl::parse_str(IMPOSTOR_CULL_WGSL).unwrap_or_else(|e| {
            panic!(
                "tree_impostor cull wgsl parse error:\n{}",
                e.emit_to_string(IMPOSTOR_CULL_WGSL)
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&cull_mod)
        .expect("validate tree_impostor cull");
    }

    #[test]
    fn gpu_driven_impostor_layouts_and_arena_allocator_invariants() {
        assert_eq!(std::mem::size_of::<CompactTreeImpostorGpu>(), 64);
        assert_eq!(std::mem::size_of::<ActiveImpostorCellGpu>(), 48);
        assert_eq!(std::mem::size_of::<VisibleImpostorRefGpu>(), 8);
        assert_eq!(std::mem::size_of::<ImpostorCullParamsGpu>(), 128);
        assert_eq!(std::mem::size_of::<DrawIndirectArgsGpu>(), 16);

        let mut alloc = RangeAllocator::new(32);
        assert_eq!(alloc.high_water(), 0);
        let a = alloc.allocate(10).unwrap();
        let b = alloc.allocate(12).unwrap();
        let c = alloc.allocate(10).unwrap();
        assert_eq!((a, b, c), (0, 10, 22));
        assert_eq!(alloc.high_water(), 32);
        assert_eq!(alloc.allocate(1), None);

        alloc.free(b, 12);
        assert_eq!(alloc.allocate(8), Some(10));
        assert_eq!(alloc.free_ranges, vec![(18, 4)]);
        alloc.free(a, 10);
        alloc.free(10, 8);
        assert_eq!(alloc.free_ranges, vec![(0, 22)]);
        alloc.free(c, 10);
        assert_eq!(alloc.free_ranges, vec![(0, 32)]);
        assert_eq!(alloc.high_water(), 0);

        let d = alloc.allocate(24).unwrap();
        assert_eq!(d, 0);
        alloc.grow_to(64);
        assert_eq!(alloc.capacity(), 64);
        assert_eq!(alloc.free_ranges, vec![(24, 40)]);
    }
}

//! Resident GPU Virtual Terrain Material Atlas (`4,096` slots of `64×64`
//! pre-baked natural terrain albedo/roughness + tangent-space normal delta).
//!
//! Each resident `is_terrain_only` cell (`L11..=L19`) is hardware-rasterized
//! ONCE into its assigned `(layer, tx, ty)` `64×64` viewport using the exact
//! production `terrain_surface_material_at_elev` / `farmland_surface_material`
//! shader (`terrain_bake_entry.wgsl`), then shaded every subsequent frame by
//! the ultra-slim standalone `terrain_baked.wgsl` pipeline (2 atlas taps +
//! close-range detail / cliff anti-stretch + live sun/shadow/snow/wet/aerial).

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};

use bytemuck::{Pod, Zeroable};
use vearth_core::mesh::{PackedSurfaceVertex, SurfaceVertex};

pub const ATLAS_LAYERS: u32 = 16;
pub const ATLAS_PAGE_SIZE: u32 = 1024;
pub const ATLAS_TILE_SIZE: u32 = 64;
pub const TILES_PER_SIDE: u32 = ATLAS_PAGE_SIZE / ATLAS_TILE_SIZE; // 16
pub const TILES_PER_LAYER: u32 = TILES_PER_SIDE * TILES_PER_SIDE; // 256
pub const MAX_TERRAIN_ATLAS_SLOTS: u32 = ATLAS_LAYERS * TILES_PER_LAYER; // 4096
pub const INVALID_ATLAS_SLOT: u32 = u32::MAX;
pub const MAX_BAKES_PER_FRAME: usize = 192;

/// Exact 128-byte mirror of WGSL `struct TerrainU` used during atlas baking.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BakeTerrainU {
    pub model: [f32; 16],
    pub bx: [f32; 4],
    pub by: [f32; 4],
    pub bz: [f32; 4],
    pub fade: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct TerrainBakeJob {
    pub chunk_uid: u64,
    pub slot: u32,
    pub packed: bool,
    pub indices_u16: bool,
    pub page: usize,
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub model: glam::DMat4,
    pub bx: [f32; 4],
    pub by: [f32; 4],
    pub bz: [f32; 4],
    pub fade: [f32; 4],
}

/// Converts a linear atlas slot `0..4095` into `(layer, tile_x, tile_y)`.
#[inline]
pub const fn slot_coords(slot: u32) -> (u32, u32, u32) {
    let layer = slot >> 8;
    let in_layer = slot & 255;
    let tx = in_layer & 15;
    let ty = in_layer >> 4;
    (layer, tx, ty)
}

pub struct TerrainMaterialAtlas {
    _albedo_tex: wgpu::Texture,
    albedo_view: wgpu::TextureView,
    layer_albedo_views: Vec<wgpu::TextureView>,
    _normal_tex: wgpu::Texture,
    normal_view: wgpu::TextureView,
    layer_normal_views: Vec<wgpu::TextureView>,
    bake_chunk_buf: wgpu::Buffer,
    bake_chunk_bg: wgpu::BindGroup,
    bake_atlas_bg: wgpu::BindGroup,
    bake_full_pipeline: wgpu::RenderPipeline,
    bake_packed_pipeline: wgpu::RenderPipeline,
    free_slots: Vec<u32>,
    slot_by_chunk: HashMap<u64, u32>,
    owner_by_slot: Vec<Option<u64>>,
    slot_last_used: Vec<u64>,
    slot_ready: Vec<bool>,
    pending: VecDeque<TerrainBakeJob>,
    frame_counter: u64,
    last_season_phase: Option<f32>,
    last_climate_key: Option<[f32; 3]>,
}

impl TerrainMaterialAtlas {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        globals_bgl: &wgpu::BindGroupLayout,
        sun_shadow_receiver_bgl: &wgpu::BindGroupLayout,
        bake_atlas_bgl: &wgpu::BindGroupLayout,
        bake_atlas_bg: wgpu::BindGroup,
        bake_shader_source: &str,
    ) -> Self {
        let tex_desc = |label: &'static str| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: ATLAS_PAGE_SIZE,
                height: ATLAS_PAGE_SIZE,
                depth_or_array_layers: ATLAS_LAYERS,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };
        let albedo_tex = device.create_texture(&tex_desc("terrain-bake-albedo-atlas"));
        let normal_tex = device.create_texture(&tex_desc("terrain-bake-normal-atlas"));
        let albedo_view = albedo_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let normal_view = normal_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let make_layer_views = |tex: &wgpu::Texture| -> Vec<wgpu::TextureView> {
            (0..ATLAS_LAYERS)
                .map(|layer| {
                    tex.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        };
        let layer_albedo_views = make_layer_views(&albedo_tex);
        let layer_normal_views = make_layer_views(&normal_tex);

        let bake_chunk_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain-bake-chunk-uniforms"),
            size: (MAX_BAKES_PER_FRAME * std::mem::size_of::<BakeTerrainU>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bake_chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain-bake-chunk-bgl"),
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
        let bake_chunk_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain-bake-chunk-bg"),
            layout: &bake_chunk_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: bake_chunk_buf.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain-material-atlas-baker"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(bake_shader_source)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain-material-atlas-baker-layout"),
            bind_group_layouts: &[
                Some(globals_bgl),
                Some(&bake_chunk_bgl),
                Some(bake_atlas_bgl),
                Some(sun_shadow_receiver_bgl),
            ],
            immediate_size: 0,
        });

        let targets = [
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
        const BAKE_CONSTANTS: &[(&str, f64)] = &[
            ("VEHICLE_SURFACES", 0.0),
            ("RARE_SURFACES", 0.0),
            ("TERRAIN_ONLY", 1.0),
            ("ARCH_ONLY", 0.0),
        ];
        let bake_full_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain-bake-full"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bake_terrain"),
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
                entry_point: Some("fs_bake_terrain"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: BAKE_CONSTANTS,
                    ..Default::default()
                },
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let bake_packed_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain-bake-packed"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bake_terrain_packed"),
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
                entry_point: Some("fs_bake_terrain"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: BAKE_CONSTANTS,
                    ..Default::default()
                },
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let free_slots = (0..MAX_TERRAIN_ATLAS_SLOTS).rev().collect();
        let cap = MAX_TERRAIN_ATLAS_SLOTS as usize;
        Self {
            _albedo_tex: albedo_tex,
            albedo_view,
            layer_albedo_views,
            _normal_tex: normal_tex,
            normal_view,
            layer_normal_views,
            bake_chunk_buf,
            bake_chunk_bg,
            bake_atlas_bg,
            bake_full_pipeline,
            bake_packed_pipeline,
            free_slots,
            slot_by_chunk: HashMap::with_capacity(cap),
            owner_by_slot: vec![None; cap],
            slot_last_used: vec![0; cap],
            slot_ready: vec![false; cap],
            pending: VecDeque::new(),
            frame_counter: 1,
            last_season_phase: None,
            last_climate_key: None,
        }
    }

    pub fn albedo_view(&self) -> &wgpu::TextureView {
        &self.albedo_view
    }

    pub fn normal_view(&self) -> &wgpu::TextureView {
        &self.normal_view
    }

    /// Advances the LRU frame clock and invalidates cached tiles if the
    /// seasonal phase jumped by more than ~12 days or runtime weather/climate
    /// parameters baked into the atlas (`temp_c`, `wetness`, `dryness`) shifted
    /// materially (for example when toggling weather presets or time of year).
    pub fn begin_frame(&mut self, season_phase: f32, temp_c: f32, wetness: f32, dryness: f32) {
        self.frame_counter = self.frame_counter.wrapping_add(1).max(1);
        let season_changed = match self.last_season_phase {
            Some(prev) => {
                let raw = (season_phase - prev).abs();
                let wrapped = raw.min(1.0 - raw);
                if wrapped > 0.035 {
                    self.last_season_phase = Some(season_phase);
                    true
                } else {
                    false
                }
            }
            None => {
                self.last_season_phase = Some(season_phase);
                false
            }
        };
        let climate_changed = match self.last_climate_key {
            Some([pt, pw, pd]) => {
                if (temp_c - pt).abs() > 4.0
                    || (wetness - pw).abs() > 0.15
                    || (dryness - pd).abs() > 0.12
                {
                    self.last_climate_key = Some([temp_c, wetness, dryness]);
                    true
                } else {
                    false
                }
            }
            None => {
                self.last_climate_key = Some([temp_c, wetness, dryness]);
                false
            }
        };
        if season_changed || climate_changed {
            self.slot_by_chunk.clear();
            self.owner_by_slot.fill(None);
            self.slot_ready.fill(false);
            self.slot_last_used.fill(0);
            self.pending.clear();
            self.free_slots.clear();
            self.free_slots.extend((0..MAX_TERRAIN_ATLAS_SLOTS).rev());
        }
    }

    /// Touches a visible terrain chunk in the demand-allocated LRU virtual
    /// cache, returning its ready atlas slot if baked, or allocating/evicting
    /// a slot and enqueuing a bake job for this frame if missing.
    pub fn touch_or_enqueue<F>(&mut self, chunk_uid: u64, build_job: F) -> Option<u32>
    where
        F: FnOnce(u32) -> TerrainBakeJob,
    {
        let now = self.frame_counter;
        if let Some(&slot) = self.slot_by_chunk.get(&chunk_uid) {
            let idx = slot as usize;
            self.slot_last_used[idx] = now;
            return self.slot_ready[idx].then_some(slot);
        }
        let slot = if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            // Find the least-recently-used slot not touched in the current or
            // previous frame so active visible tiles are never evicted mid-pass.
            let mut best_slot: Option<u32> = None;
            let mut best_age = u64::MAX;
            for (idx, &last_used) in self.slot_last_used.iter().enumerate() {
                if now.saturating_sub(last_used) >= 2 && last_used < best_age {
                    best_age = last_used;
                    best_slot = Some(idx as u32);
                }
            }
            let evicted = best_slot?;
            if let Some(prev_owner) = self.owner_by_slot[evicted as usize].take() {
                self.slot_by_chunk.remove(&prev_owner);
            }
            evicted
        };
        let idx = slot as usize;
        self.owner_by_slot[idx] = Some(chunk_uid);
        self.slot_by_chunk.insert(chunk_uid, slot);
        self.slot_last_used[idx] = now;
        self.slot_ready[idx] = false;
        self.pending.push_back(build_job(slot));
        None
    }

    #[inline]
    pub fn ready_slot_for_chunk(&self, chunk_uid: u64) -> Option<u32> {
        let &slot = self.slot_by_chunk.get(&chunk_uid)?;
        self.slot_ready[slot as usize].then_some(slot)
    }

    pub fn release_chunk(&mut self, chunk_uid: u64) {
        if let Some(slot) = self.slot_by_chunk.remove(&chunk_uid) {
            let idx = slot as usize;
            if self.owner_by_slot[idx] == Some(chunk_uid) {
                self.owner_by_slot[idx] = None;
                self.slot_ready[idx] = false;
                self.slot_last_used[idx] = 0;
                self.free_slots.push(slot);
            }
        }
    }

    pub fn has_pending_bakes(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Encodes up to `MAX_BAKES_PER_FRAME` pending terrain atlas bakes,
    /// grouped by array layer so each touched `1024×1024` layer opens at most
    /// one render pass.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bakes<'a, F>(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        globals_bg: &wgpu::BindGroup,
        sun_shadow_bg: &wgpu::BindGroup,
        cam_pos: glam::DVec3,
        get_buffers: F,
    ) -> usize
    where
        F: Fn(bool, usize) -> Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    {
        if self.pending.is_empty() {
            return 0;
        }
        let mut batch: Vec<TerrainBakeJob> = Vec::with_capacity(MAX_BAKES_PER_FRAME);
        while batch.len() < MAX_BAKES_PER_FRAME {
            let Some(job) = self.pending.pop_front() else {
                break;
            };
            let idx = job.slot as usize;
            if idx < self.owner_by_slot.len()
                && self.owner_by_slot[idx] == Some(job.chunk_uid)
                && job.index_count > 0
            {
                batch.push(job);
            }
        }
        if batch.is_empty() {
            return 0;
        }

        // Group jobs by array layer so we minimize render passes.
        batch.sort_unstable_by_key(|job| (slot_coords(job.slot).0, job.packed, job.page));

        let mut uniforms = Vec::with_capacity(batch.len());
        for job in &batch {
            let mut m = job.model;
            m.w_axis.x -= cam_pos.x;
            m.w_axis.y -= cam_pos.y;
            m.w_axis.z -= cam_pos.z;
            uniforms.push(BakeTerrainU {
                model: m.to_cols_array().map(|v| v as f32),
                bx: job.bx,
                by: job.by,
                bz: job.bz,
                fade: job.fade,
            });
        }
        queue.write_buffer(&self.bake_chunk_buf, 0, bytemuck::cast_slice(&uniforms));

        let mut start = 0usize;
        let mut baked_count = 0usize;
        while start < batch.len() {
            let layer = slot_coords(batch[start].slot).0;
            let mut end = start + 1;
            while end < batch.len() && slot_coords(batch[end].slot).0 == layer {
                end += 1;
            }
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain material atlas bake"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.layer_albedo_views[layer as usize],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.layer_normal_views[layer as usize],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rp.set_bind_group(0, globals_bg, &[]);
            rp.set_bind_group(1, &self.bake_chunk_bg, &[]);
            rp.set_bind_group(2, &self.bake_atlas_bg, &[]);
            rp.set_bind_group(3, sun_shadow_bg, &[]);

            let mut cur_packed: Option<bool> = None;
            for (offset, job) in batch[start..end].iter().enumerate() {
                let Some((vbuf, ibuf)) = get_buffers(job.packed, job.page) else {
                    continue;
                };
                if cur_packed != Some(job.packed) {
                    rp.set_pipeline(if job.packed {
                        &self.bake_packed_pipeline
                    } else {
                        &self.bake_full_pipeline
                    });
                    cur_packed = Some(job.packed);
                }
                let (_, tx, ty) = slot_coords(job.slot);
                rp.set_viewport(
                    (tx * ATLAS_TILE_SIZE) as f32,
                    (ty * ATLAS_TILE_SIZE) as f32,
                    ATLAS_TILE_SIZE as f32,
                    ATLAS_TILE_SIZE as f32,
                    0.0,
                    1.0,
                );
                rp.set_vertex_buffer(0, vbuf.slice(..));
                rp.set_index_buffer(
                    ibuf.slice(..),
                    if job.indices_u16 {
                        wgpu::IndexFormat::Uint16
                    } else {
                        wgpu::IndexFormat::Uint32
                    },
                );
                let inst = (start + offset) as u32;
                rp.draw_indexed(
                    job.first_index..job.first_index + job.index_count,
                    job.base_vertex,
                    inst..inst + 1,
                );
                self.slot_ready[job.slot as usize] = true;
                baked_count += 1;
            }
            start = end;
        }
        baked_count
    }
}

/// Composes the offscreen bake shader source (world shader + `terrain_bake_entry.wgsl`).
pub fn terrain_bake_shader_source(world_shader_src: &str) -> String {
    format!(
        "{world_shader_src}\n{}",
        include_str!("terrain_bake_entry.wgsl")
    )
}

/// Composes the ultra-slim standalone `terrain_baked.wgsl` source (zero
/// `terrain_material.wgsl` dependency).
pub fn terrain_baked_shader_source() -> String {
    [
        include_str!("lookdev_uniform.wgsl"),
        include_str!("sky_environment_common.wgsl"),
        include_str!("sky_environment_sample.wgsl"),
        include_str!("aerial_perspective.wgsl"),
        include_str!("aerial_lut_sample.wgsl"),
        include_str!("cloud_shadow_common.wgsl"),
        include_str!("cloud_shadow_sample.wgsl"),
        include_str!("terrain_baked.wgsl"),
    ]
    .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_coords_cover_all_layers_and_tiles_uniquely() {
        let mut seen = std::collections::HashSet::new();
        for slot in 0..MAX_TERRAIN_ATLAS_SLOTS {
            let (layer, tx, ty) = slot_coords(slot);
            assert!(layer < ATLAS_LAYERS);
            assert!(tx < TILES_PER_SIDE);
            assert!(ty < TILES_PER_SIDE);
            assert!(seen.insert((layer, tx, ty)));
        }
        assert_eq!(seen.len(), MAX_TERRAIN_ATLAS_SLOTS as usize);
    }

    #[test]
    fn bake_terrain_u_matches_128_byte_terrain_u_layout() {
        assert_eq!(std::mem::size_of::<BakeTerrainU>(), 128);
    }

    #[test]
    fn terrain_baked_wgsl_parses_and_validates_with_naga() {
        let src = terrain_baked_shader_source();
        let module = naga::front::wgsl::parse_str(&src).expect("terrain_baked.wgsl parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("terrain_baked.wgsl validate");
        assert!(!src.contains("terrain_surface_material_at_elev"));
    }
}

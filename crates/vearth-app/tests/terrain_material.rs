use glam::Vec3;
use std::{borrow::Cow, time::Duration};
use vearth_app::{atlas, landscape_textures};
use wgpu::util::DeviceExt;

const TERRAIN: &str = include_str!("../src/terrain_material.wgsl");
const HARNESS: &str = r#"
@group(0) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(0) @binding(1) var atlas_samp: sampler;
@group(0) @binding(2) var landscape_noise_tex: texture_2d<f32>;
@group(0) @binding(3) var rock_struct_tex: texture_2d<f32>;
@group(0) @binding(4) var landscape_slope_tex: texture_2d<f32>;
@group(0) @binding(5) var smooth_samp: sampler;
struct Case {
    position_detail: vec4<f32>, normal_family: vec4<f32>, weights: vec4<f32>,
    dx: vec4<f32>, dy: vec4<f32>,
};
struct Result {
    normal_roughness: vec4<f32>, reference: vec4<f32>, tones: vec4<f32>,
};
@group(1) @binding(0) var<storage, read> cases: array<Case>;
@group(1) @binding(1) var<storage, read_write> results: array<Result>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) index: vec3<u32>) {
    if (index.x >= arrayLength(&cases)) { return; }
    let c = cases[index.x];
    let pitch = c.position_detail.w;
    let surface = terrain_surface_material(
        vec3<f32>(0.18, 0.24, 0.14),
        c.position_detail.xyz,
        c.position_detail.xyz,
        normalize(c.normal_family.xyz),
        vec3<f32>(0.0, 1.0, 0.0),
        c.weights,
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        pitch,
        c.dx.xyz,
        c.dy.xyz,
        vec4<f32>(0.0, 12.0, 0.5, 0.0),
        0u,
    );
    results[index.x].normal_roughness = vec4<f32>(surface.normal, surface.roughness);
    results[index.x].reference = vec4<f32>(surface.color, surface.occlusion);
    results[index.x].tones = vec4<f32>(surface.standing_cover, surface.terminator_break, surface.gloss_scale, 0.0);
}
"#;

const FARMLAND_HARNESS: &str = r#"
@group(0) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(0) @binding(1) var atlas_samp: sampler;
@group(0) @binding(2) var landscape_noise_tex: texture_2d<f32>;
@group(0) @binding(3) var rock_struct_tex: texture_2d<f32>;
@group(0) @binding(4) var landscape_slope_tex: texture_2d<f32>;
@group(0) @binding(5) var smooth_samp: sampler;
struct Case {
    position_detail: vec4<f32>, normal_family: vec4<f32>, weights: vec4<f32>,
    dx: vec4<f32>, dy: vec4<f32>,
};
struct Result {
    normal_roughness: vec4<f32>, reference: vec4<f32>, tones: vec4<f32>,
};
@group(1) @binding(0) var<storage, read> cases: array<Case>;
@group(1) @binding(1) var<storage, read_write> results: array<Result>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) index: vec3<u32>) {
    if (index.x >= arrayLength(&cases)) { return; }
    let c = cases[index.x];
    let pitch = c.position_detail.w;
    let mat_id = u32(c.normal_family.w);
    let surface = farmland_surface_material(
        c.weights.rgb,
        c.position_detail.xyz,
        c.position_detail.xyz,
        normalize(c.normal_family.xyz),
        vec3<f32>(0.0, 1.0, 0.0),
        mat_id,
        pitch,
        c.dx.xyz,
        c.dy.xyz,
        vec2<f32>(1.2, 0.7),
    );
    results[index.x].normal_roughness = vec4<f32>(surface.normal, surface.roughness);
    results[index.x].reference = vec4<f32>(surface.color, surface.occlusion);
    results[index.x].tones = vec4<f32>(surface.standing_cover, surface.terminator_break, surface.gloss_scale, 0.0);
}
"#;

const ATLAS_COMPARISON_HARNESS: &str = r#"
@group(0) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(0) @binding(1) var atlas_samp: sampler;
struct Case {
    position_detail: vec4<f32>, normal_family: vec4<f32>, weights: vec4<f32>,
    dx: vec4<f32>, dy: vec4<f32>,
};
struct Result {
    normal_roughness: vec4<f32>, reference: vec4<f32>, tones: vec4<f32>,
};
@group(1) @binding(0) var<storage, read> cases: array<Case>;
@group(1) @binding(1) var<storage, read_write> results: array<Result>;

// Unconditional two-sample reference, independent of endpoint branches.
fn reference_varied_material(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>,
                            layer: u32, selector: f32) -> vec4<f32> {
    let index = u32(floor(selector));
    let blend = smoothstep(0.15, 0.85, fract(selector));
    let a = textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index), i32(layer), dx, dy);
    let b = textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index + 1u), i32(layer), dx, dy);
    return mix(a, b, blend);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) index: vec3<u32>) {
    if (index.x >= arrayLength(&cases)) { return; }
    let c = cases[index.x];
    let layer = u32(c.normal_family.w);
    let selector = c.position_detail.w;
    results[index.x].normal_roughness = varied_material(c.position_detail.xy,
        c.dx.xy, c.dy.xy, layer, selector);
    results[index.x].reference = reference_varied_material(c.position_detail.xy,
        c.dx.xy, c.dy.xy, layer, selector);
    results[index.x].tones = vec4<f32>(smoothstep(0.15, 0.85, fract(selector)), 0.0, 0.0, 0.0);
}
"#;

const PAVING_HARNESS: &str = r#"
@group(0) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(0) @binding(1) var atlas_samp: sampler;
struct Case {
    position_detail: vec4<f32>, normal_family: vec4<f32>, weights: vec4<f32>,
    dx: vec4<f32>, dy: vec4<f32>,
};
struct Result {
    normal_roughness: vec4<f32>, reference: vec4<f32>, tones: vec4<f32>,
};
@group(1) @binding(0) var<storage, read> cases: array<Case>;
@group(1) @binding(1) var<storage, read_write> results: array<Result>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) index: vec3<u32>) {
    if (index.x >= arrayLength(&cases)) { return; }
    let c = cases[index.x];
    let layer = u32(c.normal_family.w);
    let actual = sample_material_grad(c.position_detail.xyz, c.normal_family.xyz,
        layer, c.weights.x, 1.0, c.dx.xyz, c.dy.xyz);
    let fixed_bond = sample_material_selected_grad(c.position_detail.xyz, c.normal_family.xyz,
        layer, c.weights.x, 1.0, c.dx.xyz, c.dy.xyz, 0.0);
    results[index.x].normal_roughness = vec4<f32>(actual.normal, actual.roughness);
    results[index.x].reference = vec4<f32>(fixed_bond.normal, fixed_bond.roughness);
    results[index.x].tones = vec4<f32>(actual.tone, fixed_bond.tone, 0.0, 0.0);
}
"#;

const SUBBIOME_HARNESS: &str = r#"
@group(0) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(0) @binding(1) var atlas_samp: sampler;
@group(0) @binding(2) var landscape_noise_tex: texture_2d<f32>;
@group(0) @binding(3) var rock_struct_tex: texture_2d<f32>;
@group(0) @binding(4) var landscape_slope_tex: texture_2d<f32>;
@group(0) @binding(5) var smooth_samp: sampler;
struct Case {
    position_detail: vec4<f32>, normal_family: vec4<f32>, weights: vec4<f32>,
    dx: vec4<f32>, dy: vec4<f32>,
};
struct Result {
    normal_roughness: vec4<f32>, reference: vec4<f32>, tones: vec4<f32>,
};
@group(1) @binding(0) var<storage, read> cases: array<Case>;
@group(1) @binding(1) var<storage, read_write> results: array<Result>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) index: vec3<u32>) {
    if (index.x >= arrayLength(&cases)) { return; }
    let c = cases[index.x];
    let pitch = c.position_detail.w;
    let packed = u32(c.normal_family.w);
    let sub_idx = packed & 3u;
    let mat_id = (packed >> 2u) & 255u;
    var subweights = vec4<f32>(0.0);
    if ((packed & 1024u) == 0u) {
        subweights[sub_idx] = 1.0;
    }
    let climate = vec4<f32>(0.0, c.dx.w, c.dy.w, 0.35);
    let base_col = select(vec3<f32>(0.36, 0.24, 0.16), vec3<f32>(0.64, 0.42, 0.44), sub_idx == 2u && c.weights.x > 0.5);
    let surface = terrain_surface_material(
        base_col,
        c.position_detail.xyz,
        c.position_detail.xyz,
        normalize(c.normal_family.xyz),
        vec3<f32>(0.0, 1.0, 0.0),
        c.weights,
        subweights,
        pitch,
        c.dx.xyz,
        c.dy.xyz,
        climate,
        mat_id,
    );
    results[index.x].normal_roughness = vec4<f32>(surface.normal, surface.roughness);
    results[index.x].reference = vec4<f32>(surface.color, surface.occlusion);
    results[index.x].tones = vec4<f32>(surface.standing_cover, surface.terminator_break, surface.gloss_scale, 0.0);
}
"#;

fn source() -> String {
    source_with_harness(HARNESS)
}

fn source_with_harness(harness: &str) -> String {
    let world = include_str!("../src/shader.wgsl");
    let declarations = world.find("struct MaterialSample").unwrap();
    let implicit_derivatives = world.find("fn sample_material(").unwrap();
    let explicit_derivatives = world.find("fn sample_material_grad(").unwrap();
    let end = world.find("struct VehicleMaterial").unwrap();
    let include_terrain =
        harness == HARNESS || harness == FARMLAND_HARNESS || harness == SUBBIOME_HARNESS;
    let terrain_src = if include_terrain { TERRAIN } else { "" };
    format!(
        "{}\n{}\n{terrain_src}\n{harness}",
        &world[declarations..implicit_derivatives],
        &world[explicit_derivatives..end]
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Case {
    position_detail: [f32; 4],
    normal_family: [f32; 4],
    weights: [f32; 4],
    dx: [f32; 4],
    dy: [f32; 4],
}

impl Case {
    fn new(position: Vec3, normal: Vec3, weights: [f32; 4], footprint: f32) -> Self {
        Self {
            position_detail: [position.x, position.y, position.z, 1.0],
            normal_family: [normal.x, normal.y, normal.z, 0.0],
            weights,
            dx: [footprint, 0.0, 0.0, 0.0],
            dy: [0.0, 0.0, footprint, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Result {
    normal_roughness: [f32; 4],
    reference: [f32; 4],
    tones: [f32; 4],
}

#[test]
fn production_terrain_material_validates_without_an_adapter() {
    for shader in [
        source(),
        source_with_harness(FARMLAND_HARNESS),
        source_with_harness(SUBBIOME_HARNESS),
        source_with_harness(ATLAS_COMPARISON_HARNESS),
        source_with_harness(PAVING_HARNESS),
    ] {
        let module = naga::front::wgsl::parse_str(&shader).expect("parse terrain material");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate terrain material");
    }
}

fn evaluate(cases: &[Case]) -> Option<Vec<Result>> {
    evaluate_source(cases, source())
}

fn evaluate_source(cases: &[Case], shader_source: String) -> Option<Vec<Result>> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) => adapter,
        Err(error) => {
            eprintln!("terrain material GPU test skipped: no adapter ({error})");
            return None;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("terrain material numerical test"),
        ..Default::default()
    }))
    .expect("terrain material test device");
    let uses_landscape_textures = shader_source.contains("var landscape_noise_tex:");
    let uses_rock_struct = shader_source.contains("let surface = terrain_surface_material(");
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("production terrain material helpers"),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source)),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("terrain material numerical test"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("production material atlas"),
        size: wgpu::Extent3d {
            width: atlas::TILE as u32,
            height: atlas::TILE as u32,
            depth_or_array_layers: atlas::LAYERS as u32,
        },
        mip_level_count: atlas::MIPS as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (mip, layers) in atlas::build().iter().enumerate() {
        let side = (atlas::TILE >> mip) as u32;
        for (layer, data) in layers.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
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
                    bytes_per_row: Some(side * atlas::CHANNELS as u32),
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
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: 4,
        ..Default::default()
    });
    let smooth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: 1,
        ..Default::default()
    });
    let landscape = landscape_textures::build();
    let upload_2d = |mips: &[Vec<u8>]| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("landscape procedural texture"),
            size: wgpu::Extent3d {
                width: landscape_textures::TILE as u32,
                height: landscape_textures::TILE as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: landscape_textures::MIPS as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (mip, data) in mips.iter().enumerate() {
            let side = (landscape_textures::TILE >> mip).max(1) as u32;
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
                    bytes_per_row: Some(side * landscape_textures::CHANNELS as u32),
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
    let noise_tex = upload_2d(&landscape.noise_mips);
    let rock_tex = upload_2d(&landscape.rock_struct_mips);
    let slope_tex = upload_2d(&landscape.slope_mips);
    let atlas_view = texture.create_view(&Default::default());
    let noise_view = noise_tex.create_view(&Default::default());
    let rock_view = rock_tex.create_view(&Default::default());
    let slope_view = slope_tex.create_view(&Default::default());
    let mut group0_entries = Vec::new();
    if !uses_landscape_textures {
        group0_entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&atlas_view),
        });
    }
    if uses_rock_struct || !uses_landscape_textures {
        group0_entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::Sampler(&sampler),
        });
    }
    if uses_landscape_textures {
        group0_entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: wgpu::BindingResource::TextureView(&noise_view),
        });
        if uses_rock_struct {
            group0_entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&rock_view),
            });
        }
        group0_entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::TextureView(&slope_view),
        });
        group0_entries.push(wgpu::BindGroupEntry {
            binding: 5,
            resource: wgpu::BindingResource::Sampler(&smooth_sampler),
        });
    }
    let atlas_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &group0_entries,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(cases),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bytes = (cases.len() * size_of::<Result>()) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let case_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(1),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &atlas_group, &[]);
        pass.set_bind_group(1, &case_group, &[]);
        pass.dispatch_workgroups(cases.len().div_ceil(64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    let (sender, receiver) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap()
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(30)),
        })
        .expect("terrain material readback");
    receiver.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    Some(bytemuck::cast_slice(&mapped).to_vec())
}

fn normal(result: Result) -> Vec3 {
    Vec3::from_slice(&result.normal_roughness[..3])
}

fn response_distance(a: Result, b: Result) -> f32 {
    (normal(a) - normal(b))
        .abs()
        .max_element()
        .max((a.normal_roughness[3] - b.normal_roughness[3]).abs())
        .max((a.tones[0] - b.tones[0]).abs())
}

#[test]
fn unit_paving_keeps_its_bond_at_origin_wraps_and_all_mips() {
    let mut cases = Vec::new();
    for (layer, period) in [(39, 4.0), (40, 2.0), (41, 2.0), (43, 2.0), (44, 4.0)] {
        for mip in 0..atlas::MIPS {
            for normal in [Vec3::Y, Vec3::new(0.25, 0.96, 0.125).normalize()] {
                // Binary-exact positions isolate repeat/selector behaviour
                // from float-coordinate quantization at the origin shift.
                for x in [-0.015625, 255.984375, 256.015625, 1024.25] {
                    for wrap in [Vec3::ZERO, Vec3::new(8192.0, 8192.0, 8192.0)] {
                        let mut case = Case::new(
                            Vec3::new(x, 7.25, 64.5) + wrap,
                            normal,
                            [period, 0.0, 0.0, 0.0],
                            period * 2_f32.powi(mip as i32) / atlas::TILE as f32,
                        );
                        case.normal_family[3] = layer as f32;
                        cases.push(case);
                    }
                }
            }
        }
    }
    let Some(results) = evaluate_source(&cases, source_with_harness(PAVING_HARNESS)) else {
        return;
    };
    for (case, result) in cases.iter().zip(&results) {
        for (actual, reference) in result.normal_roughness.iter().zip(&result.reference) {
            assert!(
                (actual - reference).abs() <= 0.000002,
                "paving bond drift at {:?}",
                case.position_detail
            );
        }
        assert!((result.tones[0] - result.tones[1]).abs() <= 0.000002);
    }
    for pair in results.chunks_exact(2) {
        assert!(
            response_distance(pair[0], pair[1]) <= 0.000002,
            "paving changed across an 8192 m material-origin wrap"
        );
    }
}

#[test]
fn actual_atlas_endpoint_skips_match_unconditional_sampling_across_layers_and_mips() {
    let mut cases = Vec::new();
    for layer in 0..atlas::LAYERS {
        for mip in 0..atlas::MIPS {
            let footprint = 2_f32.powi(mip as i32) / atlas::TILE as f32;
            for (dx, dy) in [
                ([1.0, 0.0], [0.0, 1.0]),
                ([0.6, 0.8], [-0.8, 0.6]),
                ([3.2, -2.4], [0.6, 0.8]),
            ] {
                for index in [0.0, 6.0] {
                    for fraction in [0.0, 0.1499, 0.15, 0.1501, 0.5, 0.8499, 0.85, 0.8501, 0.9999] {
                        let mut case = Case::new(Vec3::ZERO, Vec3::Y, [0.0; 4], 0.0);
                        let offset = cases.len() as f32;
                        case.position_detail = [
                            -0.137 + offset * 0.013,
                            1.937 - offset * 0.029,
                            0.0,
                            index + fraction,
                        ];
                        case.normal_family[3] = layer as f32;
                        case.dx = [dx[0] * footprint, dx[1] * footprint, 0.0, 0.0];
                        case.dy = [dy[0] * footprint, dy[1] * footprint, 0.0, 0.0];
                        cases.push(case);
                    }
                }
            }
        }
    }
    let Some(results) = evaluate_source(&cases, source_with_harness(ATLAS_COMPARISON_HARNESS))
    else {
        return;
    };
    let mut counts = [0; 3];
    for (case, result) in cases.iter().zip(results) {
        let blend = result.tones[0];
        counts[if blend <= 0.0 {
            0
        } else if blend >= 1.0 {
            2
        } else {
            1
        }] += 1;
        for (actual, reference) in result.normal_roughness.into_iter().zip(result.reference) {
            assert!(actual.is_finite() && reference.is_finite());
            assert!((0.0..=1.0).contains(&actual));
            // Endpoint mix lowering can round differently across GPU backends;
            // this is far below one RGBA8 channel step, even after filtering.
            assert!(
                (actual - reference).abs() <= 0.000002,
                "layer {} selector {} gradients {:?}/{:?}: {actual} != {reference}",
                case.normal_family[3],
                case.position_detail[3],
                case.dx,
                case.dy
            );
        }
    }
    assert!(counts.into_iter().all(|count| count > 100));
}

#[test]
fn terrain_surface_material_preserves_continuity_fractured_cliffs_and_minification() {
    let position = Vec3::new(12.25, 420.0, 1024.03125);
    let gentle_slope = Vec3::new(0.18, 0.96, -0.14).normalize();
    let steep_cliff = Vec3::new(0.84, 0.44, -0.31).normalize();
    let mut cases = Vec::new();
    let mut blends = Vec::new();
    for a in 0..4 {
        for b in a + 1..4 {
            let start = cases.len();
            for step in 0..=32 {
                let mut weights = [0.0; 4];
                weights[a] = 1.0 - step as f32 / 32.0;
                weights[b] = step as f32 / 32.0;
                let mut case = Case::new(position, gentle_slope, weights, 0.25);
                case.position_detail[3] = 8.0; // 8m sample pitch
                cases.push(case);
            }
            blends.push(start..cases.len());
        }
    }
    let cliff_start = cases.len();
    for i in 0..32 {
        let mut case = Case::new(
            position + Vec3::new(i as f32 * 4.5, i as f32 * 2.0, -i as f32 * 1.5),
            steep_cliff,
            [0.0, 1.0, 0.0, 0.0], // vegetated slope steep enough to expose emergent fractured cliff
            0.5,
        );
        case.position_detail[3] = 8.0;
        cases.push(case);
    }
    let orbital_start = cases.len();
    for family in 0..4 {
        let mut weights = [0.0; 4];
        weights[family] = 1.0;
        let mut case = Case::new(position, steep_cliff, weights, 512.0);
        case.position_detail[3] = 2400.0; // orbital pitch disables local detail
        cases.push(case);
    }
    let Some(results) = evaluate(&cases) else {
        return;
    };
    for result in &results {
        assert!(
            result
                .normal_roughness
                .iter()
                .chain(&result.reference)
                .chain(&result.tones)
                .all(|v| v.is_finite())
        );
        assert!((normal(*result).length() - 1.0).abs() < 0.0002);
        assert!((0.70..=1.0).contains(&result.normal_roughness[3]));
        // Matte specular discipline: dry terrain stays <= 0.12, snow <= 0.30.
        assert!((0.04..=0.30).contains(&result.tones[2]));
    }
    for range in blends {
        let blend = &results[range];
        for pair in blend.windows(2) {
            assert!(
                response_distance(pair[0], pair[1]) < 0.08,
                "material blend jumped: {pair:?}"
            );
        }
    }
    let cliffs = &results[cliff_start..orbital_start];
    let cliff_normal_var: f32 = cliffs
        .windows(2)
        .map(|pair| (normal(pair[0]) - normal(pair[1])).length())
        .sum();
    assert!(
        cliff_normal_var > 0.25,
        "steep cliffs must exhibit fractured rock normal relief: {cliff_normal_var}"
    );
    let min_cliff_ao = cliffs
        .iter()
        .map(|r| r.reference[3])
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_cliff_ao < 0.92,
        "steep cliffs must exhibit cavity/ledge occlusion: {min_cliff_ao}"
    );
    for result in &results[orbital_start..] {
        assert!((normal(*result) - steep_cliff).length() < 0.0001);
        assert_eq!(result.reference[3], 1.0);
    }
}

#[test]
fn farmland_surface_material_evaluates_wheat_pasture_and_plough_cleanly() {
    let pos = Vec3::new(42.0, 120.0, 310.0);
    let up = Vec3::Y;
    let mut wheat_close = Case::new(pos, up, [0.58, 0.34, 0.07, 1.0], 0.08);
    wheat_close.position_detail[3] = 4.0;
    wheat_close.normal_family[3] = 72.0;

    let mut wheat_far = Case::new(pos, up, [0.58, 0.34, 0.07, 1.0], 4.0);
    wheat_far.position_detail[3] = 8.0;
    wheat_far.normal_family[3] = 72.0;

    let mut plough = Case::new(pos, up, [0.14, 0.08, 0.04, 1.0], 0.25);
    plough.position_detail[3] = 4.0;
    plough.normal_family[3] = 77.0;

    let cases = [wheat_close, wheat_far, plough];
    let Some(results) = evaluate_source(&cases, source_with_harness(FARMLAND_HARNESS)) else {
        return;
    };
    for result in &results {
        assert!(
            result
                .normal_roughness
                .iter()
                .chain(&result.reference)
                .chain(&result.tones)
                .all(|v| v.is_finite())
        );
        assert!((normal(*result).length() - 1.0).abs() < 0.0002);
    }
    // Standing wheat keeps high standing_cover for SunlitGroundModel warm glow,
    // and close range applies under-thatch darkening while mid/far stays at 1.0.
    assert!(
        results[0].tones[0] > 0.75,
        "wheat standing_cover: {}",
        results[0].tones[0]
    );
    assert!(
        results[0].reference[3] < 0.90,
        "close wheat under-thatch AO: {}",
        results[0].reference[3]
    );
    assert!(
        (results[1].reference[3] - 1.0).abs() < 1e-4,
        "mid/far wheat AO: {}",
        results[1].reference[3]
    );
    // Ploughed loam keeps low standing_cover.
    assert!(
        results[2].tones[0] < 0.20,
        "plough standing_cover: {}",
        results[2].tones[0]
    );
}

#[test]
fn farmland_surface_material_sculpts_band_limited_contoured_tea_terraces() {
    let slope_normal = Vec3::new(0.60, 0.74, 0.30).normalize();
    let tea_albedo = [0.09, 0.22, 0.06, 1.0];
    let mut cases = Vec::new();
    // Sample 16 vertical elevation steps across two full contour cycles at close/mid range.
    for i in 0..16 {
        let mut case = Case::new(
            Vec3::new(42.0, 120.0 + i as f32 * 0.18, 310.0),
            slope_normal,
            tea_albedo,
            0.25,
        );
        case.position_detail[3] = 4.0;
        case.normal_family[3] = 72.0;
        case.dx = [0.25, 0.08, 0.0, 0.0];
        case.dy = [0.0, 0.08, 0.25, 0.0];
        cases.push(case);
    }
    // Far hillside samples where contour ribbons must cleanly band-limit out.
    let far_start = cases.len();
    for i in 0..8 {
        let mut case = Case::new(
            Vec3::new(42.0, 120.0 + i as f32 * 0.18, 310.0),
            slope_normal,
            tea_albedo,
            12.0,
        );
        case.position_detail[3] = 8.0;
        case.normal_family[3] = 72.0;
        case.dx = [12.0, 4.0, 0.0, 0.0];
        case.dy = [0.0, 4.0, 12.0, 0.0];
        cases.push(case);
    }
    let Some(results) = evaluate_source(&cases, source_with_harness(FARMLAND_HARNESS)) else {
        return;
    };
    for result in &results {
        assert!(
            result
                .normal_roughness
                .iter()
                .chain(&result.reference)
                .chain(&result.tones)
                .all(|v| v.is_finite())
        );
        assert!((normal(*result).length() - 1.0).abs() < 0.0002);
    }
    let near = &results[..far_start];
    let green_min = near
        .iter()
        .map(|r| r.reference[1])
        .fold(f32::INFINITY, f32::min);
    let green_max = near
        .iter()
        .map(|r| r.reference[1])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        green_max > green_min * 1.35,
        "tea terraces must contrast sunlit hedge tops vs shaded picking lanes: {green_min}..{green_max}"
    );
    let normal_span: f32 = near
        .windows(2)
        .map(|pair| (normal(pair[0]) - normal(pair[1])).length())
        .sum();
    assert!(
        normal_span > 0.30,
        "tea terraces must sculpt stepped contour normal relief: {normal_span}"
    );
    let far = &results[far_start..];
    let far_green_min = far
        .iter()
        .map(|r| r.reference[1])
        .fold(f32::INFINITY, f32::min);
    let far_green_max = far
        .iter()
        .map(|r| r.reference[1])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        far_green_max - far_green_min < 0.02,
        "distant tea terraces must band-limit cleanly without aliasing: {far_green_min}..{far_green_max}"
    );
}

#[test]
fn specialized_terrain_subbiomes_produce_distinct_physical_optics_and_relief() {
    let flat = Vec3::Y;
    let steep_wall = Vec3::new(0.86, 0.36, -0.35).normalize();
    let rolling = Vec3::new(0.32, 0.92, -0.22).normalize();
    let mut cases = Vec::new();
    let mut push_grid = |normal: Vec3,
                         weights: [f32; 4],
                         sub: u32,
                         mat_id: u32,
                         temp_c: f32,
                         humid: f32,
                         footprint: f32| {
        let start = cases.len();
        for i in 0..24 {
            let mut case = Case::new(
                Vec3::new(
                    15.0 + i as f32 * 9.5,
                    80.0 + i as f32 * 2.4,
                    210.0 - i as f32 * 6.2,
                ),
                normal,
                weights,
                footprint,
            );
            case.position_detail[3] = 4.0;
            case.normal_family[3] = (sub | (mat_id << 2)) as f32;
            case.dx[3] = temp_c;
            case.dy[3] = humid;
            cases.push(case);
        }
        start..cases.len()
    };

    // 1. Coastal calcareous dunes & heath scrub (Family 0 sub 1) at mid-altitude (1.2 m/px).
    let coastal_range = push_grid(flat, [1.0, 0.0, 0.0, 0.0], 1, 2, 22.0, 0.55, 1.2);
    // 2. Evaporite salt flat / pink-lake crust (Family 0 sub 2, SALT=67).
    let salt_range = push_grid(flat, [1.0, 0.0, 0.0, 0.0], 2, 67, 26.0, 0.45, 0.25);
    // 3. Volcanic basalt + Icelandic moss (Family 2 sub 1, VOLCANIC=69) in cool/humid climate.
    let volcanic_range = push_grid(rolling, [0.0, 0.0, 1.0, 0.0], 1, 69, 8.0, 0.85, 0.35);
    // 4. Wetland / marsh / peatland (Family 1 sub 1, WETLAND=70).
    let wetland_range = push_grid(flat, [0.0, 1.0, 0.0, 0.0], 1, 70, 14.0, 0.85, 0.35);
    // 5. Steep glacier calving wall (Family 3 sub 1, ICE=68) — must stay blue ice, never bare rock.
    let glacier_wall_range = push_grid(steep_wall, [0.0, 0.0, 0.0, 1.0], 1, 68, -4.0, 0.70, 0.45);
    // 6. Banded painted badlands (Family 2 sub 2) on rolling eroded hills.
    let badlands_range = push_grid(rolling, [0.0, 0.0, 1.0, 0.0], 2, 4, 24.0, 0.25, 0.65);

    let Some(results) = evaluate_source(&cases, source_with_harness(SUBBIOME_HARNESS)) else {
        return;
    };
    for result in &results {
        assert!(
            result
                .normal_roughness
                .iter()
                .chain(&result.reference)
                .chain(&result.tones)
                .all(|v| v.is_finite())
        );
        assert!((normal(*result).length() - 1.0).abs() < 0.0002);
    }

    // Coastal calcareous dunes must show crisp mid-altitude contrast & real bush AO.
    let coastal = &results[coastal_range];
    let coastal_min_ao = coastal
        .iter()
        .map(|r| r.reference[3])
        .fold(f32::INFINITY, f32::min);
    assert!(
        coastal_min_ao < 0.92,
        "coastal dunes/heath must carry real bush AO at mid-altitude: {coastal_min_ao}"
    );

    // Evaporite salt flats must exhibit wet brine-film specular sheen.
    let salt = &results[salt_range];
    let salt_min_rough = salt
        .iter()
        .map(|r| r.normal_roughness[3])
        .fold(f32::INFINITY, f32::min);
    let salt_max_gloss = salt.iter().map(|r| r.tones[2]).fold(0.0_f32, f32::max);
    assert!(
        salt_min_rough < 0.42 && salt_max_gloss > 0.40,
        "salt flat must exhibit wet brine sheen: rough={salt_min_rough}, gloss={salt_max_gloss}"
    );

    // Volcanic basalt must stay dark charcoal-obsidian (or green moss), never lifted to pale granite.
    let volcanic = &results[volcanic_range];
    let volcanic_min_luma = volcanic
        .iter()
        .map(|r| 0.2126 * r.reference[0] + 0.7152 * r.reference[1] + 0.0722 * r.reference[2])
        .fold(f32::INFINITY, f32::min);
    assert!(
        volcanic_min_luma < 0.08,
        "volcanic basalt must retain deep obsidian-charcoal rock: {volcanic_min_luma}"
    );

    // Wetlands must combine ~72% lush sawgrass prairie with ~28% narrow meandering
    // dark olive-amber sloughs (never flooding the majority of the marsh).
    let wetland = &results[wetland_range];
    let wetland_min_rough = wetland
        .iter()
        .map(|r| r.normal_roughness[3])
        .fold(f32::INFINITY, f32::min);
    let wetland_max_gloss = wetland.iter().map(|r| r.tones[2]).fold(0.0_f32, f32::max);
    let wetland_max_stand = wetland.iter().map(|r| r.tones[0]).fold(0.0_f32, f32::max);
    let prairie_count = wetland.iter().filter(|r| r.tones[0] > 0.50).count();
    let pool_count = wetland
        .iter()
        .filter(|r| r.normal_roughness[3] < 0.35 && r.tones[2] > 0.40)
        .count();
    assert!(
        wetland_min_rough < 0.35
            && wetland_max_gloss > 0.45
            && wetland_max_stand > 0.75
            && prairie_count > wetland.len() / 2
            && pool_count > 0
            && pool_count < wetland.len() / 2,
        "wetlands must be predominantly lush sawgrass prairie with narrow sloughs: rough={wetland_min_rough}, gloss={wetland_max_gloss}, stand={wetland_max_stand}, prairie={prairie_count}/{}, pools={pool_count}/{}",
        wetland.len(),
        wetland.len(),
    );

    // Steep glacier calving walls must stay blue glacial ice (b > r) with specular ice optics.
    let glacier_wall = &results[glacier_wall_range];
    let blue_wall_count = glacier_wall
        .iter()
        .filter(|r| r.reference[2] > r.reference[0] * 1.15)
        .count();
    let glacier_min_rough = glacier_wall
        .iter()
        .map(|r| r.normal_roughness[3])
        .fold(f32::INFINITY, f32::min);
    assert!(
        blue_wall_count > glacier_wall.len() / 2 && glacier_min_rough < 0.45,
        "steep glacier calving walls must stay cerulean blue ice: blue={blue_wall_count}/{}, rough={glacier_min_rough}",
        glacier_wall.len()
    );

    // Banded badlands on rolling hills must exhibit clear multi-stratum color variation.
    let badlands = &results[badlands_range];
    let bad_min_r = badlands
        .iter()
        .map(|r| r.reference[0])
        .fold(f32::INFINITY, f32::min);
    let bad_max_r = badlands
        .iter()
        .map(|r| r.reference[0])
        .fold(0.0_f32, f32::max);
    assert!(
        bad_max_r > bad_min_r * 1.35,
        "banded badlands must show multi-period strata contrast on rolling hills: {bad_min_r}..{bad_max_r}"
    );
}

#[test]
fn farmland_surface_material_sculpts_flower_bed_furrows_and_golden_terraces() {
    let up = Vec3::Y;
    let slope_normal = Vec3::new(0.55, 0.78, 0.29).normalize();
    let mut cases = Vec::new();
    // Tulip bulb-bed rows (flat material_id == 73).
    for i in 0..16 {
        let mut case = Case::new(
            Vec3::new(42.0 + i as f32 * 0.16, 12.0, 310.0),
            up,
            [0.58, 0.14, 0.16, 1.0],
            0.08,
        );
        case.position_detail[3] = 4.0;
        case.normal_family[3] = 73.0;
        cases.push(case);
    }
    // Sloped golden canola terraces (material_id == 73).
    let terrace_start = cases.len();
    for i in 0..16 {
        let mut case = Case::new(
            Vec3::new(42.0, 120.0 + i as f32 * 0.22, 310.0),
            slope_normal,
            [0.62, 0.48, 0.06, 1.0],
            0.22,
        );
        case.position_detail[3] = 4.0;
        case.normal_family[3] = 73.0;
        case.dx = [0.22, 0.08, 0.0, 0.0];
        case.dy = [0.0, 0.08, 0.22, 0.0];
        cases.push(case);
    }
    let Some(results) = evaluate_source(&cases, source_with_harness(FARMLAND_HARNESS)) else {
        return;
    };
    let beds = &results[..terrace_start];
    let bed_min_r = beds
        .iter()
        .map(|r| r.reference[0])
        .fold(f32::INFINITY, f32::min);
    let bed_max_r = beds.iter().map(|r| r.reference[0]).fold(0.0_f32, f32::max);
    assert!(
        bed_max_r > bed_min_r * 2.0,
        "flower bulb beds must contrast vibrant beds vs dark loam alleys: {bed_min_r}..{bed_max_r}"
    );
    let terraces = &results[terrace_start..];
    let ter_min_r = terraces
        .iter()
        .map(|r| r.reference[0])
        .fold(f32::INFINITY, f32::min);
    let ter_max_r = terraces
        .iter()
        .map(|r| r.reference[0])
        .fold(0.0_f32, f32::max);
    assert!(
        ter_max_r > ter_min_r * 1.5,
        "sloped golden flower terraces must contrast sunlit crowns vs risers: {ter_min_r}..{ter_max_r}"
    );
}

#[test]
fn everglades_wetland_is_predominantly_sawgrass_prairie_with_narrow_sloughs() {
    let flat = Vec3::Y;
    let mut cases = Vec::with_capacity(256);
    for gz in 0..16 {
        for gx in 0..16 {
            let mut case = Case::new(
                Vec3::new(12.0 + gx as f32 * 24.0, 2.0, 30.0 + gz as f32 * 24.0),
                flat,
                [0.0, 1.0, 0.0, 0.0],
                0.35,
            );
            case.position_detail[3] = 4.0;
            // Family 1 sub 1 (WETLAND = 70) in warm humid Everglades climate (26 C, 85% RH).
            case.normal_family[3] = (1u32 | (70u32 << 2)) as f32;
            case.dx[3] = 26.0;
            case.dy[3] = 0.85;
            cases.push(case);
        }
    }
    let Some(results) = evaluate_source(&cases, source_with_harness(SUBBIOME_HARNESS)) else {
        return;
    };
    let n = results.len() as f32;
    let prairie = results.iter().filter(|r| r.tones[0] > 0.50).count() as f32 / n;
    let sloughs = results
        .iter()
        .filter(|r| r.normal_roughness[3] < 0.35 && r.tones[2] > 0.40)
        .count() as f32
        / n;
    let green_prairie = results
        .iter()
        .filter(|r| r.tones[0] > 0.50 && r.reference[1] > r.reference[2] * 1.5)
        .count() as f32
        / n;
    assert!(
        (0.58..=0.84).contains(&prairie) && (0.12..=0.38).contains(&sloughs),
        "Everglades marsh must be ~72% sawgrass prairie and ~28% narrow sloughs: prairie={prairie:.2}, sloughs={sloughs:.2}"
    );
    assert!(
        green_prairie >= prairie * 0.90,
        "sawgrass prairie must stay warm golden-olive/emerald green: green_prairie={green_prairie:.2} vs prairie={prairie:.2}"
    );
}

#[test]
fn desert_dunes_preserve_clean_slip_faces_sinuous_crests_and_windward_ripples() {
    let flat = Vec3::Y;
    let slip_35 = Vec3::new(0.5736, 0.8192, 0.0).normalize(); // ~35 deg (slope ~0.181)
    let slip_42 = Vec3::new(0.6691, 0.7431, 0.0).normalize(); // ~42 deg (slope ~0.257)
    // For up = +Y, terrain_material builds east = cross(+Z, +Y) = -X and north = +Z.
    let dune_dir = Vec3::new(-0.84, 0.0, 0.54).normalize();
    let base_luma = 0.2126 * 0.36 + 0.7152 * 0.24 + 0.0722 * 0.16;

    let mut cases = Vec::new();
    let make_case = |pos: Vec3, normal: Vec3, weights: [f32; 4], sub: u32, mat_id: u32, fp: f32| {
        let mut c = Case::new(pos, normal, weights, fp);
        c.position_detail[3] = 4.0;
        c.normal_family[3] = (sub | (mat_id << 2)) as f32;
        c.dx[3] = 34.0; // hot arid desert
        c.dy[3] = 0.15;
        c
    };

    // 1. Steep desert dune slip faces (35° & 42°): zero charcoal bedrock bleed.
    let slip_start = cases.len();
    for i in 0..16 {
        let p = Vec3::new(
            40.0 + i as f32 * 7.5,
            180.0 + i as f32 * 1.8,
            120.0 + i as f32 * 4.3,
        );
        let n = if i % 2 == 0 { slip_35 } else { slip_42 };
        cases.push(make_case(p, n, [1.0, 0.0, 0.0, 0.0], 0, 2, 0.25));
    }
    let slip_end = cases.len();

    // 2. Full 120 m transect along primary dune direction at 0.5 m footprint.
    let transect_start = cases.len();
    for i in 0..80 {
        let p = Vec3::new(100.0, 150.0, 200.0) + dune_dir * (i as f32 * 1.5);
        cases.push(make_case(p, flat, [1.0, 0.0, 0.0, 0.0], 0, 2, 0.5));
    }
    let transect_end = cases.len();

    // 3a. Close-range (0.015 m/px) ripple probe on a windward stoss patch (picked after finding
    //     a stoss point below; probe 4 well-spaced 1.0 m micro-transects to guarantee hitting stoss).
    let close_stoss_start = cases.len();
    for band in 0..4 {
        let origin = Vec3::new(100.0, 150.0, 200.0) + dune_dir * (band as f32 * 22.0);
        for i in 0..16 {
            let p = origin + dune_dir * (i as f32 * 0.06);
            cases.push(make_case(p, flat, [1.0, 0.0, 0.0, 0.0], 0, 2, 0.015));
        }
    }
    let close_stoss_end = cases.len();

    // 3b. Close-range (0.015 m/px) probe on 35° DEM slip face: ripples must vanish completely.
    let close_slip_start = cases.len();
    for i in 0..16 {
        let p = Vec3::new(100.0, 150.0, 200.0) + dune_dir * (i as f32 * 0.06);
        cases.push(make_case(p, slip_35, [1.0, 0.0, 0.0, 0.0], 0, 2, 0.015));
    }
    let close_slip_end = cases.len();

    // 3c. Mid-range (0.15 m/px) probe on flat sand: 0.24 m ripples must band-limit out.
    let mid_ripple_start = cases.len();
    for i in 0..16 {
        let p = Vec3::new(100.0, 150.0, 200.0) + dune_dir * (i as f32 * 0.06);
        cases.push(make_case(p, flat, [1.0, 0.0, 0.0, 0.0], 0, 2, 0.15));
    }
    let mid_ripple_end = cases.len();

    // 4. Arid red clay / desert floor (Family 0 sub 3, SOIL=66).
    let outback_start = cases.len();
    for i in 0..24 {
        let p = Vec3::new(30.0 + i as f32 * 13.0, 95.0, 80.0 + i as f32 * 9.0);
        cases.push(make_case(p, flat, [1.0, 0.0, 0.0, 0.0], 3, 66, 0.4));
    }

    let Some(results) = evaluate_source(&cases, source_with_harness(SUBBIOME_HARNESS)) else {
        return;
    };
    for result in &results {
        assert!(
            result
                .normal_roughness
                .iter()
                .chain(&result.reference)
                .chain(&result.tones)
                .all(|v| v.is_finite())
        );
        assert!((normal(*result).length() - 1.0).abs() < 0.0002);
    }

    // 1. Slip faces stay warm sand (no charcoal rock bleed), silky AO, dry-silica optics.
    for r in &results[slip_start..slip_end] {
        let luma = 0.2126 * r.reference[0] + 0.7152 * r.reference[1] + 0.0722 * r.reference[2];
        assert!(
            r.reference[0] > r.reference[2] * 1.75 && luma > base_luma * 0.94,
            "dune slip face bled into dark/cool bedrock: col={:?}, luma={luma:.3} vs base={base_luma:.3}",
            &r.reference[..3]
        );
        assert!(
            r.reference[3] >= 0.96,
            "dune slip face AO must stay silky >= 0.96: {}",
            r.reference[3]
        );
        assert!(
            (0.86..=0.93).contains(&r.normal_roughness[3]),
            "desert sand roughness out of dry-silica range: {}",
            r.normal_roughness[3]
        );
        assert!(
            (0.065..=0.105).contains(&r.tones[2]),
            "desert sand gloss_scale out of dry-silica range: {}",
            r.tones[2]
        );
    }

    // 2. Macro dunes come from 3D mesh geometry: flat sand stays silky, blotch-free,
    //    and aligned to geometric normals with no fake analytic wave striping.
    let transect = &results[transect_start..transect_end];
    let max_normal_dev = transect
        .iter()
        .map(|r| (normal(*r) - flat).length())
        .fold(0.0_f32, f32::max);
    assert!(
        max_normal_dev < 0.05,
        "flat desert sand must stay silky without fake macro dune waves: max_dev={max_normal_dev:.4}"
    );
    let min_ao = transect
        .iter()
        .map(|r| r.reference[3])
        .fold(f32::INFINITY, f32::min);
    assert!(min_ao >= 0.96, "dune AO must stay silky >= 0.96: {min_ao}");
    for r in transect {
        let luma = 0.2126 * r.reference[0] + 0.7152 * r.reference[1] + 0.0722 * r.reference[2];
        assert!(
            (base_luma * 0.95..=base_luma * 1.05).contains(&luma),
            "dune sand must preserve uniform luminous base_color without blotches: luma={luma:.3}, base={base_luma:.3}"
        );
    }

    // 3. Delicate windward-only ripples (0.24 m, zero albedo striping) that vanish on
    //    geometric slip faces and band-limit cleanly by 0.15 m/px.
    let close_stoss = &results[close_stoss_start..close_stoss_end];
    let max_band_ripple_var = close_stoss
        .chunks_exact(16)
        .map(|band| {
            band.windows(2)
                .map(|pair| (normal(pair[0]) - normal(pair[1])).length())
                .sum::<f32>()
        })
        .fold(0.0_f32, f32::max);
    assert!(
        (0.15..=1.00).contains(&max_band_ripple_var),
        "close windward sand must carry delicate 0.24 m ripples (not flat or harsh corduroy): {max_band_ripple_var:.3}"
    );
    for band in close_stoss.chunks_exact(16) {
        let mut luma_min = f32::INFINITY;
        let mut luma_max = 0.0_f32;
        for r in band {
            let luma = 0.2126 * r.reference[0] + 0.7152 * r.reference[1] + 0.0722 * r.reference[2];
            luma_min = luma_min.min(luma);
            luma_max = luma_max.max(luma);
        }
        assert!(
            luma_max - luma_min < base_luma * 0.02,
            "close wind ripples must have zero albedo striping: span={:.5}",
            luma_max - luma_min
        );
    }

    let close_slip_var: f32 = results[close_slip_start..close_slip_end]
        .windows(2)
        .map(|pair| (normal(pair[0]) - normal(pair[1])).length())
        .sum();
    assert!(
        close_slip_var < 0.05 && close_slip_var < max_band_ripple_var * 0.20,
        "leeward slip faces must be mirror-smooth without ripples: slip={close_slip_var:.4} vs stoss={max_band_ripple_var:.4}"
    );

    let mid_ripple_var: f32 = results[mid_ripple_start..mid_ripple_end]
        .windows(2)
        .map(|pair| (normal(pair[0]) - normal(pair[1])).length())
        .sum();
    assert!(
        mid_ripple_var < 0.03,
        "0.24 m wind ripples must Nyquist-fade cleanly before 0.15 m/px: {mid_ripple_var:.4}"
    );

    // 4. Arid red clay / desert floor stays clean sun-baked terracotta without dark mud swirls.
    for r in &results[outback_start..] {
        let luma = 0.2126 * r.reference[0] + 0.7152 * r.reference[1] + 0.0722 * r.reference[2];
        assert!(
            r.reference[3] >= 0.74 && luma > base_luma * 0.55,
            "arid desert floor must stay sun-baked without dark oil-slick mud: ao={}, luma={luma:.3} vs base={base_luma:.3}",
            r.reference[3]
        );
    }
}

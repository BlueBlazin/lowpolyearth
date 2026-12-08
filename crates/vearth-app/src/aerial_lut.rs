//! View-frustum 3D froxel aerial perspective LUT (transmittance + inscatter).
//!
//! Evaluates the exact closed-form `aerial_perspective.wgsl` atmosphere, smog,
//! dust, valley mist, and precipitation-curtain integrals once per frame over a
//! `32 x 18 x 32` log-depth froxel grid (18,432 voxels, ~0.04 ms on Apple
//! Silicon), replacing ~20-25 transcendentals per pixel across world, water,
//! flora, and ground-cover shaders with two hardware trilinear 3D LUT fetches.

use std::borrow::Cow;

pub const AERIAL_LUT_W: u32 = 32;
pub const AERIAL_LUT_H: u32 = 18;
pub const AERIAL_LUT_D: u32 = 32;

const AERIAL_LUT_COMPUTE_WGSL: &str = r#"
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

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var out_trans: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var out_inscatter: texture_storage_3d<rgba16float, write>;

const AERIAL_DIST_SCALE: f32 = 40.0;
const AERIAL_LOG_MAX: f32 = 8.7404966; // ln(1 + 250000 / 40)

@compute @workgroup_size(8, 6, 1)
fn cs_aerial_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_trans);
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) {
        return;
    }
    let uv = vec2<f32>(gid.xy) / max(vec2<f32>(dims.xy - vec2<u32>(1u)), vec2<f32>(1.0));
    let z_norm = f32(gid.z) / max(f32(dims.z - 1u), 1.0);
    let distance_m = AERIAL_DIST_SCALE * (exp(z_norm * AERIAL_LOG_MAX) - 1.0);

    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    // Reversed-Z far point (z = 1e-4 avoids infinity at z = 0).
    let clip_far = g.inv_view_proj * vec4<f32>(ndc, 1e-4, 1.0);
    let world_ray = clip_far.xyz / max(abs(clip_far.w), 1e-6) * sign(clip_far.w);
    let rd = normalize(world_ray);

    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);

    // Above 24.5 km altitude, mark LUT invalid so shaders use exact orbital
    // aerial perspective with per-chunk `sample_pitch_m` limb guard.
    if (observer_height >= 24500.0) {
        textureStore(out_trans, vec3<i32>(gid), vec4<f32>(1.0, 1.0, 1.0, 0.0));
        textureStore(out_inscatter, vec3<i32>(gid), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    if (distance_m < 0.001) {
        textureStore(out_trans, vec3<i32>(gid), vec4<f32>(1.0, 1.0, 1.0, 1.0));
        textureStore(out_inscatter, vec3<i32>(gid), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let position = rd * distance_m;
    let observer_up = -g.planet_center.xyz / max(planet_r, 1.0);
    let layers = aerial_layers_with(position, distance_m, observer_height, observer_up);
    let tau_total = layers.tau_upper + layers.tau_smog + layers.tau_dust + layers.tau_mist;
    if (tau_total <= 1e-6) {
        textureStore(out_trans, vec3<i32>(gid), vec4<f32>(1.0, 1.0, 1.0, 1.0));
        textureStore(out_inscatter, vec3<i32>(gid), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    let sun_vis = ld.sun_color_intensity.w;
    let spectral_w = smoothstep(3500.0, 14000.0, visibility) * sun_vis;
    let k_upper = mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.84, 0.98, 1.24), spectral_w);
    let k_smog = mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.96, 1.58), sun_vis);
    let k_dust = mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.94, 1.72), sun_vis);
    let k_mist = mix(vec3<f32>(1.0), vec3<f32>(0.96, 1.00, 1.04), sun_vis);
    let tau_rgb = min(
        k_upper * layers.tau_upper
            + k_smog * layers.tau_smog
            + k_dust * layers.tau_dust
            + k_mist * layers.tau_mist,
        vec3<f32>(40.0),
    );
    let transmittance = exp(-tau_rgb);

    let sun_dir = normalize(g.sun_dir.xyz);
    let pal = aerial_regime_palette(rd, observer_up, sun_dir);
    let inv_total = 1.0 / tau_total;
    let w_smog = layers.tau_smog * inv_total;
    let w_dust = layers.tau_dust * inv_total;
    let w_mist = layers.tau_mist * inv_total;
    let w_upper = max(1.0 - w_smog - w_dust - w_mist, 0.0);
    let inscatter_col = pal.upper * w_upper
        + pal.smog * w_smog
        + pal.dust * w_dust
        + pal.mist * w_mist;
    let inscatter = inscatter_col * (vec3<f32>(1.0) - transmittance);

    textureStore(out_trans, vec3<i32>(gid), vec4<f32>(transmittance, 1.0));
    textureStore(out_inscatter, vec3<i32>(gid), vec4<f32>(inscatter, 0.0));
}
"#;

pub struct AerialLut {
    _trans_tex: wgpu::Texture,
    _inscatter_tex: wgpu::Texture,
    pub trans_view: wgpu::TextureView,
    pub inscatter_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    uniforms_bg: wgpu::BindGroup,
    storage_bg: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
}

impl AerialLut {
    pub fn new(
        device: &wgpu::Device,
        globals_buf: &wgpu::Buffer,
        lookdev_buf: &wgpu::Buffer,
    ) -> Self {
        let make_tex = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: AERIAL_LUT_W,
                    height: AERIAL_LUT_H,
                    depth_or_array_layers: AERIAL_LUT_D,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let trans_tex = make_tex("aerial-lut-transmittance");
        let inscatter_tex = make_tex("aerial-lut-inscatter");
        let trans_view = trans_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let inscatter_view = inscatter_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aerial-lut-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let uniforms_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aerial-lut-uniforms-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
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
        let uniforms_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aerial-lut-uniforms-bg"),
            layout: &uniforms_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: lookdev_buf.as_entire_binding(),
                },
            ],
        });

        let storage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aerial-lut-storage-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });

        let storage_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aerial-lut-storage-bg"),
            layout: &storage_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&trans_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&inscatter_view),
                },
            ],
        });

        let source = format!(
            "{}\n{}\n{}",
            include_str!("lookdev_uniform.wgsl"),
            include_str!("aerial_perspective.wgsl"),
            AERIAL_LUT_COMPUTE_WGSL,
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("aerial-lut-compute"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aerial-lut-layout"),
            bind_group_layouts: &[Some(&uniforms_bgl), Some(&storage_bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("aerial-lut-pipeline"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_aerial_lut"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            _trans_tex: trans_tex,
            _inscatter_tex: inscatter_tex,
            trans_view,
            inscatter_view,
            sampler,
            uniforms_bg,
            storage_bg,
            pipeline,
        }
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("aerial perspective 3d lut"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.uniforms_bg, &[]);
        pass.set_bind_group(1, &self.storage_bg, &[]);
        pass.dispatch_workgroups(
            AERIAL_LUT_W.div_ceil(8),
            AERIAL_LUT_H.div_ceil(6),
            AERIAL_LUT_D,
        );
    }
}

/// Creates a 1x1x1 fallback 3D LUT pair (with `alpha = 0.0` so shaders fall
/// back to exact analytic `apply_aerial_perspective`) for tests or init.
pub fn create_dummy_aerial_lut(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (
    wgpu::Texture,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::Sampler,
) {
    let make = |label| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let zero = [0u8; 8];
        queue.write_texture(
            tex.as_image_copy(),
            &zero,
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
    };
    let (t_tex, t_view) = make("dummy-aerial-trans");
    let (i_tex, i_view) = make("dummy-aerial-inscatter");
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("dummy-aerial-lut-sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (t_tex, i_tex, t_view, i_view, sampler)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn froxel_distance_mapping_is_monotonic_and_covers_horizon() {
        let log_max = (1.0f64 + 250_000.0 / 40.0).ln();
        assert!((log_max - 8.7404966).abs() < 1e-4);
        let d0 = 40.0 * (0.0f64.exp() - 1.0);
        let d_mid = 40.0 * ((0.5 * log_max).exp() - 1.0);
        let d_max = 40.0 * (log_max.exp() - 1.0);
        assert!(d0.abs() < 1e-6);
        assert!(d_mid > 2500.0 && d_mid < 4000.0);
        assert!((d_max - 250_000.0).abs() < 1.0);
        assert_eq!(AERIAL_LUT_W % 8, 0);
        assert_eq!(AERIAL_LUT_H % 6, 0);
    }
}

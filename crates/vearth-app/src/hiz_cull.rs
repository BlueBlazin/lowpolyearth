//! Two-pass GPU Hi-Z occlusion culling for indirect world chunk draws.
//!
//! Uses a power-of-two reversed-Z conservative min-depth pyramid (`<= 256×256`,
//! 8 mips ending at `2×2`, where a 4-corner lookup reads every texel) built in
//! just **2 compute passes** via workgroup-shared Single-Pass Downsample (SPD)
//! (`cs_hiz_spd_top` emits mips 0..3, `cs_hiz_spd_tail` emits mips 4..7, using
//! exactly 4 storage textures per stage for full WebGPU baseline compatibility),
//! with all bind groups cached across frames (zero per-frame
//! `device.create_bind_group` churn).

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

/// 8 mips: `256×256` → `128` → `64` → `32` (Dispatch 1) and
/// `16` → `8` → `4` → `2` (Dispatch 2). At `<= 2×2` top mip, a 4-corner lookup
/// is strictly conservative for any screen-space AABB.
pub const HIZ_CULL_MAX_MIPS: usize = 8;

/// Per-indirect-draw bounding sphere uploaded alongside `DrawIndexedIndirectArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct WorldDrawBoundGpu {
    /// xyz = camera-relative bounding sphere center (m), w = bounding radius (m).
    pub center_radius: [f32; 4],
    /// x = flags (bit 0 = always visible / bypass occlusion cull), yzw = 0.
    pub flags_pad: [u32; 4],
}

/// Mirror of `wgpu::util::DrawIndexedIndirectArgs` for GPU read/write buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct IndirectDrawCmdGpu {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct HizCullUniform {
    pub view_proj: [f32; 16],
    /// xyz = offset from current camera origin to the tested frame's camera origin,
    /// w = 1.0 if Hi-Z texture is valid for culling, 0.0 to accept all draws.
    pub camera_offset_valid: [f32; 4],
    /// xy = mip0 dimensions (f32), z = max_mip (f32), w = near_plane_m.
    pub hiz_dims_mip_near: [f32; 4],
    /// x = draw_count, y = pass_index (0 = pass1, 1 = pass2), z = 0, w = 0.
    pub counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SpdParams {
    /// x = mip0 width, y = mip0 height, z = mip_count, w = 0
    dims_mips: [u32; 4],
}

/// 4-mip Single-Pass Downsample (Dispatch 1: Mips 0, 1, 2, 3).
/// Strictly uses 4 write-only storage textures per shader stage.
const HIZ_SPD_TOP_WGSL: &str = r#"
struct SpdParams {
    dims_mips: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SpdParams;
@group(0) @binding(1) var src_depth_tex: texture_depth_2d;
@group(0) @binding(2) var dst_mip0: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var dst_mip1: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var dst_mip2: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var dst_mip3: texture_storage_2d<r32float, write>;

var<workgroup> shared_min: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_spd_top(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let mip0_w = params.dims_mips.x;
    let mip0_h = params.dims_mips.y;
    let mip_count = params.dims_mips.z;
    let src_dims = vec2<u32>(textureDimensions(src_depth_tex));
    let lidx = lid.y * 8u + lid.x;

    var d_min = 1.0;
    if (gid.x < mip0_w && gid.y < mip0_h) {
        let x0 = (gid.x * src_dims.x) / mip0_w;
        let x1 = max(x0 + 1u, ((gid.x + 1u) * src_dims.x + mip0_w - 1u) / mip0_w);
        let y0 = (gid.y * src_dims.y) / mip0_h;
        let y1 = max(y0 + 1u, ((gid.y + 1u) * src_dims.y + mip0_h - 1u) / mip0_h);
        let x_end = min(x1, src_dims.x);
        let y_end = min(y1, src_dims.y);
        for (var sy = y0; sy < y_end; sy = sy + 1u) {
            for (var sx = x0; sx < x_end; sx = sx + 1u) {
                d_min = min(d_min, textureLoad(src_depth_tex, vec2<i32>(i32(sx), i32(sy)), 0));
            }
        }
        textureStore(dst_mip0, vec2<i32>(gid.xy), vec4<f32>(d_min, 0.0, 0.0, 1.0));
    }
    shared_min[lidx] = d_min;
    workgroupBarrier();

    // Mip 1 (4x4 per workgroup)
    if (mip_count > 1u && (lid.x & 1u) == 0u && (lid.y & 1u) == 0u) {
        let m1_w = max(1u, mip0_w >> 1u);
        let m1_h = max(1u, mip0_h >> 1u);
        let cx = wid.x * 4u + (lid.x >> 1u);
        let cy = wid.y * 4u + (lid.y >> 1u);
        let r0 = shared_min[lidx];
        let r1 = select(r0, shared_min[lidx + 1u], gid.x + 1u < mip0_w);
        let r2 = select(r0, shared_min[lidx + 8u], gid.y + 1u < mip0_h);
        let r3 = select(r1, shared_min[lidx + 9u], gid.x + 1u < mip0_w && gid.y + 1u < mip0_h);
        let v1 = min(min(r0, r1), min(r2, r3));
        shared_min[lidx] = v1;
        if (cx < m1_w && cy < m1_h) {
            textureStore(dst_mip1, vec2<i32>(i32(cx), i32(cy)), vec4<f32>(v1, 0.0, 0.0, 1.0));
        }
    }
    workgroupBarrier();

    // Mip 2 (2x2 per workgroup)
    if (mip_count > 2u && (lid.x & 3u) == 0u && (lid.y & 3u) == 0u) {
        let m1_w = max(1u, mip0_w >> 1u);
        let m1_h = max(1u, mip0_h >> 1u);
        let m2_w = max(1u, mip0_w >> 2u);
        let m2_h = max(1u, mip0_h >> 2u);
        let sx = wid.x * 4u + (lid.x >> 1u);
        let sy = wid.y * 4u + (lid.y >> 1u);
        let cx = wid.x * 2u + (lid.x >> 2u);
        let cy = wid.y * 2u + (lid.y >> 2u);
        let r0 = shared_min[lidx];
        let r1 = select(r0, shared_min[lidx + 2u], sx + 1u < m1_w);
        let r2 = select(r0, shared_min[lidx + 16u], sy + 1u < m1_h);
        let r3 = select(r1, shared_min[lidx + 18u], sx + 1u < m1_w && sy + 1u < m1_h);
        let v2 = min(min(r0, r1), min(r2, r3));
        shared_min[lidx] = v2;
        if (cx < m2_w && cy < m2_h) {
            textureStore(dst_mip2, vec2<i32>(i32(cx), i32(cy)), vec4<f32>(v2, 0.0, 0.0, 1.0));
        }
    }
    workgroupBarrier();

    // Mip 3 (1x1 per workgroup)
    if (mip_count > 3u && lid.x == 0u && lid.y == 0u) {
        let m2_w = max(1u, mip0_w >> 2u);
        let m2_h = max(1u, mip0_h >> 2u);
        let m3_w = max(1u, mip0_w >> 3u);
        let m3_h = max(1u, mip0_h >> 3u);
        let sx = wid.x * 2u;
        let sy = wid.y * 2u;
        let r0 = shared_min[0];
        let r1 = select(r0, shared_min[4], sx + 1u < m2_w);
        let r2 = select(r0, shared_min[32], sy + 1u < m2_h);
        let r3 = select(r1, shared_min[36], sx + 1u < m2_w && sy + 1u < m2_h);
        let v3 = min(min(r0, r1), min(r2, r3));
        if (wid.x < m3_w && wid.y < m3_h) {
            textureStore(dst_mip3, vec2<i32>(i32(wid.x), i32(wid.y)), vec4<f32>(v3, 0.0, 0.0, 1.0));
        }
    }
}
"#;

/// 4-mip Single-Pass Downsample (Dispatch 2: Mips 4, 5, 6, 7).
/// Mip 3 is at most `32×32`, so a single `16×16` workgroup reduces Mips 4..7 (`16→8→4→2`).
const HIZ_SPD_TAIL_WGSL: &str = r#"
struct SpdParams {
    dims_mips: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SpdParams;
@group(0) @binding(1) var src_mip3: texture_2d<f32>;
@group(0) @binding(2) var dst_mip4: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var dst_mip5: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var dst_mip6: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var dst_mip7: texture_storage_2d<r32float, write>;

var<workgroup> shared_tail: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn cs_hiz_spd_tail(
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let mip0_w = params.dims_mips.x;
    let mip0_h = params.dims_mips.y;
    let mip_count = params.dims_mips.z;
    let src_w = max(1u, mip0_w >> 3u);
    let src_h = max(1u, mip0_h >> 3u);
    let m4_w = max(1u, mip0_w >> 4u);
    let m4_h = max(1u, mip0_h >> 4u);
    let lidx = lid.y * 16u + lid.x;

    var v4 = 1.0;
    if (mip_count > 4u && lid.x < m4_w && lid.y < m4_h) {
        let sx0 = min(lid.x * 2u, src_w - 1u);
        let sx1 = min(lid.x * 2u + 1u, src_w - 1u);
        let sy0 = min(lid.y * 2u, src_h - 1u);
        let sy1 = min(lid.y * 2u + 1u, src_h - 1u);
        let d00 = textureLoad(src_mip3, vec2<i32>(i32(sx0), i32(sy0)), 0).x;
        let d10 = textureLoad(src_mip3, vec2<i32>(i32(sx1), i32(sy0)), 0).x;
        let d01 = textureLoad(src_mip3, vec2<i32>(i32(sx0), i32(sy1)), 0).x;
        let d11 = textureLoad(src_mip3, vec2<i32>(i32(sx1), i32(sy1)), 0).x;
        v4 = min(min(d00, d10), min(d01, d11));
        textureStore(dst_mip4, vec2<i32>(lid.xy), vec4<f32>(v4, 0.0, 0.0, 1.0));
    }
    shared_tail[lidx] = v4;
    workgroupBarrier();

    // Mip 5 (8x8)
    if (mip_count > 5u && (lid.x & 1u) == 0u && (lid.y & 1u) == 0u) {
        let m5_w = max(1u, mip0_w >> 5u);
        let m5_h = max(1u, mip0_h >> 5u);
        let cx = lid.x >> 1u;
        let cy = lid.y >> 1u;
        let r0 = shared_tail[lidx];
        let r1 = select(r0, shared_tail[lidx + 1u], lid.x + 1u < m4_w);
        let r2 = select(r0, shared_tail[lidx + 16u], lid.y + 1u < m4_h);
        let r3 = select(r1, shared_tail[lidx + 17u], lid.x + 1u < m4_w && lid.y + 1u < m4_h);
        let v5 = min(min(r0, r1), min(r2, r3));
        shared_tail[lidx] = v5;
        if (cx < m5_w && cy < m5_h) {
            textureStore(dst_mip5, vec2<i32>(i32(cx), i32(cy)), vec4<f32>(v5, 0.0, 0.0, 1.0));
        }
    }
    workgroupBarrier();

    // Mip 6 (4x4)
    if (mip_count > 6u && (lid.x & 3u) == 0u && (lid.y & 3u) == 0u) {
        let m5_w = max(1u, mip0_w >> 5u);
        let m5_h = max(1u, mip0_h >> 5u);
        let m6_w = max(1u, mip0_w >> 6u);
        let m6_h = max(1u, mip0_h >> 6u);
        let sx = lid.x >> 1u;
        let sy = lid.y >> 1u;
        let cx = lid.x >> 2u;
        let cy = lid.y >> 2u;
        let r0 = shared_tail[lidx];
        let r1 = select(r0, shared_tail[lidx + 2u], sx + 1u < m5_w);
        let r2 = select(r0, shared_tail[lidx + 32u], sy + 1u < m5_h);
        let r3 = select(r1, shared_tail[lidx + 34u], sx + 1u < m5_w && sy + 1u < m5_h);
        let v6 = min(min(r0, r1), min(r2, r3));
        shared_tail[lidx] = v6;
        if (cx < m6_w && cy < m6_h) {
            textureStore(dst_mip6, vec2<i32>(i32(cx), i32(cy)), vec4<f32>(v6, 0.0, 0.0, 1.0));
        }
    }
    workgroupBarrier();

    // Mip 7 (2x2 or 2x1 or 1x1)
    if (mip_count > 7u && (lid.x & 7u) == 0u && (lid.y & 7u) == 0u) {
        let m6_w = max(1u, mip0_w >> 6u);
        let m6_h = max(1u, mip0_h >> 6u);
        let m7_w = max(1u, mip0_w >> 7u);
        let m7_h = max(1u, mip0_h >> 7u);
        let sx = lid.x >> 2u;
        let sy = lid.y >> 2u;
        let cx = lid.x >> 3u;
        let cy = lid.y >> 3u;
        let r0 = shared_tail[lidx];
        let r1 = select(r0, shared_tail[lidx + 4u], sx + 1u < m6_w);
        let r2 = select(r0, shared_tail[lidx + 64u], sy + 1u < m6_h);
        let r3 = select(r1, shared_tail[lidx + 68u], sx + 1u < m6_w && sy + 1u < m6_h);
        let v7 = min(min(r0, r1), min(r2, r3));
        if (cx < m7_w && cy < m7_h) {
            textureStore(dst_mip7, vec2<i32>(i32(cx), i32(cy)), vec4<f32>(v7, 0.0, 0.0, 1.0));
        }
    }
}
"#;

const HIZ_CULL_WGSL: &str = r#"
struct DrawBound {
    center_radius: vec4<f32>,
    flags_pad: vec4<u32>,
};

struct IndirectCmd {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct CullUniform {
    view_proj: mat4x4<f32>,
    camera_offset_valid: vec4<f32>,
    hiz_dims_mip_near: vec4<f32>,
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: CullUniform;
@group(0) @binding(1) var hiz_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> raw_cmds: array<IndirectCmd>;
@group(0) @binding(3) var<storage, read> bounds: array<DrawBound>;
@group(0) @binding(4) var<storage, read_write> pass1_cmds: array<IndirectCmd>;
@group(0) @binding(5) var<storage, read_write> pass2_cmds: array<IndirectCmd>;

fn is_sphere_occluded(center_rel: vec3<f32>, radius_m: f32) -> bool {
    let dist_sq = dot(center_rel, center_rel);
    let safe_r = radius_m * 1.04 + 0.5;
    let near_guard = safe_r + u.hiz_dims_mip_near.w + 1.0;
    if (dist_sq <= near_guard * near_guard) {
        return false;
    }

    // Closest point on the expanded sphere to the camera (maximum reversed-Z).
    let dist = sqrt(dist_sq);
    let p_near = center_rel * (1.0 - safe_r / dist);
    let clip_near = u.view_proj * vec4<f32>(p_near, 1.0);
    if (clip_near.w <= 1e-4) {
        return false;
    }
    let sphere_max_z = clamp(clip_near.z / clip_near.w, 0.0, 1.0);

    // Project the 8 corners of the bounding cube around the sphere.
    var min_uv = vec2<f32>(2.0, 2.0);
    var max_uv = vec2<f32>(-1.0, -1.0);
    for (var i = 0u; i < 8u; i = i + 1u) {
        let sx = select(-safe_r, safe_r, (i & 1u) != 0u);
        let sy = select(-safe_r, safe_r, (i & 2u) != 0u);
        let sz = select(-safe_r, safe_r, (i & 4u) != 0u);
        let corner = center_rel + vec3<f32>(sx, sy, sz);
        let clip = u.view_proj * vec4<f32>(corner, 1.0);
        if (clip.w <= 1e-4) {
            return false;
        }
        let ndc = clip.xy / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        min_uv = min(min_uv, uv);
        max_uv = max(max_uv, uv);
    }

    if (max_uv.x < 0.0 || min_uv.x > 1.0 || max_uv.y < 0.0 || min_uv.y > 1.0) {
        return true;
    }
    min_uv = clamp(min_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    max_uv = clamp(max_uv, vec2<f32>(0.0), vec2<f32>(1.0));

    let dims = u.hiz_dims_mip_near.xy;
    let span = max((max_uv - min_uv) * dims, vec2<f32>(1.0));
    let max_span = max(span.x, span.y);
    // Because Mip 0 <= 256x256, top mip 7 is <= 2x2 so a 4-corner read is
    // strictly conservative for any AABB size.
    let mip_f = clamp(ceil(log2(max_span)), 0.0, u.hiz_dims_mip_near.z);
    let mip = i32(mip_f);
    let mip_dims = vec2<i32>(textureDimensions(hiz_tex, mip));
    let max_coord = max(mip_dims - vec2<i32>(1), vec2<i32>(0));
    let c0 = clamp(vec2<i32>(floor(min_uv * vec2<f32>(mip_dims))), vec2<i32>(0), max_coord);
    let c1 = clamp(vec2<i32>(floor(max_uv * vec2<f32>(mip_dims))), vec2<i32>(0), max_coord);

    let d00 = textureLoad(hiz_tex, vec2<i32>(c0.x, c0.y), mip).x;
    let d10 = textureLoad(hiz_tex, vec2<i32>(c1.x, c0.y), mip).x;
    let d01 = textureLoad(hiz_tex, vec2<i32>(c0.x, c1.y), mip).x;
    let d11 = textureLoad(hiz_tex, vec2<i32>(c1.x, c1.y), mip).x;
    let hiz_min_z = min(min(d00, d10), min(d01, d11));

    return sphere_max_z + 1e-5 < hiz_min_z;
}

@compute @workgroup_size(64, 1, 1)
fn cs_hiz_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.counts.x) {
        return;
    }
    let raw = raw_cmds[idx];
    let b = bounds[idx];
    let always_visible = (b.flags_pad.x & 1u) != 0u;
    let is_pass2 = u.counts.y != 0u;

    if (!is_pass2) {
        var visible = true;
        if (!always_visible && u.camera_offset_valid.w > 0.5 && raw.instance_count > 0u) {
            let center_prev = b.center_radius.xyz + u.camera_offset_valid.xyz;
            visible = !is_sphere_occluded(center_prev, b.center_radius.w);
        }
        var out1 = raw;
        if (!visible) {
            out1.instance_count = 0u;
        }
        pass1_cmds[idx] = out1;
    } else {
        let p1 = pass1_cmds[idx];
        var out2 = raw;
        if (p1.instance_count > 0u || raw.instance_count == 0u || always_visible) {
            out2.instance_count = 0u;
        } else {
            let occluded = is_sphere_occluded(b.center_radius.xyz, b.center_radius.w);
            if (occluded) {
                out2.instance_count = 0u;
            }
        }
        pass2_cmds[idx] = out2;
    }
}
"#;

/// Power-of-two Mip 0 dimensions capped at `256×256` so 8 mips reach `<= 2×2`
/// in exactly 2 SPD dispatches with <= 4 storage textures per stage.
pub(crate) fn pow2_hiz_dims(render_w: u32, render_h: u32) -> (u32, u32) {
    let half_w = (render_w / 2).max(1);
    let half_h = (render_h / 2).max(1);
    let w = (1u32 << (31 - half_w.leading_zeros())).min(256);
    let h = (1u32 << (31 - half_h.leading_zeros())).min(256);
    (w.max(1), h.max(1))
}

fn mip_count_for(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    let full = (u32::BITS - max_dim.leading_zeros()).max(1);
    full.min(HIZ_CULL_MAX_MIPS as u32)
}

struct HizPyramid {
    _texture: wgpu::Texture,
    full_view: wgpu::TextureView,
    mip_views: Vec<wgpu::TextureView>,
    width: u32,
    height: u32,
    mip_count: u32,
    params_buf: wgpu::Buffer,
    tail_bg: wgpu::BindGroup,
}

impl HizPyramid {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tail_bgl: &wgpu::BindGroupLayout,
        dummy_storage_view: &wgpu::TextureView,
        render_w: u32,
        render_h: u32,
        label: &str,
    ) -> Self {
        let (width, height) = pow2_hiz_dims(render_w, render_h);
        let mip_count = mip_count_for(width, height);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mip_views: Vec<_> = (0..mip_count)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let params = SpdParams {
            dims_mips: [width, height, mip_count, 0],
        };
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world-hiz-spd-params"),
            size: std::mem::size_of::<SpdParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&params));

        let view_or_dummy =
            |idx: usize| -> &wgpu::TextureView { mip_views.get(idx).unwrap_or(dummy_storage_view) };
        let src_mip3 = mip_views
            .get(3)
            .unwrap_or_else(|| mip_views.last().unwrap());
        let tail_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world-hiz-spd-tail-bg"),
            layout: tail_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_mip3),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(view_or_dummy(4)),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(view_or_dummy(5)),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(view_or_dummy(6)),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(view_or_dummy(7)),
                },
            ],
        });
        Self {
            _texture: texture,
            full_view,
            mip_views,
            width,
            height,
            mip_count,
            params_buf,
            tail_bg,
        }
    }
}

pub struct WorldHizCuller {
    spd_top_bgl: wgpu::BindGroupLayout,
    spd_tail_bgl: wgpu::BindGroupLayout,
    spd_top_pipeline: wgpu::ComputePipeline,
    spd_tail_pipeline: wgpu::ComputePipeline,
    cull_bgl: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    _dummy_storage_tex: wgpu::Texture,
    dummy_storage_view: wgpu::TextureView,
    pyramids: [HizPyramid; 2],
    cached_top_bgs: Option<(u64, [wgpu::BindGroup; 2])>,
    cached_cull_bgs: Option<(u64, [wgpu::BindGroup; 2], [wgpu::BindGroup; 2])>,
    pass1_uniform_buf: wgpu::Buffer,
    pass2_uniform_buf: wgpu::Buffer,
    bounds_buf: wgpu::Buffer,
    pub pass1_indirect_buf: wgpu::Buffer,
    pub pass2_indirect_buf: wgpu::Buffer,
    capacity: usize,
    prev_index: usize,
    prev_valid: bool,
    prev_view_proj: [f32; 16],
    prev_camera_pos: glam::DVec3,
}

impl WorldHizCuller {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, render_w: u32, render_h: u32) -> Self {
        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::R32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let spd_top_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world-hiz-spd-top-bgl"),
            entries: &[
                uniform_entry,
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
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
            ],
        });
        let spd_tail_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world-hiz-spd-tail-bgl"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
            ],
        });

        let spd_top_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world-hiz-spd-top"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(HIZ_SPD_TOP_WGSL)),
        });
        let spd_tail_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world-hiz-spd-tail"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(HIZ_SPD_TAIL_WGSL)),
        });
        let spd_top_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world-hiz-spd-top-layout"),
            bind_group_layouts: &[Some(&spd_top_bgl)],
            immediate_size: 0,
        });
        let spd_tail_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world-hiz-spd-tail-layout"),
            bind_group_layouts: &[Some(&spd_tail_bgl)],
            immediate_size: 0,
        });
        let spd_top_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("world-hiz-spd-top"),
            layout: Some(&spd_top_layout),
            module: &spd_top_shader,
            entry_point: Some("cs_hiz_spd_top"),
            compilation_options: Default::default(),
            cache: None,
        });
        let spd_tail_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("world-hiz-spd-tail"),
            layout: Some(&spd_tail_layout),
            module: &spd_tail_shader,
            entry_point: Some("cs_hiz_spd_tail"),
            compilation_options: Default::default(),
            cache: None,
        });

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world-hiz-cull-bgl"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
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
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world-hiz-cull"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(HIZ_CULL_WGSL)),
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world-hiz-cull-layout"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("world-hiz-cull"),
            layout: Some(&cull_layout),
            module: &cull_shader,
            entry_point: Some("cs_hiz_cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let dummy_storage_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("world-hiz-dummy-storage"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_storage_view =
            dummy_storage_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let pyramids = [
            HizPyramid::new(
                device,
                queue,
                &spd_tail_bgl,
                &dummy_storage_view,
                render_w,
                render_h,
                "world-hiz-pyramid-a",
            ),
            HizPyramid::new(
                device,
                queue,
                &spd_tail_bgl,
                &dummy_storage_view,
                render_w,
                render_h,
                "world-hiz-pyramid-b",
            ),
        ];

        let capacity = 16_384;
        let (bounds_buf, pass1_indirect_buf, pass2_indirect_buf) =
            Self::create_buffers(device, capacity);
        let pass1_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world-hiz-cull-pass1-u"),
            size: std::mem::size_of::<HizCullUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pass2_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world-hiz-cull-pass2-u"),
            size: std::mem::size_of::<HizCullUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            spd_top_bgl,
            spd_tail_bgl,
            spd_top_pipeline,
            spd_tail_pipeline,
            cull_bgl,
            cull_pipeline,
            _dummy_storage_tex: dummy_storage_tex,
            dummy_storage_view,
            pyramids,
            cached_top_bgs: None,
            cached_cull_bgs: None,
            pass1_uniform_buf,
            pass2_uniform_buf,
            bounds_buf,
            pass1_indirect_buf,
            pass2_indirect_buf,
            capacity,
            prev_index: 0,
            prev_valid: false,
            prev_view_proj: [0.0; 16],
            prev_camera_pos: glam::DVec3::ZERO,
        }
    }

    fn create_buffers(
        device: &wgpu::Device,
        capacity: usize,
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
        let bounds_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world-hiz-draw-bounds"),
            size: (capacity * std::mem::size_of::<WorldDrawBoundGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cmd_bytes = (capacity * std::mem::size_of::<IndirectDrawCmdGpu>()) as u64;
        let pass1_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world-hiz-pass1-indirect"),
            size: cmd_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let pass2_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world-hiz-pass2-indirect"),
            size: cmd_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        (bounds_buf, pass1_indirect_buf, pass2_indirect_buf)
    }

    pub fn ensure_capacity(&mut self, device: &wgpu::Device, count: usize) {
        if count <= self.capacity {
            return;
        }
        let next = count.next_power_of_two().max(self.capacity * 2);
        let (bounds_buf, pass1_indirect_buf, pass2_indirect_buf) =
            Self::create_buffers(device, next);
        self.bounds_buf = bounds_buf;
        self.pass1_indirect_buf = pass1_indirect_buf;
        self.pass2_indirect_buf = pass2_indirect_buf;
        self.capacity = next;
        self.cached_cull_bgs = None;
    }

    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        render_w: u32,
        render_h: u32,
    ) {
        let (target_w, target_h) = pow2_hiz_dims(render_w, render_h);
        if self.pyramids[0].width == target_w && self.pyramids[0].height == target_h {
            return;
        }
        self.pyramids = [
            HizPyramid::new(
                device,
                queue,
                &self.spd_tail_bgl,
                &self.dummy_storage_view,
                render_w,
                render_h,
                "world-hiz-pyramid-a",
            ),
            HizPyramid::new(
                device,
                queue,
                &self.spd_tail_bgl,
                &self.dummy_storage_view,
                render_w,
                render_h,
                "world-hiz-pyramid-b",
            ),
        ];
        self.cached_top_bgs = None;
        self.cached_cull_bgs = None;
        self.prev_valid = false;
    }

    pub fn invalidate(&mut self) {
        self.prev_valid = false;
    }

    pub fn invalidate_depth_views(&mut self) {
        self.cached_top_bgs = None;
    }

    pub fn curr_index(&self) -> usize {
        1 - self.prev_index
    }

    pub fn needs_disocclusion_pass(
        &self,
        curr_view_proj: [f32; 16],
        camera_pos: glam::DVec3,
        had_cell_uploads: bool,
    ) -> bool {
        if !self.prev_valid {
            return false;
        }
        if had_cell_uploads {
            return true;
        }
        let cam_delta_sq = (camera_pos - self.prev_camera_pos).length_squared();
        if cam_delta_sq >= 500.0 * 500.0 {
            return false;
        }
        if cam_delta_sq > 0.15 * 0.15 {
            return true;
        }
        for i in 0..16 {
            if (curr_view_proj[i] - self.prev_view_proj[i]).abs() > 1e-4 {
                return true;
            }
        }
        false
    }

    fn ensure_top_bgs(
        &mut self,
        device: &wgpu::Device,
        depth_view: &wgpu::TextureView,
        depth_view_key: u64,
    ) {
        if self
            .cached_top_bgs
            .as_ref()
            .is_some_and(|(key, _)| *key == depth_view_key)
        {
            return;
        }
        let make_bg = |pyr: &HizPyramid| {
            let v = |idx: usize| pyr.mip_views.get(idx).unwrap_or(&self.dummy_storage_view);
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("world-hiz-spd-top-bg"),
                layout: &self.spd_top_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: pyr.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(v(0)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(v(1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(v(2)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(v(3)),
                    },
                ],
            })
        };
        let bgs = [make_bg(&self.pyramids[0]), make_bg(&self.pyramids[1])];
        self.cached_top_bgs = Some((depth_view_key, bgs));
    }

    fn ensure_cull_bgs(
        &mut self,
        device: &wgpu::Device,
        raw_indirect_buf: &wgpu::Buffer,
        raw_indirect_key: u64,
    ) {
        if self
            .cached_cull_bgs
            .as_ref()
            .is_some_and(|(key, _, _)| *key == raw_indirect_key)
        {
            return;
        }
        let make_bg = |uniform_buf: &wgpu::Buffer, pyr: &HizPyramid, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.cull_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&pyr.full_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: raw_indirect_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.bounds_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.pass1_indirect_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.pass2_indirect_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let p1 = [
            make_bg(
                &self.pass1_uniform_buf,
                &self.pyramids[0],
                "world-hiz-cull-p1-a",
            ),
            make_bg(
                &self.pass1_uniform_buf,
                &self.pyramids[1],
                "world-hiz-cull-p1-b",
            ),
        ];
        let p2 = [
            make_bg(
                &self.pass2_uniform_buf,
                &self.pyramids[0],
                "world-hiz-cull-p2-a",
            ),
            make_bg(
                &self.pass2_uniform_buf,
                &self.pyramids[1],
                "world-hiz-cull-p2-b",
            ),
        ];
        self.cached_cull_bgs = Some((raw_indirect_key, p1, p2));
    }

    pub fn build_pyramid(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        depth_view_key: u64,
        pyramid_index: usize,
    ) {
        self.ensure_top_bgs(device, depth_view, depth_view_key);
        let pyr = &self.pyramids[pyramid_index];
        let (_, top_bgs) = self.cached_top_bgs.as_ref().unwrap();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("world hiz spd top"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.spd_top_pipeline);
            pass.set_bind_group(0, &top_bgs[pyramid_index], &[]);
            pass.dispatch_workgroups(pyr.width.div_ceil(8), pyr.height.div_ceil(8), 1);
        }
        if pyr.mip_count > 4 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("world hiz spd tail"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.spd_tail_pipeline);
            pass.set_bind_group(0, &pyr.tail_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_pass1(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        raw_indirect_buf: &wgpu::Buffer,
        raw_indirect_key: u64,
        bounds: &[WorldDrawBoundGpu],
        camera_pos: glam::DVec3,
        near_plane_m: f32,
    ) {
        if bounds.is_empty() {
            return;
        }
        self.ensure_capacity(device, bounds.len());
        self.ensure_cull_bgs(device, raw_indirect_buf, raw_indirect_key);
        queue.write_buffer(&self.bounds_buf, 0, bytemuck::cast_slice(bounds));

        let cam_delta = camera_pos - self.prev_camera_pos;
        let valid = self.prev_valid && cam_delta.length_squared() < 500.0 * 500.0;
        let prev_pyr = &self.pyramids[self.prev_index];
        let u = HizCullUniform {
            view_proj: self.prev_view_proj,
            camera_offset_valid: [
                cam_delta.x as f32,
                cam_delta.y as f32,
                cam_delta.z as f32,
                if valid { 1.0 } else { 0.0 },
            ],
            hiz_dims_mip_near: [
                prev_pyr.width as f32,
                prev_pyr.height as f32,
                prev_pyr.mip_count.saturating_sub(1) as f32,
                near_plane_m,
            ],
            counts: [bounds.len() as u32, 0, 0, 0],
        };
        queue.write_buffer(&self.pass1_uniform_buf, 0, bytemuck::bytes_of(&u));

        let (_, p1_bgs, _) = self.cached_cull_bgs.as_ref().unwrap();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("world hiz cull pass1"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cull_pipeline);
        pass.set_bind_group(0, &p1_bgs[self.prev_index], &[]);
        pass.dispatch_workgroups((bounds.len() as u32).div_ceil(64), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_pass2(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        raw_indirect_buf: &wgpu::Buffer,
        raw_indirect_key: u64,
        draw_count: usize,
        curr_view_proj: [f32; 16],
        near_plane_m: f32,
    ) {
        if draw_count == 0 {
            return;
        }
        self.ensure_cull_bgs(device, raw_indirect_buf, raw_indirect_key);
        let curr_idx = self.curr_index();
        let curr_pyr = &self.pyramids[curr_idx];
        let u = HizCullUniform {
            view_proj: curr_view_proj,
            camera_offset_valid: [0.0, 0.0, 0.0, 1.0],
            hiz_dims_mip_near: [
                curr_pyr.width as f32,
                curr_pyr.height as f32,
                curr_pyr.mip_count.saturating_sub(1) as f32,
                near_plane_m,
            ],
            counts: [draw_count as u32, 1, 0, 0],
        };
        queue.write_buffer(&self.pass2_uniform_buf, 0, bytemuck::bytes_of(&u));

        let (_, _, p2_bgs) = self.cached_cull_bgs.as_ref().unwrap();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("world hiz cull pass2"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cull_pipeline);
        pass.set_bind_group(0, &p2_bgs[curr_idx], &[]);
        pass.dispatch_workgroups((draw_count as u32).div_ceil(64), 1, 1);
    }

    pub fn commit_frame(&mut self, curr_view_proj: [f32; 16], camera_pos: glam::DVec3) {
        self.prev_index = self.curr_index();
        self.prev_view_proj = curr_view_proj;
        self.prev_camera_pos = camera_pos;
        self.prev_valid = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2_hiz_dims_reaches_two_by_two_within_two_spd_passes() {
        assert_eq!(pow2_hiz_dims(1920, 1080), (256, 256));
        assert_eq!(pow2_hiz_dims(3840, 2160), (256, 256));
        assert_eq!(pow2_hiz_dims(640, 360), (256, 128));
        let (w, h) = pow2_hiz_dims(1920, 1080);
        let mips = mip_count_for(w, h);
        assert_eq!(mips, 8);
        assert!((w >> (mips - 1)).max(1) <= 2);
        assert!((h >> (mips - 1)).max(1) <= 2);
    }

    #[test]
    fn structs_match_wgpu_indirect_and_std140_sizes() {
        assert_eq!(
            std::mem::size_of::<IndirectDrawCmdGpu>(),
            std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>()
        );
        assert_eq!(std::mem::size_of::<WorldDrawBoundGpu>(), 32);
        assert_eq!(std::mem::size_of::<HizCullUniform>(), 112);
        assert_eq!(std::mem::size_of::<SpdParams>(), 16);
    }
}

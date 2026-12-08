// 7-mip conservative max-depth (closest reversed-Z) R32Float Hi-Z pyramid
// generator for hierarchical screen-space water reflections.
//
// Bindings (group 0):
// - binding 0: `src_depth_tex` (texture_depth_2d, full-res scene depth; used by `cs_hiz_base`)
// - binding 1: `dst_hiz_mip`   (texture_storage_2d<r32float, write>; used by both entry points)
// - binding 2: `src_hiz_mip`   (texture_2d<f32>, unfilterable R32Float previous mip; used by `cs_hiz_downsample`)
//
// Odd-dimension conservation: whenever a source axis has odd length, the final
// destination texel along that axis also samples the extra trailing source
// texel (+2) so conservative max-depth never drops thin silhouettes or ridges.

@group(0) @binding(0) var src_depth_tex: texture_depth_2d;
@group(0) @binding(1) var dst_hiz_mip: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var src_hiz_mip: texture_2d<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_base(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_dims = textureDimensions(dst_hiz_mip);
    if (id.x >= dst_dims.x || id.y >= dst_dims.y) {
        return;
    }

    let src_dims = textureDimensions(src_depth_tex);
    let max_coord = vec2<i32>(src_dims) - vec2<i32>(1);
    let base = vec2<i32>(id.xy * 2u);

    let c00 = min(base, max_coord);
    let c10 = min(base + vec2<i32>(1, 0), max_coord);
    let c01 = min(base + vec2<i32>(0, 1), max_coord);
    let c11 = min(base + vec2<i32>(1, 1), max_coord);

    let d00 = textureLoad(src_depth_tex, c00, 0);
    let d10 = textureLoad(src_depth_tex, c10, 0);
    let d01 = textureLoad(src_depth_tex, c01, 0);
    let d11 = textureLoad(src_depth_tex, c11, 0);
    var d_max = max(max(d00, d10), max(d01, d11));

    let extra_x = ((src_dims.x & 1u) != 0u) && (id.x + 1u == dst_dims.x) && (src_dims.x > 1u);
    let extra_y = ((src_dims.y & 1u) != 0u) && (id.y + 1u == dst_dims.y) && (src_dims.y > 1u);

    if (extra_x) {
        let c20 = min(base + vec2<i32>(2, 0), max_coord);
        let c21 = min(base + vec2<i32>(2, 1), max_coord);
        d_max = max(d_max, max(
            textureLoad(src_depth_tex, c20, 0),
            textureLoad(src_depth_tex, c21, 0),
        ));
    }
    if (extra_y) {
        let c02 = min(base + vec2<i32>(0, 2), max_coord);
        let c12 = min(base + vec2<i32>(1, 2), max_coord);
        d_max = max(d_max, max(
            textureLoad(src_depth_tex, c02, 0),
            textureLoad(src_depth_tex, c12, 0),
        ));
    }
    if (extra_x && extra_y) {
        let c22 = min(base + vec2<i32>(2, 2), max_coord);
        d_max = max(d_max, textureLoad(src_depth_tex, c22, 0));
    }

    textureStore(dst_hiz_mip, vec2<i32>(id.xy), vec4<f32>(d_max, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_dims = textureDimensions(dst_hiz_mip);
    if (id.x >= dst_dims.x || id.y >= dst_dims.y) {
        return;
    }

    let src_dims = textureDimensions(src_hiz_mip);
    let max_coord = vec2<i32>(src_dims) - vec2<i32>(1);
    let base = vec2<i32>(id.xy * 2u);

    let c00 = min(base, max_coord);
    let c10 = min(base + vec2<i32>(1, 0), max_coord);
    let c01 = min(base + vec2<i32>(0, 1), max_coord);
    let c11 = min(base + vec2<i32>(1, 1), max_coord);

    let d00 = textureLoad(src_hiz_mip, c00, 0).r;
    let d10 = textureLoad(src_hiz_mip, c10, 0).r;
    let d01 = textureLoad(src_hiz_mip, c01, 0).r;
    let d11 = textureLoad(src_hiz_mip, c11, 0).r;
    var d_max = max(max(d00, d10), max(d01, d11));

    let extra_x = ((src_dims.x & 1u) != 0u) && (id.x + 1u == dst_dims.x) && (src_dims.x > 1u);
    let extra_y = ((src_dims.y & 1u) != 0u) && (id.y + 1u == dst_dims.y) && (src_dims.y > 1u);

    if (extra_x) {
        let c20 = min(base + vec2<i32>(2, 0), max_coord);
        let c21 = min(base + vec2<i32>(2, 1), max_coord);
        d_max = max(d_max, max(
            textureLoad(src_hiz_mip, c20, 0).r,
            textureLoad(src_hiz_mip, c21, 0).r,
        ));
    }
    if (extra_y) {
        let c02 = min(base + vec2<i32>(0, 2), max_coord);
        let c12 = min(base + vec2<i32>(1, 2), max_coord);
        d_max = max(d_max, max(
            textureLoad(src_hiz_mip, c02, 0).r,
            textureLoad(src_hiz_mip, c12, 0).r,
        ));
    }
    if (extra_x && extra_y) {
        let c22 = min(base + vec2<i32>(2, 2), max_coord);
        d_max = max(d_max, textureLoad(src_hiz_mip, c22, 0).r);
    }

    textureStore(dst_hiz_mip, vec2<i32>(id.xy), vec4<f32>(d_max, 0.0, 0.0, 1.0));
}

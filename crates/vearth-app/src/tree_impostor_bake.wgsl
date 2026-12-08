// GPU bake and coverage-preserving mip generation for 8-view tree impostors.
//
// Encodes tintable linear material channels rather than fixed baked RGB so the
// runtime shader can evaluate two-tone `FoliagePalette` reflectance, stand drift,
// and per-instance autumn color without lossy gamma round-trips:
//   albedo_tex: R = leaf_lum * inner_ao * 0.5, G = warm_tip_factor, B = bark_mask, A = coverage_alpha
//   normal_tex: RGB = n * 0.5 + 0.5, A = crown_height_frac

struct BakeU {
    view_proj: mat4x4<f32>,
    // x: canonical_h, y: crown_base_y
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> bake: BakeU;
@group(1) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(1) @binding(1) var atlas_samp: sampler;
@group(1) @binding(2) var vehicle_tex: texture_2d_array<f32>;
@group(1) @binding(3) var landscape_noise_tex: texture_2d<f32>;
@group(1) @binding(4) var rock_struct_tex: texture_2d<f32>;
@group(1) @binding(5) var foliage_atlas_tex: texture_2d<f32>;

struct BakeVsIn {
    @location(0) pos: vec3<f32>,
    @location(1) face_ao: u32,
    @location(2) rgba: vec4<u32>,
};

struct BakeVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) ao: f32,
    @location(2) crown_y: f32,
    @location(3) card_uv: vec2<f32>,
    @location(4) @interpolate(flat) flags: u32, // bit 0: is_foliage, bit 1: is_foliage_card
};

fn decode_foliage_card_uv(rgba_a: u32) -> vec2<f32> {
    let corner = rgba_a & 7u;
    let cell = (rgba_a >> 3u) & 7u;
    let col = f32(cell & 3u);
    let row = f32(cell >> 2u);
    var local = vec2<f32>(0.5, 0.5);
    switch corner {
        case 0u: { local = vec2<f32>(0.0, 1.0); }
        case 1u: { local = vec2<f32>(1.0, 1.0); }
        case 2u: { local = vec2<f32>(1.0, 0.0); }
        case 3u: { local = vec2<f32>(0.0, 0.0); }
        default: { local = vec2<f32>(0.5, 0.5); }
    }
    return vec2<f32>((col + local.x) * 0.25, (row + local.y) * 0.5);
}

fn decode_local_normal(face_ao: u32) -> vec3<f32> {
    if ((face_ao & 0x80000000u) != 0u) {
        let p = vec2<f32>(f32((face_ao >> 16u) & 127u), f32((face_ao >> 23u) & 127u))
            * (2.0 / 127.0) - vec2<f32>(1.0);
        var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
        let t = max(-n.z, 0.0);
        n.x += select(t, -t, n.x >= 0.0);
        n.y += select(t, -t, n.y >= 0.0);
        return normalize(n);
    }
    let face = face_ao & 7u;
    switch face {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
}

@vertex
fn vs_bake(in: BakeVsIn) -> BakeVsOut {
    var out: BakeVsOut;
    out.clip = bake.view_proj * vec4<f32>(in.pos, 1.0);
    out.normal = decode_local_normal(in.face_ao);
    let mat_id = (in.face_ao >> 5u) & 255u;
    let is_foliage = mat_id >= 22u && mat_id < 66u;
    let is_card = is_foliage && in.rgba.a < 255u;
    out.ao = select(
        f32((in.face_ao >> 3u) & 3u) / 3.0,
        f32((in.rgba.a >> 6u) & 3u) / 3.0,
        is_card,
    );
    out.crown_y = clamp(in.pos.y / max(bake.params.x, 0.5), 0.0, 1.0);
    out.card_uv = select(vec2<f32>(0.0), decode_foliage_card_uv(in.rgba.a), is_card);
    out.flags = select(0u, 1u, is_foliage) | select(0u, 2u, is_card);
    return out;
}

struct BakeFsOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

@fragment
fn fs_bake(in: BakeVsOut) -> BakeFsOut {
    let is_foliage = (in.flags & 1u) != 0u;
    let is_card = (in.flags & 2u) != 0u;
    var leaf_lum = select(0.74 + 0.28 * in.crown_y, 0.85, is_foliage);
    var warm_tip = select(0.0, 0.45 + 0.40 * in.crown_y, is_foliage);
    var bark_mask = select(1.0, 0.0, is_foliage);
    if (is_card) {
        let card = textureSampleLevel(foliage_atlas_tex, atlas_samp, in.card_uv, 0.0);
        if (card.a < 0.42) {
            discard;
        }
        leaf_lum = 0.52 + 0.86 * card.r;
        warm_tip = clamp(card.g, 0.0, 1.0);
        bark_mask = clamp(card.b, 0.0, 1.0);
    }
    let inner_ao = mix(0.46, 1.0, clamp(in.ao, 0.0, 1.0));
    let packed_lum = clamp(leaf_lum * inner_ao * 0.5, 0.0, 1.0);
    let n = normalize(in.normal);
    var out: BakeFsOut;
    out.albedo = vec4<f32>(packed_lum, warm_tip, bark_mask, 1.0);
    out.normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), clamp(in.crown_y, 0.0, 1.0));
    return out;
}

// --- Fullscreen downsample (2x supersample -> mip 0) and coverage-preserving mip passes ---

@group(0) @binding(0) var src_albedo: texture_2d<f32>;
@group(0) @binding(1) var src_normal: texture_2d<f32>;

struct FullscreenOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var pos = vec2<f32>(-1.0, -1.0);
    if (vid == 1u) { pos = vec2<f32>(3.0, -1.0); }
    else if (vid == 2u) { pos = vec2<f32>(-1.0, 3.0); }
    var out: FullscreenOut;
    out.clip = vec4<f32>(pos, 0.0, 1.0);
    return out;
}

@fragment
fn fs_downsample(in: FullscreenOut) -> BakeFsOut {
    let base = vec2<i32>(floor(in.clip.xy)) * 2;
    var mat_sum = vec3<f32>(0.0);
    var n_sum = vec3<f32>(0.0);
    var cy_sum = 0.0;
    var covered = 0.0;
    for (var dy = 0; dy < 2; dy++) {
        for (var dx = 0; dx < 2; dx++) {
            let coord = base + vec2<i32>(dx, dy);
            let a = textureLoad(src_albedo, coord, 0);
            if (a.a > 0.5) {
                let nr = textureLoad(src_normal, coord, 0);
                mat_sum += a.rgb;
                n_sum += nr.rgb * 2.0 - vec3<f32>(1.0);
                cy_sum += nr.a;
                covered += 1.0;
            }
        }
    }
    var out: BakeFsOut;
    if (covered > 0.0) {
        let inv = 1.0 / covered;
        let n_len = length(n_sum);
        let n = select(vec3<f32>(0.0, 1.0, 0.0), n_sum / n_len, n_len > 1e-4);
        out.albedo = vec4<f32>(clamp(mat_sum * inv, vec3<f32>(0.0), vec3<f32>(1.0)), covered * 0.25);
        out.normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), clamp(cy_sum * inv, 0.0, 1.0));
    } else {
        out.albedo = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out.normal = vec4<f32>(0.5, 0.85, 0.5, 0.5);
    }
    return out;
}

@fragment
fn fs_mip(in: FullscreenOut) -> BakeFsOut {
    let dst = vec2<i32>(floor(in.clip.xy));
    let src_dims = vec2<i32>(textureDimensions(src_albedo, 0));
    let view_w = max(src_dims.x / 8, 1);
    let view_idx = clamp((dst.x * 2) / view_w, 0, 7);
    let x_min = view_idx * view_w;
    let x_max = min(x_min + view_w - 1, src_dims.x - 1);
    let y_max = max(src_dims.y - 1, 0);

    var mat_sum = vec3<f32>(0.0);
    var n_sum = vec3<f32>(0.0);
    var cy_sum = 0.0;
    var w_sum = 0.0;
    var alpha_sum = 0.0;
    for (var dy = 0; dy < 2; dy++) {
        for (var dx = 0; dx < 2; dx++) {
            let cx = clamp(dst.x * 2 + dx, x_min, x_max);
            let cy = clamp(dst.y * 2 + dy, 0, y_max);
            let a = textureLoad(src_albedo, vec2<i32>(cx, cy), 0);
            alpha_sum += a.a;
            if (a.a > 0.01) {
                let nr = textureLoad(src_normal, vec2<i32>(cx, cy), 0);
                mat_sum += a.rgb * a.a;
                n_sum += (nr.rgb * 2.0 - vec3<f32>(1.0)) * a.a;
                cy_sum += nr.a * a.a;
                w_sum += a.a;
            }
        }
    }
    var out: BakeFsOut;
    let avg_alpha = alpha_sum * 0.25;
    // Gently preserve silhouette coverage across mip levels so distant crowns stay full.
    let preserved_alpha = select(0.0, pow(clamp(avg_alpha, 0.0, 1.0), 0.80), avg_alpha > 0.005);
    if (w_sum > 1e-4) {
        let inv = 1.0 / w_sum;
        let n_len = length(n_sum);
        let n = select(vec3<f32>(0.0, 1.0, 0.0), n_sum / n_len, n_len > 1e-4);
        out.albedo = vec4<f32>(clamp(mat_sum * inv, vec3<f32>(0.0), vec3<f32>(1.0)), preserved_alpha);
        out.normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), clamp(cy_sum * inv, 0.0, 1.0));
    } else {
        out.albedo = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out.normal = vec4<f32>(0.5, 0.85, 0.5, 0.5);
    }
    return out;
}

// Clamped 5-mip dual-pass HDR bloom (Jiménez / CoD:AW downsample + 9-tap tent
// upsample). Only true HDR emitters (sun core, solar corona, water glitter,
// sunlit highlights, night lights) pass the soft-knee threshold; per-pixel
// luminance clamping keeps isolated bright pixels from flaring into giant discs.

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    out.pos = vec4<f32>(x, y, 0.5, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn clamp_and_threshold(c: vec3<f32>) -> vec3<f32> {
    let pos = max(c, vec3<f32>(0.0));
    let peak = max(pos.r, max(pos.g, pos.b));
    let clamped = pos * min(1.0, 10.0 / max(peak, 1e-5));
    let br = min(peak, 10.0);
    let threshold = 1.45;
    let knee = 0.50;
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 1e-5);
    let contrib = max(br - threshold, soft_contrib) / max(br, 1e-5);
    return clamped * contrib;
}

@fragment
fn fs_prefilter(in: VsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(src_tex));
    let a = clamp_and_threshold(textureSampleLevel(src_tex, src_samp, in.uv + vec2<f32>(-0.5, -0.5) * texel, 0.0).rgb);
    let b = clamp_and_threshold(textureSampleLevel(src_tex, src_samp, in.uv + vec2<f32>( 0.5, -0.5) * texel, 0.0).rgb);
    let c = clamp_and_threshold(textureSampleLevel(src_tex, src_samp, in.uv + vec2<f32>(-0.5,  0.5) * texel, 0.0).rgb);
    let d = clamp_and_threshold(textureSampleLevel(src_tex, src_samp, in.uv + vec2<f32>( 0.5,  0.5) * texel, 0.0).rgb);
    // Karis weights suppress single-pixel specular fireflies during prefilter.
    let wa = 1.0 / (1.0 + luma(a));
    let wb = 1.0 / (1.0 + luma(b));
    let wc = 1.0 / (1.0 + luma(c));
    let wd = 1.0 / (1.0 + luma(d));
    let rgb = (a * wa + b * wb + c * wc + d * wd) / max(wa + wb + wc + wd, 1e-5);
    return vec4<f32>(rgb, 1.0);
}

@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src_tex));
    let uv = in.uv;
    let a = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-2.0, -2.0) * t, 0.0).rgb;
    let b = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 0.0, -2.0) * t, 0.0).rgb;
    let c = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 2.0, -2.0) * t, 0.0).rgb;
    let d = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-2.0,  0.0) * t, 0.0).rgb;
    let e = textureSampleLevel(src_tex, src_samp, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 2.0,  0.0) * t, 0.0).rgb;
    let g = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-2.0,  2.0) * t, 0.0).rgb;
    let h = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 0.0,  2.0) * t, 0.0).rgb;
    let i = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 2.0,  2.0) * t, 0.0).rgb;
    let j = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0, -1.0) * t, 0.0).rgb;
    let k = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0, -1.0) * t, 0.0).rgb;
    let l = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0,  1.0) * t, 0.0).rgb;
    let m = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0,  1.0) * t, 0.0).rgb;

    var color = e * 0.125;
    color += (a + c + g + i) * 0.03125;
    color += (b + d + f + h) * 0.0625;
    color += (j + k + l + m) * 0.125;
    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src_tex));
    let uv = in.uv;
    let a = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0, -1.0) * t, 0.0).rgb;
    let b = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 0.0, -1.0) * t, 0.0).rgb;
    let c = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0, -1.0) * t, 0.0).rgb;
    let d = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0,  0.0) * t, 0.0).rgb;
    let e = textureSampleLevel(src_tex, src_samp, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0,  0.0) * t, 0.0).rgb;
    let g = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0,  1.0) * t, 0.0).rgb;
    let h = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 0.0,  1.0) * t, 0.0).rgb;
    let i = textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0,  1.0) * t, 0.0).rgb;

    let tent = (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i)) * (1.0 / 16.0);
    return vec4<f32>(tent * 0.85, 1.0);
}

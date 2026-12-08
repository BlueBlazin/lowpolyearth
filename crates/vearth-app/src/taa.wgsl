// Spatial-Temporal Anti-Aliasing & Upscaling (TAA / TAAU) compute resolve pass.
//
// Invariants:
// - Runs right before Bloom & Tonemap on `Rgba16Float` HDR targets.
// - Supports both 1:1 native TAA (`display_dims == render_dims`) and decoupled
//   spatial-temporal upscaling (`display_dims > render_dims`, e.g. 1080p -> 4K)
//   with zero extra motion-vector buffer.
// - Reads reversed-Z resolved `depth_tex` at `render_dims` (0.0 = sky, larger = closer).
// - Frame 0 / invalid history (`camera_to_prev_valid.w < 0.5`) writes the
//   reconstructed current frame straight through (`blend = 1.0`, zero ghosting).
// - Motion vectors are computed between unjittered current and previous projections
//   using 5-tap cross closest-depth dilation so stationary cameras produce zero drift.
// - Neighborhood clipping runs in Reinhard luminance-weighted YCoCg space (`gamma = 1.25`)
//   with a 5-tap Catmull-Rom history tap and subpixel + velocity-adaptive alpha.

struct TaaUniform {
    unjittered_view_proj: mat4x4<f32>,
    prev_unjittered_view_proj: mat4x4<f32>,
    inv_jittered_view_proj: mat4x4<f32>,
    /// xyz = current camera ECEF - previous camera ECEF, w = history_valid (1.0 or 0.0)
    camera_to_prev_valid: vec4<f32>,
    /// xy = current NDC jitter, zw = 1.0 / display_width, 1.0 / display_height
    jitter_inv_size: vec4<f32>,
};

@group(0) @binding(0) var hdr_cur_tex: texture_2d<f32>;
@group(0) @binding(1) var history_prev_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var history_out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var linear_samp: sampler;
@group(0) @binding(5) var<uniform> taa: TaaUniform;

const VARIANCE_GAMMA: f32 = 1.25;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(65000.0));
    return select(vec3<f32>(0.0), clamped, clamped == clamped);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn reinhard_tonemap(c: vec3<f32>) -> vec3<f32> {
    let safe = max(c, vec3<f32>(0.0));
    return safe / (1.0 + luminance(safe));
}

fn reinhard_inverse(c: vec3<f32>) -> vec3<f32> {
    let safe = max(c, vec3<f32>(0.0));
    return safe / max(1.0 - luminance(safe), 1e-4);
}

fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let y = 0.25 * rgb.r + 0.50 * rgb.g + 0.25 * rgb.b;
    let co = 0.50 * rgb.r - 0.50 * rgb.b;
    let cg = -0.25 * rgb.r + 0.50 * rgb.g - 0.25 * rgb.b;
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    let tmp = ycocg.x - ycocg.z;
    let r = tmp + ycocg.y;
    let g = ycocg.x + ycocg.z;
    let b = tmp - ycocg.y;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn clip_aabb(box_min: vec3<f32>, box_max: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (box_max + box_min);
    let extents = 0.5 * (box_max - box_min) + vec3<f32>(1e-5);
    let v_clip = history - center;
    let v_unit = v_clip / extents;
    let a_unit = abs(v_unit);
    let max_unit = max(a_unit.x, max(a_unit.y, a_unit.z));
    if (max_unit > 1.0) {
        return center + v_clip / max_unit;
    }
    return history;
}

fn sample_history_catmull_rom(uv: vec2<f32>, tex_size: vec2<f32>, inv_size: vec2<f32>) -> vec3<f32> {
    let sample_pos = uv * tex_size;
    let tex_pos1 = floor(sample_pos - 0.5) + 0.5;
    let f = sample_pos - tex_pos1;

    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-5));

    let tex_pos0 = (tex_pos1 - 1.0) * inv_size;
    let tex_pos3 = (tex_pos1 + 2.0) * inv_size;
    let tex_pos12 = (tex_pos1 + offset12) * inv_size;

    let c0 = clamp(tex_pos0, vec2<f32>(0.0), vec2<f32>(1.0));
    let c3 = clamp(tex_pos3, vec2<f32>(0.0), vec2<f32>(1.0));
    let c12 = clamp(tex_pos12, vec2<f32>(0.0), vec2<f32>(1.0));

    var result = vec3<f32>(0.0);
    result += textureSampleLevel(history_prev_tex, linear_samp, vec2<f32>(c12.x, c0.y), 0.0).rgb * (w12.x * w0.y);
    result += textureSampleLevel(history_prev_tex, linear_samp, vec2<f32>(c0.x, c12.y), 0.0).rgb * (w0.x * w12.y);
    result += textureSampleLevel(history_prev_tex, linear_samp, vec2<f32>(c12.x, c12.y), 0.0).rgb * (w12.x * w12.y);
    result += textureSampleLevel(history_prev_tex, linear_samp, vec2<f32>(c3.x, c12.y), 0.0).rgb * (w3.x * w12.y);
    result += textureSampleLevel(history_prev_tex, linear_samp, vec2<f32>(c12.x, c3.y), 0.0).rgb * (w12.x * w3.y);

    let weight_sum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return sanitize_hdr(result / max(weight_sum, 1e-5));
}

fn ndc_to_uv(ndc: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

@compute @workgroup_size(8, 8, 1)
fn cs_taa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dims = textureDimensions(history_out_tex);
    if (gid.x >= out_dims.x || gid.y >= out_dims.y) {
        return;
    }
    let render_dims = textureDimensions(hdr_cur_tex);
    let out_dims_f = vec2<f32>(out_dims);
    let render_dims_f = vec2<f32>(render_dims);
    let inv_out = vec2<f32>(1.0) / max(out_dims_f, vec2<f32>(1.0));
    let inv_render = vec2<f32>(1.0) / max(render_dims_f, vec2<f32>(1.0));

    let px_out = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * inv_out;
    let upscaling = render_dims.x != out_dims.x || render_dims.y != out_dims.y;

    let max_render_px = vec2<i32>(render_dims) - vec2<i32>(1);
    let render_pos = uv * render_dims_f;
    let base_px = select(
        px_out,
        clamp(vec2<i32>(floor(render_pos)), vec2<i32>(0), max_render_px),
        upscaling,
    );

    // Current frame sub-pixel jitter in render-pixel units (NDC jitter -> render px).
    let jitter_render_px = vec2<f32>(
        taa.jitter_inv_size.x * 0.5 * render_dims_f.x,
        -taa.jitter_inv_size.y * 0.5 * render_dims_f.y,
    );

    let center_raw = textureLoad(hdr_cur_tex, base_px, 0);
    let center_rgb = sanitize_hdr(center_raw.rgb);

    // 3x3 render-space neighborhood stats + Blackman-Harris / Gaussian spatial
    // reconstruction (for upscaling) + 5-tap cross closest reversed-Z depth dilation.
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var recon_ycocg = vec3<f32>(0.0);
    var recon_w_sum = 0.0;
    var best_depth = textureLoad(depth_tex, base_px, 0);
    var best_px = base_px;
    var min_subpx_dist_sq = 1e6;

    for (var dy = -1; dy <= 1; dy += 1) {
        for (var dx = -1; dx <= 1; dx += 1) {
            let spx = clamp(base_px + vec2<i32>(dx, dy), vec2<i32>(0), max_render_px);
            let sample_rgb = select(
                sanitize_hdr(textureLoad(hdr_cur_tex, spx, 0).rgb),
                center_rgb,
                dx == 0 && dy == 0,
            );
            let ycocg = rgb_to_ycocg(reinhard_tonemap(sample_rgb));
            m1 += ycocg;
            m2 += ycocg * ycocg;

            if (upscaling) {
                // Sample position in continuous render-pixel coordinates including jitter.
                let sample_center = vec2<f32>(spx) + vec2<f32>(0.5) - jitter_render_px;
                let delta = sample_center - render_pos;
                let d2 = dot(delta, delta);
                min_subpx_dist_sq = min(min_subpx_dist_sq, d2);
                let w = exp(-2.29 * d2);
                recon_ycocg += ycocg * w;
                recon_w_sum += w;
            }

            if (dx == 0 || dy == 0) {
                let d = select(textureLoad(depth_tex, spx, 0), best_depth, dx == 0 && dy == 0);
                if (d > best_depth) {
                    best_depth = d;
                    best_px = spx;
                }
            }
        }
    }

    let cur_ycocg = select(
        rgb_to_ycocg(reinhard_tonemap(center_rgb)),
        recon_ycocg / max(recon_w_sum, 1e-5),
        upscaling,
    );
    let cur_out_rgb = select(
        center_rgb,
        sanitize_hdr(reinhard_inverse(ycocg_to_rgb(cur_ycocg))),
        upscaling,
    );

    if (taa.camera_to_prev_valid.w < 0.5) {
        textureStore(history_out_tex, px_out, vec4<f32>(cur_out_rgb, center_raw.a));
        return;
    }

    m1 *= 1.0 / 9.0;
    m2 *= 1.0 / 9.0;
    let sigma = sqrt(max(m2 - m1 * m1, vec3<f32>(0.0)));
    let box_min = min(m1 - VARIANCE_GAMMA * sigma, cur_ycocg);
    let box_max = max(m1 + VARIANCE_GAMMA * sigma, cur_ycocg);

    // Compute unjittered screen-space velocity from current frame to previous frame.
    let best_uv = (vec2<f32>(best_px) + vec2<f32>(0.5)) * inv_render;
    let best_ndc = vec2<f32>(best_uv.x * 2.0 - 1.0, 1.0 - best_uv.y * 2.0);
    var cur_clip: vec4<f32>;
    var prev_clip: vec4<f32>;
    if (best_depth > 1e-6) {
        let h = taa.inv_jittered_view_proj * vec4<f32>(best_ndc, best_depth, 1.0);
        let pos_cur = h.xyz / max(abs(h.w), 1e-6);
        let pos_prev = pos_cur + taa.camera_to_prev_valid.xyz;
        cur_clip = taa.unjittered_view_proj * vec4<f32>(pos_cur, 1.0);
        prev_clip = taa.prev_unjittered_view_proj * vec4<f32>(pos_prev, 1.0);
    } else {
        // Sky / infinite distance: pure rotational reprojection without parallax.
        let h = taa.inv_jittered_view_proj * vec4<f32>(best_ndc, 1e-4, 1.0);
        let ray_dir = normalize(h.xyz / max(abs(h.w), 1e-6));
        cur_clip = taa.unjittered_view_proj * vec4<f32>(ray_dir, 0.0);
        prev_clip = taa.prev_unjittered_view_proj * vec4<f32>(ray_dir, 0.0);
    }

    if (cur_clip.w <= 1e-5 || prev_clip.w <= 1e-5) {
        textureStore(history_out_tex, px_out, vec4<f32>(cur_out_rgb, center_raw.a));
        return;
    }

    let cur_uv_unjit = ndc_to_uv(cur_clip.xy / cur_clip.w);
    let prev_uv_unjit = ndc_to_uv(prev_clip.xy / prev_clip.w);
    let velocity = prev_uv_unjit - cur_uv_unjit;
    let prev_uv = uv + velocity;

    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        textureStore(history_out_tex, px_out, vec4<f32>(cur_out_rgb, center_raw.a));
        return;
    }

    let hist_rgb = sample_history_catmull_rom(prev_uv, out_dims_f, inv_out);
    let hist_ycocg = rgb_to_ycocg(reinhard_tonemap(hist_rgb));
    let clipped_hist = clip_aabb(box_min, box_max, hist_ycocg);

    let pixel_vel = length(velocity * out_dims_f);
    let velocity_factor = clamp(pixel_vel * 0.25, 0.0, 1.0);
    var alpha = mix(0.10, 0.25, velocity_factor);
    if (upscaling) {
        // Sub-pixel sample proximity weighting: output pixels directly struck by
        // the current jittered render sample update briskly, while neighboring
        // sub-pixels retain crisp accumulated display-res history.
        let hit_weight = exp(-3.5 * min_subpx_dist_sq);
        let scale_ratio = max(out_dims_f.x / max(render_dims_f.x, 1.0), 1.0);
        let base_lo = clamp(0.10 / scale_ratio, 0.04, 0.12);
        alpha = mix(base_lo, 0.28, max(velocity_factor, hit_weight * 0.65));
    }

    let blended_ycocg = mix(clipped_hist, cur_ycocg, alpha);
    let resolved_rgb = sanitize_hdr(reinhard_inverse(ycocg_to_rgb(blended_ycocg)));
    textureStore(history_out_tex, px_out, vec4<f32>(resolved_rgb, center_raw.a));
}

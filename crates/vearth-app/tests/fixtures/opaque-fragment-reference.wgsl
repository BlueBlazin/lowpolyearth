// Independent pre-specialization fragment reference; shared helpers and ABI
// are supplied by opaque_shader_tests. Keeps all four alpha/dither discards
// explicit while delegating opaque shading to shade_surface for parity checks.
@fragment
fn fs_reference(in: VsOut) -> @location(0) vec4<f32> {
    let vehicle_uv_dx = dpdx(in.vehicle_uv);
    let vehicle_uv_dy = dpdy(in.vehicle_uv);
    let pixel_noise = pixel_hash(vec2<u32>(floor(in.clip.xy)));
    let a = in.fade;
    if (a < 1.0) {
        let keep = select(pixel_noise >= 1.0 + a, pixel_noise < a, 0.0 <= a);
        if (!keep) {
            discard;
        }
    }
    let material_id = (in.face_mat >> 5u) & 255u;
    let is_foliage = material_id >= 22u && material_id < 66u;
    let is_tree_material = material_id == 13u || is_foliage;
    let is_near_tree = in.tree_transition < 0.0;
    if (is_tree_material) {
        let near_blend = select(
            clamp(in.tree_transition, 0.0, 1.0),
            clamp(-in.tree_transition - 1.0, 0.0, 1.0),
            is_near_tree,
        );
        let keep_tree = select(
            pixel_noise >= near_blend,
            pixel_noise < near_blend,
            is_near_tree,
        );
        if (!keep_tree) {
            discard;
        }
        if (in.tree_lod_alpha < 1.0) {
            let lod_noise = pixel_hash(vec2<u32>(floor(in.clip.xy)) + vec2<u32>(37u, 91u));
            let alpha = in.tree_lod_alpha;
            let keep_lod = select(lod_noise >= 1.0 + alpha, (lod_noise < alpha), 0.0 <= alpha);
            if (!keep_lod) {
                discard;
            }
        }
    }
    let is_foliage_card = is_foliage && ((in.face_mat & (1u << 13u)) != 0u);
    var foliage_card = vec4<f32>(0.72, 0.5, 0.0, 1.0);
    if (is_foliage_card) {
        foliage_card = textureSampleGrad(
            foliage_atlas_tex, atlas_samp, in.vehicle_uv, vehicle_uv_dx, vehicle_uv_dy,
        );
        if (foliage_card.a < 0.44) {
            discard;
        }
    }
    return shade_surface(in, vehicle_uv_dx, vehicle_uv_dy, foliage_card);
}

// Entry-point suffix concatenated after `world_shader_source()` to bake
// natural terrain cells into `64x64` tiles of the virtual terrain material
// atlas (`terrain_atlas.rs`).
//
// Invariants:
// - Uses `surface_vertex_with_height(..., true, false)` so `world_pos`,
//   `base_normal`, `color`, `terrain_weights`, `terrain_subweights`, and
//   `sample_pitch_m` match live rendering identically.
// - Projects cell-local `(pos.x, pos.z) in [0, 32]^2` directly into clip space
//   `[-1, +1] x [+1, -1]` so every texel center `(0.5..63.5)/64` is covered
//   and vertical skirt edges have zero projected area in XZ.
// - Evaluates `terrain_surface_material_at_elev` / `farmland_surface_material`
//   with isotropic texel derivatives (`step_m = max(sample_pitch_m * 0.5, 0.25)`).

struct TerrainBakeOut {
    @location(0) albedo_rough: vec4<f32>,
    @location(1) normal_meta: vec4<f32>,
};

@vertex
fn vs_bake_terrain(in: VsIn, @builtin(instance_index) chunk_index: u32) -> VsOut {
    var out = surface_vertex_with_height(
        in.pos, in.face_ao, in.rgba, chunk_index, true, false,
    );
    out.clip = vec4<f32>(
        (in.pos.x / 32.0) * 2.0 - 1.0,
        1.0 - (in.pos.z / 32.0) * 2.0,
        0.5,
        1.0,
    );
    return out;
}

@vertex
fn vs_bake_terrain_packed(in: PackedVsIn, @builtin(instance_index) chunk_index: u32) -> VsOut {
    let pos = unpack_packed_position(in);
    var out = surface_vertex_with_height(
        pos, unpack_packed_face(in), unpack_packed_rgba(in), chunk_index, true, false,
    );
    out.clip = vec4<f32>(
        (pos.x / 32.0) * 2.0 - 1.0,
        1.0 - (pos.z / 32.0) * 2.0,
        0.5,
        1.0,
    );
    return out;
}

@fragment
fn fs_bake_terrain(in: VsOut) -> TerrainBakeOut {
    let material_id = (in.face_mat >> 5u) & 255u;
    let blended_terrain = dot(in.terrain_weights, vec4<f32>(1.0)) > 0.0;
    var ground_weights = in.terrain_weights;
    var ground_subweights = in.terrain_subweights;
    if (!blended_terrain) {
        if (material_id == 4u || material_id == 69u) {
            ground_weights = vec4<f32>(0.0, 0.0, 1.0, 0.0);
        } else if (material_id == 5u || material_id == 68u) {
            ground_weights = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        } else if (material_id == 2u || material_id == 6u || material_id == 66u
            || material_id == 67u || material_id == 77u || material_id == 78u) {
            ground_weights = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        } else {
            ground_weights = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        }
        if (material_id == 67u) {
            ground_subweights = vec4<f32>(0.0, 0.0, 1.0, 0.0);
        } else if (material_id == 66u) {
            ground_subweights = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        } else if (material_id == 6u || material_id == 68u || material_id == 69u || material_id == 70u) {
            ground_subweights = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        } else {
            ground_subweights = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        }
    } else {
        let sub_w_sum = dot(max(ground_subweights, vec4<f32>(0.0)), vec4<f32>(1.0));
        ground_subweights = select(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            max(ground_subweights, vec4<f32>(0.0)) / sub_w_sum,
            sub_w_sum > 1e-5,
        );
    }
    let gw_pos = max(ground_weights, vec4<f32>(0.0));
    let gw_norm = gw_pos / max(dot(gw_pos, vec4<f32>(1.0)), 1e-5);

    let base_normal = normalize(in.base_normal);
    let material_position = in.world_pos + g.material_origin.xyz;
    let pc = g.planet_center.xyz;
    let up = normalize(in.world_pos - pc);
    let pole_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
    let east = normalize(cross(pole_ref, up));
    let north = cross(up, east);

    let cam_r = length(pc);
    let cam_up = -pc / max(cam_r, 1.0);
    let rel_up_m = dot(in.world_pos, cam_up);
    let horiz_sq = max(dot(in.world_pos, in.world_pos) - rel_up_m * rel_up_m, 0.0);
    let elev_above_sea_m = (cam_r - g.planet_center.w) + rel_up_m
        + horiz_sq / (2.0 * max(g.planet_center.w, 1000.0));

    let step_m = max(in.sample_pitch_m * 0.5, 0.25);
    let world_dx = east * step_m;
    let world_dy = north * step_m;

    var terrain_surface: TerrainSurface;
    if (material_id >= 72u && material_id <= 78u) {
        terrain_surface = farmland_surface_material(
            in.color, material_position, in.world_pos, base_normal, up,
            material_id, in.sample_pitch_m, world_dx, world_dy,
            vec2<f32>(0.0, 0.0),
        );
    } else {
        let terrain_humid_warm = smoothstep(18.0, 25.0, g.weather0.x)
            * smoothstep(0.70, 0.86, g.weather0.y);
        let climate_env = vec4<f32>(
            terrain_humid_warm,
            g.weather0.x,
            clamp(g.weather0.y, 0.0, 1.0),
            clamp(g.weather1.x, 0.0, 1.0),
        );
        terrain_surface = terrain_surface_material_at_elev(
            in.color, material_position, in.world_pos, base_normal, up,
            ground_weights, ground_subweights, in.sample_pitch_m, world_dx, world_dy,
            climate_env, material_id, elev_above_sea_m,
        );
    }

    var albedo = terrain_surface.color;
    let local_weather_detail = 1.0 - smoothstep(48.0, 512.0, in.sample_pitch_m);

    // Match `shader.wgsl:shade_surface` temperate autumn ground shift.
    let g_phase = g.surface.x;
    let g_autumn = smoothstep(0.56, 0.69, g_phase)
        * (1.0 - smoothstep(0.84, 0.94, g_phase));
    let g_temp_lat = smoothstep(0.36, 0.52, abs(up.z))
        * (1.0 - smoothstep(0.84, 0.94, abs(up.z)));
    let g_autumn_w = g_autumn * g_temp_lat * (1.0 - smoothstep(18.0, 24.0, g.weather0.x));
    if (g_autumn_w > 0.005) {
        let greenness = smoothstep(0.015, 0.085, albedo.g - max(albedo.r, albedo.b));
        let wood_grass_w = clamp((gw_norm.y + gw_norm.z) * greenness * g_autumn_w, 0.0, 0.85);
        let litter_hue = 0.5 + 0.5 * sin(material_position.x * 0.007 + material_position.y * 0.0053)
            * cos(material_position.z * 0.0061 - material_position.x * 0.0041);
        let autumn_ground = mix(
            vec3<f32>(0.135, 0.082, 0.022),
            vec3<f32>(0.155, 0.056, 0.018),
            litter_hue,
        );
        albedo = mix(albedo, autumn_ground, wood_grass_w * 0.78);
    }

    // Match `shader.wgsl:shade_surface` semantic field lifecycle response.
    var field_runtime_presence = 1.0;
    if (material_id >= 72u && material_id <= 78u) {
        let local_phase = g.surface.x;
        let astronomical_phase = g.weather6.w;
        let moisture = clamp(max(g.weather1.x, g.weather6.y), 0.0, 1.0);
        let monsoonal = smoothstep(0.58, 0.78, g.weather0.y)
            * smoothstep(0.20, 0.54, moisture);
        let tropical = smoothstep(18.0, 24.0, g.weather0.x) * (1.0 - monsoonal);
        let tropical_cycle = fract(astronomical_phase * 2.0);
        let temperate_growth = smoothstep(0.10, 0.25, local_phase)
            * (1.0 - smoothstep(0.67, 0.84, local_phase));
        let temperate_bloom = smoothstep(0.24, 0.36, local_phase)
            * (1.0 - smoothstep(0.52, 0.62, local_phase));
        let temperate_senescent = smoothstep(0.62, 0.76, local_phase)
            * (1.0 - smoothstep(0.91, 0.98, local_phase));
        let temperate_stubble = smoothstep(0.74, 0.82, local_phase)
            * (1.0 - smoothstep(0.94, 0.995, local_phase));
        let tropical_growth = smoothstep(0.05, 0.18, tropical_cycle)
            * (1.0 - smoothstep(0.66, 0.82, tropical_cycle)) * moisture;
        let monsoon_growth = smoothstep(0.20, 0.58, moisture);
        let growth = mix(
            temperate_growth,
            mix(tropical_growth, monsoon_growth, monsoonal),
            max(tropical, monsoonal),
        );
        let senescent = max(
            temperate_senescent * (1.0 - max(tropical, monsoonal)),
            g.weather4.x * 0.76,
        );
        let stubble = temperate_stubble * (1.0 - max(tropical, monsoonal));
        if (material_id == 72u) {
            field_runtime_presence = 0.0;
        } else if (material_id == 73u) {
            albedo = mix(albedo, vec3<f32>(0.12596739, 0.08898153, 0.04696420), 0.08);
            field_runtime_presence = 0.0;
        } else if (material_id == 74u) {
            albedo = mix(albedo, vec3<f32>(0.76776876, 0.46236137, 0.50707851), temperate_bloom * 0.48);
            albedo = mix(albedo, vec3<f32>(0.38005634, 0.10048151, 0.04323364), senescent * 0.72);
            albedo = mix(vec3<f32>(0.12596739, 0.08898153, 0.04696420), albedo, 0.18 + growth * 0.82);
            field_runtime_presence = max(growth, max(temperate_bloom, senescent));
        } else if (material_id == 75u) {
            field_runtime_presence = 0.0;
        } else if (material_id == 76u) {
            albedo = mix(albedo, vec3<f32>(0.155, 0.232, 0.082), growth * 0.26);
            albedo = mix(albedo, vec3<f32>(0.245, 0.215, 0.095), senescent * 0.30);
            field_runtime_presence = max(growth, senescent);
        } else if (material_id == 77u) {
            albedo = mix(albedo, vec3<f32>(0.135, 0.205, 0.072), growth * 0.38);
            field_runtime_presence = growth;
        } else {
            albedo = mix(albedo, vec3<f32>(0.215, 0.150, 0.068), 0.22 + (1.0 - growth) * 0.36);
            field_runtime_presence = max(stubble, growth);
        }
    }

    // Match `shader.wgsl:shade_surface` vegetated ground response.
    if (blended_terrain || material_id == 3u || material_id == 70u
        || (material_id >= 72u && material_id <= 76u)) {
        let vegetation_weight = select(1.0, in.terrain_weights.y, blended_terrain);
        let growing_season = smoothstep(0.06, 0.22, g.surface.x)
            * (1.0 - smoothstep(0.74, 0.94, g.surface.x));
        let upward_vegetation = smoothstep(0.12, 0.55, dot(base_normal, up));
        let climate_green = g.weather0.y * (1.0 - g.weather4.x)
            * smoothstep(-8.0, 8.0, g.weather0.x) * growing_season
            * upward_vegetation;
        let green_flush = max(g.weather1.x * g.weather0.y, climate_green * 0.60)
            * local_weather_detail
            * select(1.0, field_runtime_presence, material_id >= 72u && material_id <= 78u);
        let dry = select(
            clamp((1.0 - g.weather0.y) * max(g.weather0.x / 32.0, 0.0), 0.0, 1.0),
            0.0,
            material_id == 70u && !blended_terrain,
        ) * local_weather_detail;
        if (blended_terrain || material_id == 3u || material_id == 70u) {
            let healthy_grass = smoothstep(0.08, 0.42, green_flush) * vegetation_weight;
            albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.86, 0.97, 0.78), healthy_grass);
        } else {
            albedo = mix(albedo, vec3<f32>(0.25, 0.34, 0.12), green_flush * 0.12 * vegetation_weight);
        }
        albedo = mix(albedo, vec3<f32>(0.40, 0.30, 0.14), dry * 0.26 * vegetation_weight);
    }

    let dn = terrain_surface.normal - base_normal;
    let dn_en = vec2<f32>(dot(dn, east), dot(dn, north));
    // Valid baked texels store occlusion in `[0.25, 1.0]` (`0.0` = unbaked).
    let baked_occ = clamp(terrain_surface.occlusion, 0.25, 1.0);

    var out: TerrainBakeOut;
    out.albedo_rough = vec4<f32>(
        sqrt(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0))),
        clamp(terrain_surface.roughness, 0.04, 1.0),
    );
    out.normal_meta = vec4<f32>(
        clamp(dn_en * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0)),
        clamp(terrain_surface.gloss_scale, 0.0, 1.0),
        baked_occ,
    );
    return out;
}

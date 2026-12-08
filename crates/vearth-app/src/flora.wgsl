// Cell-instanced procedural flora. There is deliberately no vertex buffer:
// Indexed vertex_index selects a canonical field candidate and one of the 24
// opaque face vertices, while instance_index selects one
// FloraInstance.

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

struct FloraInstance {
    // Camera-relative affine transform as three rows; the fourth row is fixed.
    model_x: vec4<f32>,
    model_y: vec4<f32>,
    model_z: vec4<f32>,
    // seed lo/hi, owning cell i/j
    identity: vec4<u32>,
    // packed archetype/phenology/style/calendar, plant LOD, candidate limit, face/level
    state: vec4<u32>,
    // row heading, base density, signed terrain fade, signed plant-LOD fade
    params: vec4<f32>,
    coverage: array<u32, 8>,
    // Owning-cell k=0 base and signed offsets, in centimetres, row-major 5x5.
    ground_base_cm: i32,
    // Twenty-five signed 13-bit centimetre offsets.
    ground_offsets_cm: array<u32, 11>,
    // Bit-cast/packed row spacing and reduced phases at the cell's local origin.
    crop_rows: array<u32, 3>,
    // Explicitly matches FloraInstance's 192-byte storage-array stride.
    padding: u32,
};

struct SunShadow {
    light_view_proj_0: mat4x4<f32>,
    light_view_proj_1: mat4x4<f32>,
    splits: vec4<f32>,
    // x = inverse resolution, y = shadow strength (0 disables), z/w = receiver bias.
    tuning: vec4<f32>,
    normal_bias: vec4<f32>,
};


@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> flora: array<FloraInstance>;
@group(2) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(2) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(2) @binding(2) var<uniform> sun_shadow: SunShadow;
@group(3) @binding(0) var leaf_atlas: texture_2d_array<f32>;
@group(3) @binding(1) var leaf_sampler: sampler;
@group(3) @binding(3) var landscape_noise_tex: texture_2d<f32>;
@group(3) @binding(6) var landscape_slope_tex: texture_2d<f32>;
@group(3) @binding(7) var smooth_samp: sampler;

struct FloraOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) terrain_fade: f32,
    @location(4) plant_fade: f32,
    @location(5) @interpolate(flat) archetype: u32,
    @location(6) field_uv: vec2<f32>,
    @location(7) @interpolate(flat) field_instance: u32,
    // x = normalized vertical coordinate along vineyard trellis canopy (0 bottom..1 apex),
    // y = 1.0 on vineyard foliage crown, 0.0 otherwise.
    @location(8) trellis_uv: vec2<f32>,
    // Local double-sided botanical card coordinates: x in [-1, 1], y in [0, 1].
    @location(9) card_uv: vec2<f32>,
    // x = per-card deterministic random [0, 1], y = 0 non-card / 1 foliage card / 2 blossom card.
    @location(10) card_meta: vec2<f32>,
};

fn hash_u32(value: u32) -> u32 {
    var x = value;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn candidate_hash(f: FloraInstance, gx: u32, gz: u32, layer: u32, salt: u32) -> u32 {
    var h = f.identity.x ^ (f.identity.y * 0x9e3779b9u);
    h = hash_u32(h ^ (gx * 0x85ebca6bu));
    h = hash_u32(h ^ (gz * 0xc2b2ae35u));
    return hash_u32(h ^ (layer * 0x27d4eb2du) ^ salt);
}

fn hash_unit(value: u32) -> f32 {
    return f32(value >> 8u) * (1.0 / 16777216.0);
}

fn cascade_sun_visibility(world_pos: vec3<f32>, ndl: f32, cascade: u32) -> f32 {
    var light_view_proj = sun_shadow.light_view_proj_0;
    if (cascade == 1u) {
        light_view_proj = sun_shadow.light_view_proj_1;
    }
    let projected = light_view_proj * vec4<f32>(world_pos, 1.0);
    let uv = projected.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (projected.z <= 0.0 || projected.z >= 1.0
        || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return 1.0;
    }
    let inv_depth = select(sun_shadow.normal_bias.z, sun_shadow.normal_bias.w, cascade == 1u);
    let depth_bias = select(
        sun_shadow.tuning.z + sun_shadow.tuning.w * (1.0 - ndl),
        (0.35 + 0.75 * (1.0 - ndl)) * inv_depth,
        inv_depth > 0.0,
    );
    let reference = projected.z - depth_bias;
    let visibility = textureSampleCompare(
        sun_shadow_tex, sun_shadow_samp, uv, i32(cascade), reference,
    );
    // Match terrain so vegetation receives the same shadow contrast.
    return mix(1.0, visibility, sun_shadow.tuning.y);
}

fn sun_visibility(world_pos: vec3<f32>, ndl: f32) -> f32 {
    if (sun_shadow.tuning.y <= 0.0 || ndl <= 0.0) {
        return 1.0;
    }
    let distance_m = length(world_pos);
    if (distance_m >= sun_shadow.splits.y) {
        return 1.0;
    }
    if (distance_m < sun_shadow.splits.z) {
        return cascade_sun_visibility(world_pos, ndl, 0u);
    }
    if (distance_m < sun_shadow.splits.x) {
        let near_visibility = cascade_sun_visibility(world_pos, ndl, 0u);
        let far_visibility = cascade_sun_visibility(world_pos, ndl, 1u);
        let blend = smoothstep(sun_shadow.splits.z, sun_shadow.splits.x, distance_m);
        return mix(near_visibility, far_visibility, blend);
    }
    let far_visibility = cascade_sun_visibility(world_pos, ndl, 1u);
    let fade = smoothstep(sun_shadow.splits.w, sun_shadow.splits.y, distance_m);
    return mix(far_visibility, 1.0, fade);
}

fn coverage_at(f: FloraInstance, x: u32, z: u32) -> bool {
    let bit = z * 16u + x;
    return (f.coverage[bit >> 5u] & (1u << (bit & 31u))) != 0u;
}

fn model_point(f: FloraInstance, local: vec3<f32>) -> vec3<f32> {
    let point = vec4<f32>(local, 1.0);
    return vec3<f32>(
        dot(f.model_x, point),
        dot(f.model_y, point),
        dot(f.model_z, point),
    );
}

fn model_axis_x(f: FloraInstance) -> vec3<f32> {
    return vec3<f32>(f.model_x.x, f.model_y.x, f.model_z.x);
}

fn model_axis_y(f: FloraInstance) -> vec3<f32> {
    return vec3<f32>(f.model_x.y, f.model_y.y, f.model_z.y);
}

fn model_axis_z(f: FloraInstance) -> vec3<f32> {
    return vec3<f32>(f.model_x.z, f.model_y.z, f.model_z.z);
}

fn ground_offset_cm(f: FloraInstance, index: u32) -> i32 {
    let bit = index * 13u;
    let word = bit >> 5u;
    let shift = bit & 31u;
    var packed = f.ground_offsets_cm[word] >> shift;
    if (shift > 19u) {
        packed |= f.ground_offsets_cm[word + 1u] << (32u - shift);
    }
    let value = packed & 0x1fffu;
    return i32(value << 19u) >> 19;
}

fn ground_height(f: FloraInstance, fx: f32, fz: f32) -> f32 {
    let ground_cm = f32(f.ground_base_cm);
    let grid = clamp(vec2<f32>(fx, fz), vec2<f32>(0.0), vec2<f32>(1.0)) * 4.0;
    let p0 = vec2<u32>(floor(grid));
    let p1 = min(p0 + vec2<u32>(1u), vec2<u32>(4u));
    let t = fract(grid);
    let i00 = p0.y * 5u + p0.x;
    let i10 = p0.y * 5u + p1.x;
    let i01 = p1.y * 5u + p0.x;
    let i11 = p1.y * 5u + p1.x;
    let o00 = ground_offset_cm(f, i00);
    let o10 = ground_offset_cm(f, i10);
    let o01 = ground_offset_cm(f, i01);
    let o11 = ground_offset_cm(f, i11);
    let h00 = (ground_cm + f32(o00)) * 0.01;
    let h10 = (ground_cm + f32(o10)) * 0.01;
    let h01 = (ground_cm + f32(o01)) * 0.01;
    let h11 = (ground_cm + f32(o11)) * 0.01;
    if (t.y <= t.x) {
        return h00 + (h10 - h00) * t.x + (h11 - h10) * t.y;
    }
    return h00 + (h11 - h01) * t.x + (h01 - h00) * t.y;
}

struct CropForm {
    height_min_m: f32,
    height_range_m: f32,
    stem_width_m: f32,
    leaf_width_m: f32,
    head_diameter_m: f32,
    max_head_enlargement: f32,
};

fn crop_form(archetype: u32, lod: u32) -> CropForm {
    var form = CropForm(0.65, 0.45, 0.035, 0.075, 0.12, 2.20);
    if (lod == 0u) {
        switch archetype {
            case 1u: { form = CropForm(0.40, 0.38, 0.055, 0.18, 0.22, 2.00); }
            case 2u: { form = CropForm(1.40, 0.80, 0.060, 0.13, 0.18, 2.10); }
            case 3u: { form = CropForm(0.28, 0.27, 0.050, 0.16, 0.20, 1.90); }
            default: {}
        }
    } else if (lod == 1u) {
        form = CropForm(0.78, 0.34, 0.10, 0.24, 0.36, 1.80);
        switch archetype {
            case 1u: { form = CropForm(0.48, 0.34, 0.12, 0.30, 0.46, 1.70); }
            case 2u: { form = CropForm(1.45, 0.70, 0.12, 0.28, 0.42, 1.80); }
            case 3u: { form = CropForm(0.34, 0.28, 0.10, 0.28, 0.48, 1.65); }
            default: {}
        }
    } else {
        form = CropForm(0.68, 0.28, 0.18, 0.55, 1.30, 1.50);
        switch archetype {
            case 1u: { form = CropForm(0.48, 0.30, 0.18, 0.60, 1.35, 1.45); }
            case 2u: { form = CropForm(0.95, 0.50, 0.20, 0.65, 1.40, 1.45); }
            case 3u: { form = CropForm(0.38, 0.26, 0.18, 0.58, 1.32, 1.45); }
            default: {}
        }
    }
    return form;
}

fn flower_form(archetype: u32, lod: u32) -> CropForm {
    var form = CropForm(0.38, 0.40, 0.045, 0.13, 0.18, 2.20);
    if (lod == 0u) {
        switch archetype {
            case 5u: { form = CropForm(0.30, 0.42, 0.042, 0.14, 0.16, 2.25); }
            case 6u: { form = CropForm(0.22, 0.36, 0.032, 0.10, 0.12, 2.35); }
            default: {}
        }
    } else if (lod == 1u) {
        form = CropForm(0.46, 0.36, 0.11, 0.30, 0.55, 1.75);
        switch archetype {
            case 5u: { form = CropForm(0.38, 0.38, 0.10, 0.28, 0.50, 1.80); }
            case 6u: { form = CropForm(0.30, 0.34, 0.085, 0.24, 0.44, 1.85); }
            default: {}
        }
    } else {
        form = CropForm(0.50, 0.32, 0.22, 0.64, 1.38, 1.45);
        switch archetype {
            case 5u: { form = CropForm(0.44, 0.32, 0.20, 0.60, 1.32, 1.50); }
            case 6u: { form = CropForm(0.36, 0.32, 0.18, 0.54, 1.25, 1.55); }
            default: {}
        }
    }
    return form;
}

struct OrchardForm {
    trunk_height_m: f32,
    trunk_width_m: f32,
    crown_height_m: f32,
    crown_along_m: f32,
    crown_across_m: f32,
};

fn orchard_form(lod: u32) -> OrchardForm {
    if (lod == 0u) {
        return OrchardForm(1.15, 0.18, 1.85, 2.45, 2.15);
    } else if (lod == 1u) {
        return OrchardForm(1.05, 0.28, 1.75, 3.10, 2.45);
    }
    return OrchardForm(0.78, 0.42, 1.62, 5.20, 2.70);
}

struct VineyardForm {
    mass_bottom_m: f32,
    mass_height_m: f32,
    mass_along_m: f32,
    mass_across_m: f32,
    post_height_m: f32,
    post_width_m: f32,
    post_period: u32,
};

fn vineyard_form(lod: u32) -> VineyardForm {
    if (lod == 0u) {
        return VineyardForm(0.50, 0.98, 2.25, 0.64, 1.85, 0.09, 4u);
    } else if (lod == 1u) {
        return VineyardForm(0.46, 1.00, 3.80, 0.80, 1.78, 0.12, 6u);
    }
    return VineyardForm(0.34, 0.92, 6.40, 1.02, 0.0, 0.0, 0u);
}

fn crop_head_scale(form: CropForm, clip_w: f32) -> f32 {
    // g.viewport.y is the physical framebuffer height. This keeps the floor
    // stable when output/render scale changes instead of using CSS points.
    let projected_px = form.head_diameter_m * g.viewport.y
        / (2.0 * max(g.viewport.z, 0.0001) * max(abs(clip_w), 0.001));
    return clamp(1.75 / max(projected_px, 0.0001), 1.0, form.max_head_enlargement);
}

fn face_corner(vertex: u32) -> vec2<f32> {
    let corner = vertex % 4u;
    switch corner {
        case 0u: { return vec2<f32>(-1.0, 0.0); }
        case 1u: { return vec2<f32>( 1.0, 0.0); }
        case 2u: { return vec2<f32>( 1.0, 1.0); }
        default: { return vec2<f32>(-1.0, 1.0); }
    }
}

struct BoxVertex {
    position: vec3<f32>,
    normal: vec3<f32>,
};

// Three crossed, double-sided tapered ribbons reuse the six-quad topology.
// No alpha texture, blending, animation, or per-plant upload is required.
fn crop_ribbon_vertex(vertex: u32, center: vec3<f32>, half_extent: vec3<f32>) -> BoxVertex {
    let face = vertex / 4u;
    let back = (face & 1u) != 0u;
    let blade = face / 2u;
    let corner = face_corner(vertex);
    let u = select(corner.x, -corner.x, back);
    let t = corner.y;
    let axes = array<vec2<f32>, 3>(
        vec2<f32>(1.0, 0.0), vec2<f32>(0.5, 0.8660254), vec2<f32>(-0.5, 0.8660254),
    );
    let axis = axes[blade];
    let width = mix(0.88, 0.24, t);
    let bend = (t * t) * (f32(blade) - 0.7) * 0.16;
    let p = vec3<f32>(axis.x * u * width + bend, t * 2.0 - 1.0,
        axis.y * u * width);
    let n = normalize(vec3<f32>(-axis.y, 0.30, axis.x));
    return BoxVertex(center + p * half_extent, select(n, -n, back));
}

// Rounded trellis canopy for managed vineyard rows (annual crops collapse in
// vs_flora and render via farmland_surface_material + 3D ground cover).
// Keep the ordinary closed topology so distant vineyards benefit from early Z.
fn crop_canopy_vertex(vertex: u32, center: vec3<f32>, half_extent: vec3<f32>) -> BoxVertex {
    var shape = box_vertex(vertex, vec3<f32>(0.0), vec3<f32>(1.0));
    let top = shape.position.y > 0.0;
    shape.position.z *= select(0.88, 0.56, top);
    shape.position.x *= select(1.0, 0.94, top);
    shape.position.y += select(0.0, -abs(shape.position.x) * 0.10, top);
    shape.position = center + shape.position * half_extent;
    let soft_up = select(0.32, 0.85, top);
    shape.normal = normalize(shape.normal + vec3<f32>(0.0, soft_up, 0.0));
    return shape;
}

// Arched leafy trellis crown for managed vineyard rows: narrows toward the
// woody cordon underneath, swells over the fruiting wire, and pinches into an
// arched crown ridge with subtle longitudinal vine-clump modulation.
fn vineyard_canopy_vertex(
    vertex: u32,
    center: vec3<f32>,
    half_extent: vec3<f32>,
    clump_phase: f32,
) -> BoxVertex {
    var shape = box_vertex(vertex, vec3<f32>(0.0), vec3<f32>(1.0));
    let top = shape.position.y > 0.0;
    let clump = sin(shape.position.x * 1.5707963 + clump_phase * 6.2831853);
    shape.position.z *= select(0.68, 0.44 + 0.06 * clump, top);
    shape.position.x *= select(0.96, 0.92, top);
    if (top) {
        let ridge_lift = 0.10 - abs(shape.position.x) * 0.08 + clump * 0.07;
        shape.position.y += ridge_lift;
        shape.normal = normalize(vec3<f32>(
            shape.normal.x * 0.35,
            0.92,
            shape.position.z * 1.15 + shape.normal.z * 0.45,
        ));
    } else {
        shape.normal = normalize(vec3<f32>(
            shape.normal.x * 0.40,
            -0.24 + shape.normal.y * 0.45,
            shape.normal.z * 0.90,
        ));
    }
    shape.position = center + shape.position * half_extent;
    return shape;
}

fn plant_mass_vertex(vertex: u32, center: vec3<f32>, half_extent: vec3<f32>) -> BoxVertex {
    // Six diamond sectors form a closed twelve-triangle plant mass using
    // the same index topology as the stem boxes. Pointed ends and a hexagonal
    // silhouette avoid rectangular flower bands without extra instances.
    let ring = array<vec2<f32>, 6>(
        vec2<f32>(1.0, 0.0), vec2<f32>(0.5, 0.8660254),
        vec2<f32>(-0.5, 0.8660254), vec2<f32>(-1.0, 0.0),
        vec2<f32>(-0.5, -0.8660254), vec2<f32>(0.5, -0.8660254),
    );
    let sector = vertex / 4u;
    let corner = vertex % 4u;
    var p = vec3<f32>(ring[(sector + 1u) % 6u].x, 0.0, ring[(sector + 1u) % 6u].y);
    if (corner == 1u) { p = vec3<f32>(0.0, -1.0, 0.0); }
    if (corner == 2u) { p = vec3<f32>(ring[sector].x, 0.0, ring[sector].y); }
    if (corner == 3u) { p = vec3<f32>(0.0, 1.0, 0.0); }
    return BoxVertex(center + p * half_extent,
        normalize(p / max(half_extent, vec3<f32>(0.001))));
}

// Flower species silhouette families (0 extra triangles; reuses 24-vertex topology):
//   0 = Tulip / Poppy / Ranunculus goblet cup
//   1 = Lavender slender upright flower spike (Valensole, Sault)
//   2 = Lupin / Bluebonnet vertical spire (Texas Hill Country, Lake Tekapo)
//   3 = Canola / Nemophila / Shibazakura / Sunflower floral tuft
fn flower_family(style: u32) -> u32 {
    switch style {
        case 7u, 8u: { return 1u; }
        case 27u, 28u: { return 2u; }
        case 3u, 16u, 17u, 18u, 31u, 32u, 33u, 34u: { return 3u; }
        default: { return 0u; }
    }
}

fn is_lavender_style(style: u32) -> bool {
    return style == 7u || style == 8u;
}

fn is_blossom_ocean_style(style: u32) -> bool {
    switch style {
        case 3u, 16u, 17u, 18u, 31u, 32u, 33u, 34u: { return true; }
        default: { return false; }
    }
}

fn is_dry_superbloom_style(style: u32) -> bool {
    switch style {
        case 20u, 21u, 24u, 25u, 26u, 30u: { return true; }
        default: { return false; }
    }
}

// Subtle organic elevation lift of the continuous botanical canopy carpet above
// the 5x5 terrain heightfield (0.18..0.38 m for dense beds; lower for feathered
// wildflower meadows so patch edges hug the underlying grass cleanly).
fn flower_canopy_lift_m(archetype: u32, style: u32, season_height: f32) -> f32 {
    let h = clamp(season_height, 0.25, 1.0);
    if (is_lavender_style(style)) {
        return mix(0.22, 0.34, h);
    }
    if (style == 33u || style == 34u) {
        return mix(0.24, 0.38, h);
    }
    if (style == 16u || style == 17u || style == 18u) {
        return mix(0.22, 0.36, h);
    }
    if (style == 3u) {
        let phase = fract(g.surface.x);
        let kochia = phase >= 0.48 && phase <= 0.88;
        return select(mix(0.18, 0.24, h), mix(0.24, 0.36, h), kochia);
    }
    if (style == 31u || style == 32u) {
        return mix(0.18, 0.22, h);
    }
    if (archetype == 6u) {
        return mix(0.10, 0.18, h);
    }
    if (archetype == 5u) {
        return mix(0.20, 0.28, h);
    }
    return mix(0.20, 0.30, h);
}

// Slender grounded leafy stem & basal foliage emerging from the canopy carpet
// at LOD 0 (primitive 0). Tapered 6-blade star cross-section avoids bulky boxes.
fn flower_stem_rosette_vertex(
    vertex: u32,
    center: vec3<f32>,
    half_extent: vec3<f32>,
    family: u32,
) -> BoxVertex {
    let ring = array<vec2<f32>, 6>(
        vec2<f32>(1.0, 0.0), vec2<f32>(0.5, 0.8660254),
        vec2<f32>(-0.5, 0.8660254), vec2<f32>(-1.0, 0.0),
        vec2<f32>(-0.5, -0.8660254), vec2<f32>(0.5, -0.8660254),
    );
    let sector = vertex / 4u;
    let corner = vertex % 4u;
    let s_next = (sector + 1u) % 6u;
    let leaf_r = select(
        select(0.86, 1.04, family == 3u),
        0.72,
        family == 1u,
    );
    let y_mid = select(-0.28, -0.14, family == 1u || family == 3u);
    var p = vec3<f32>(ring[s_next].x * leaf_r, y_mid, ring[s_next].y * leaf_r);
    if (corner == 1u) { p = vec3<f32>(0.0, -1.0, 0.0); }
    if (corner == 2u) { p = vec3<f32>(ring[sector].x * leaf_r, y_mid, ring[sector].y * leaf_r); }
    if (corner == 3u) { p = vec3<f32>(0.0, 1.0, 0.0); }
    let n = normalize(vec3<f32>(p.x, max(p.y, -0.25) + 0.65, p.z));
    return BoxVertex(center + p * half_extent, n);
}

// Delicate sculpted blossom crown seated directly atop the LOD 0 stem tip
// (reuses the 24-vertex closed topology with slender, organic proportions).
fn flower_crown_vertex(
    vertex: u32,
    center: vec3<f32>,
    half_extent: vec3<f32>,
    family: u32,
) -> BoxVertex {
    let ring = array<vec2<f32>, 6>(
        vec2<f32>(1.0, 0.0), vec2<f32>(0.5, 0.8660254),
        vec2<f32>(-0.5, 0.8660254), vec2<f32>(-1.0, 0.0),
        vec2<f32>(-0.5, -0.8660254), vec2<f32>(0.5, -0.8660254),
    );
    let sector = vertex / 4u;
    let corner = vertex % 4u;
    let s_next = (sector + 1u) % 6u;
    let wave_a = select(0.90, 1.10, (s_next & 1u) == 0u);
    let wave_b = select(0.90, 1.10, (sector & 1u) == 0u);

    // Default (family 0): upright flared tulip / poppy / ranunculus goblet.
    var y_bot = -1.0;
    var y_mid = 0.56;
    var y_top = 0.82;
    var r_mid = 1.08;
    if (family == 1u) {
        // Slender tapered Provençal lavender blossom spike rising from hedge crown.
        y_bot = -1.0;
        y_mid = -0.18;
        y_top = 1.38;
        r_mid = 0.84;
    } else if (family == 2u) {
        // Tall tapered vertical Lupin / Bluebonnet spire.
        y_bot = -1.0;
        y_mid = -0.24;
        y_top = 1.48;
        r_mid = 0.92;
    } else if (family == 3u) {
        // Delicate open starry floret tuft (Nemophila / Shibazakura / Canola / Sunflower).
        y_bot = -0.82;
        y_mid = 0.24;
        y_top = 0.72;
        r_mid = 1.18;
    }
    var p = vec3<f32>(ring[s_next].x * r_mid * wave_a, y_mid, ring[s_next].y * r_mid * wave_a);
    if (corner == 1u) { p = vec3<f32>(0.0, y_bot, 0.0); }
    if (corner == 2u) { p = vec3<f32>(ring[sector].x * r_mid * wave_b, y_mid, ring[sector].y * r_mid * wave_b); }
    if (corner == 3u) { p = vec3<f32>(0.0, y_top, 0.0); }
    let up_soft = select(0.62, 0.96, family == 3u);
    let n = normalize(vec3<f32>(p.x / max(r_mid, 0.5), max(p.y, -0.25) + up_soft, p.z / max(r_mid, 0.5)));
    return BoxVertex(center + p * half_extent, n);
}

// Clipped tea foliage has a broad picking surface and rounded shoulders.
// Keep the closed twelve-triangle topology used by the other crop masses.
fn tea_hedge_vertex(vertex: u32, center: vec3<f32>, half_extent: vec3<f32>) -> BoxVertex {
    var shape = box_vertex(vertex, vec3<f32>(0.0), vec3<f32>(1.0));
    let top = shape.position.y > 0.0;
    shape.position.z *= select(1.0, 0.80, top);
    if (top) {
        shape.normal = normalize(vec3<f32>(shape.normal.x * 0.25, 1.0, shape.position.z * 0.50));
    } else {
        shape.normal = normalize(shape.normal + vec3<f32>(0.0, 0.25, 0.0));
    }
    shape.position = center + shape.position * half_extent;
    return shape;
}

// One closed cuboid: six independently shaded faces, two triangles per face.
// The static index buffer emits each face as 0,1,2,0,2,3. `face_corner` is CCW
// in the local (u,v) frame; every face frame below satisfies
// cross(u, v) == outward normal, so ordinary backface culling works.
fn box_vertex(vertex: u32, center: vec3<f32>, half_extent: vec3<f32>) -> BoxVertex {
    let face = vertex / 4u;
    let corner = face_corner(vertex);
    let u = corner.x;
    let v = corner.y * 2.0 - 1.0;
    var normal = vec3<f32>(1.0, 0.0, 0.0);
    var axis_u = vec3<f32>(0.0, 1.0, 0.0);
    var axis_v = vec3<f32>(0.0, 0.0, 1.0);
    var extent_u = half_extent.y;
    var extent_v = half_extent.z;
    var normal_extent = half_extent.x;
    switch face {
        case 1u: {
            normal = vec3<f32>(-1.0, 0.0, 0.0);
            axis_v = vec3<f32>(0.0, 0.0, -1.0);
        }
        case 2u: {
            normal = vec3<f32>(0.0, 1.0, 0.0);
            axis_u = vec3<f32>(0.0, 0.0, 1.0);
            axis_v = vec3<f32>(1.0, 0.0, 0.0);
            extent_u = half_extent.z;
            extent_v = half_extent.x;
            normal_extent = half_extent.y;
        }
        case 3u: {
            normal = vec3<f32>(0.0, -1.0, 0.0);
            axis_u = vec3<f32>(0.0, 0.0, 1.0);
            axis_v = vec3<f32>(-1.0, 0.0, 0.0);
            extent_u = half_extent.z;
            extent_v = half_extent.x;
            normal_extent = half_extent.y;
        }
        case 4u: {
            normal = vec3<f32>(0.0, 0.0, 1.0);
            axis_u = vec3<f32>(1.0, 0.0, 0.0);
            axis_v = vec3<f32>(0.0, 1.0, 0.0);
            extent_u = half_extent.x;
            extent_v = half_extent.y;
            normal_extent = half_extent.z;
        }
        case 5u: {
            normal = vec3<f32>(0.0, 0.0, -1.0);
            axis_u = vec3<f32>(1.0, 0.0, 0.0);
            axis_v = vec3<f32>(0.0, -1.0, 0.0);
            extent_u = half_extent.x;
            extent_v = half_extent.y;
            normal_extent = half_extent.z;
        }
        default: {}
    }
    return BoxVertex(
        center + normal * normal_extent + axis_u * u * extent_u + axis_v * v * extent_v,
        normal,
    );
}

// Rainbow-stripe curated flower destinations cycle through 6 distinct hues;
// single-crop and tonal destinations use 3 harmonised hues.
fn curated_band_count(style: u32) -> u32 {
    switch style {
        case 1u, 2u, 5u, 6u, 9u, 10u, 11u, 12u, 13u, 14u, 15u: { return 6u; }
        default: { return 3u; }
    }
}

// Mirrors flower_destinations::FLOWER_DESTINATIONS with 6-band rainbow palettes,
// dual-season Hitachi Seaside Park (Spring Nemophila / Summer-Autumn Kochia),
// and iconic destinations 31u..=35u.
fn curated_flower_color(style: u32, variant: u32) -> vec3<f32> {
    var a = vec3<f32>(0.88, 0.16, 0.28);
    var b = vec3<f32>(0.96, 0.76, 0.16);
    var c = vec3<f32>(0.48, 0.20, 0.70);
    var d = a;
    var e = b;
    var f_col = c;
    switch style {
        // 1u: Farm Tomita (Irodori rainbow hillside)
        case 1u: {
            a = vec3<f32>(0.392, 0.176, 0.608); // deep lavender
            b = vec3<f32>(0.961, 0.804, 0.176); // golden marigold
            c = vec3<f32>(0.882, 0.275, 0.451); // rose poppy
            d = vec3<f32>(0.957, 0.478, 0.125); // California poppy orange
            e = vec3<f32>(0.961, 0.941, 0.898); // baby's-breath ivory
            f_col = vec3<f32>(0.835, 0.157, 0.286); // crimson salvia
        }
        // 2u: Shikisai no Oka, Biei (rolling rainbow ribbons)
        case 2u: {
            a = vec3<f32>(0.933, 0.204, 0.345); // scarlet crimson
            b = vec3<f32>(0.973, 0.824, 0.176); // radiant yellow
            c = vec3<f32>(0.455, 0.255, 0.706); // lavender violet
            d = vec3<f32>(0.965, 0.502, 0.141); // bright marigold orange
            e = vec3<f32>(0.910, 0.345, 0.635); // vivid cosmos pink
            f_col = vec3<f32>(0.957, 0.937, 0.882); // clean cream white
        }
        // 3u: Hitachi Seaside Park (Spring Nemophila -> Summer lime -> Autumn crimson Kochia)
        case 3u: {
            let phase = fract(g.surface.x);
            if (phase >= 0.65 && phase <= 0.88) {
                a = vec3<f32>(0.84, 0.14, 0.18);
                b = vec3<f32>(0.92, 0.24, 0.22);
                c = vec3<f32>(0.74, 0.12, 0.24);
            } else if (phase > 0.45 && phase < 0.65) {
                a = vec3<f32>(0.42, 0.72, 0.20);
                b = vec3<f32>(0.52, 0.80, 0.24);
                c = vec3<f32>(0.34, 0.64, 0.18);
            } else {
                a = vec3<f32>(0.28, 0.56, 0.94);
                b = vec3<f32>(0.40, 0.68, 0.96);
                c = vec3<f32>(0.58, 0.78, 0.98);
            }
            d = a; e = b; f_col = c;
        }
        case 4u: { a=vec3<f32>(0.439,0.243,0.667); b=vec3<f32>(0.804,0.608,0.882); c=vec3<f32>(0.961,0.863,0.949); d=a; e=b; f_col=c; }
        // 5u: Keukenhof (6-band Dutch bulb tapestry)
        case 5u: {
            a = vec3<f32>(0.902, 0.137, 0.314); // crimson tulip
            b = vec3<f32>(0.973, 0.780, 0.118); // golden daffodil
            c = vec3<f32>(0.518, 0.216, 0.706); // imperial purple
            d = vec3<f32>(0.965, 0.455, 0.110); // Dutch orange
            e = vec3<f32>(0.945, 0.478, 0.667); // flamingo pink
            f_col = vec3<f32>(0.965, 0.949, 0.922); // ivory white
        }
        // 6u: Bollenstreek / Lisse (6-band commercial tulip stripes)
        case 6u: {
            a = vec3<f32>(0.882, 0.137, 0.275); // vivid scarlet
            b = vec3<f32>(0.980, 0.804, 0.137); // sunshine yellow
            c = vec3<f32>(0.471, 0.176, 0.686); // hyacinth purple
            d = vec3<f32>(0.918, 0.255, 0.565); // hot magenta pink
            e = vec3<f32>(0.965, 0.440, 0.098); // flame orange
            f_col = vec3<f32>(0.960, 0.945, 0.918); // crisp white
        }
        case 7u: { a=vec3<f32>(0.361,0.188,0.569); b=vec3<f32>(0.494,0.294,0.686); c=vec3<f32>(0.725,0.529,0.804); d=a; e=b; f_col=c; }
        case 8u: { a=vec3<f32>(0.337,0.176,0.529); b=vec3<f32>(0.478,0.290,0.647); c=vec3<f32>(0.698,0.518,0.765); d=a; e=b; f_col=c; }
        // 9u: Carlsbad Ranch (Tecolote Giant Ranunculus rainbow bands)
        case 9u: {
            a = vec3<f32>(0.882, 0.145, 0.245); // ruby red
            b = vec3<f32>(0.957, 0.525, 0.118); // tangerine orange
            c = vec3<f32>(0.976, 0.843, 0.176); // bright gold
            d = vec3<f32>(0.910, 0.220, 0.518); // hot magenta rose
            e = vec3<f32>(0.965, 0.608, 0.686); // soft pastel pink
            f_col = vec3<f32>(0.969, 0.945, 0.898); // pure cream white
        }
        // 10u: Skagit Valley (6-band tulip ribbons)
        case 10u: {
            a = vec3<f32>(0.878, 0.137, 0.255); // tulip crimson
            b = vec3<f32>(0.961, 0.780, 0.098); // daffodil gold
            c = vec3<f32>(0.529, 0.165, 0.686); // royal violet
            d = vec3<f32>(0.953, 0.447, 0.106); // sunset orange
            e = vec3<f32>(0.925, 0.365, 0.596); // rose pink
            f_col = vec3<f32>(0.961, 0.949, 0.925); // snowy white
        }
        // 11u: Wooden Shoe Tulip Farm (6-band Oregon tulip stripes)
        case 11u: {
            a = vec3<f32>(0.882, 0.149, 0.275); // scarlet
            b = vec3<f32>(0.980, 0.804, 0.118); // bright yellow
            c = vec3<f32>(0.455, 0.196, 0.706); // deep purple
            d = vec3<f32>(0.961, 0.455, 0.114); // flame orange
            e = vec3<f32>(0.933, 0.408, 0.620); // rose pink
            f_col = vec3<f32>(0.961, 0.945, 0.914); // ivory white
        }
        // 12u: Srinagar Tulip Garden (6-band Himalayan terraces)
        case 12u: {
            a = vec3<f32>(0.882, 0.137, 0.282); // crimson
            b = vec3<f32>(0.961, 0.755, 0.125); // saffron gold
            c = vec3<f32>(0.522, 0.188, 0.698); // royal purple
            d = vec3<f32>(0.957, 0.486, 0.145); // apricot orange
            e = vec3<f32>(0.937, 0.435, 0.635); // Kashmir rose
            f_col = vec3<f32>(0.965, 0.949, 0.925); // pure white
        }
        // 13u: Dubai Miracle Garden (6-band floral parade)
        case 13u: {
            a = vec3<f32>(0.922, 0.176, 0.373); // magenta rose
            b = vec3<f32>(0.980, 0.725, 0.137); // golden marigold
            c = vec3<f32>(0.557, 0.216, 0.725); // petunia violet
            d = vec3<f32>(0.965, 0.455, 0.145); // coral orange
            e = vec3<f32>(0.949, 0.541, 0.745); // pastel pink
            f_col = vec3<f32>(0.973, 0.957, 0.945); // crisp white
        }
        // 14u: Butchart Gardens (6-band sunken garden palette)
        case 14u: {
            a = vec3<f32>(0.882, 0.216, 0.412); // rose crimson
            b = vec3<f32>(0.949, 0.745, 0.216); // buttercup gold
            c = vec3<f32>(0.431, 0.282, 0.686); // delphinium violet
            d = vec3<f32>(0.953, 0.549, 0.243); // peach apricot
            e = vec3<f32>(0.855, 0.525, 0.784); // soft lilac pink
            f_col = vec3<f32>(0.961, 0.949, 0.925); // pure white
        }
        // 15u: Tesselaar Tulip Farm (6-band Dandenong stripes)
        case 15u: {
            a = vec3<f32>(0.886, 0.149, 0.282); // crimson red
            b = vec3<f32>(0.961, 0.773, 0.137); // golden yellow
            c = vec3<f32>(0.463, 0.204, 0.706); // imperial purple
            d = vec3<f32>(0.961, 0.463, 0.118); // bright orange
            e = vec3<f32>(0.925, 0.345, 0.608); // magenta pink
            f_col = vec3<f32>(0.961, 0.945, 0.914); // cream white
        }
        case 16u: { a=vec3<f32>(0.965,0.804,0.094); b=vec3<f32>(0.922,0.698,0.071); c=vec3<f32>(1.000,0.882,0.243); d=a; e=b; f_col=c; }
        case 17u: { a=vec3<f32>(0.965,0.812,0.098); b=vec3<f32>(0.910,0.690,0.063); c=vec3<f32>(1.000,0.894,0.275); d=a; e=b; f_col=c; }
        case 18u: { a=vec3<f32>(0.969,0.812,0.102); b=vec3<f32>(0.922,0.710,0.078); c=vec3<f32>(1.000,0.898,0.294); d=a; e=b; f_col=c; }
        case 19u: { a=vec3<f32>(0.784,0.157,0.275); b=vec3<f32>(0.922,0.765,0.165); c=vec3<f32>(0.373,0.353,0.725); d=a; e=b; f_col=c; }
        case 20u: { a=vec3<f32>(0.933,0.439,0.094); b=vec3<f32>(0.957,0.745,0.137); c=vec3<f32>(0.902,0.275,0.282); d=a; e=b; f_col=c; }
        case 21u: { a=vec3<f32>(0.933,0.408,0.098); b=vec3<f32>(0.961,0.753,0.157); c=vec3<f32>(0.878,0.275,0.322); d=a; e=b; f_col=c; }
        case 22u: { a=vec3<f32>(0.361,0.361,0.784); b=vec3<f32>(0.878,0.314,0.529); c=vec3<f32>(0.957,0.745,0.188); d=a; e=b; f_col=c; }
        case 23u: { a=vec3<f32>(0.463,0.298,0.745); b=vec3<f32>(0.886,0.314,0.557); c=vec3<f32>(0.961,0.769,0.216); d=a; e=b; f_col=c; }
        case 24u: { a=vec3<f32>(0.949,0.400,0.055); b=vec3<f32>(0.969,0.616,0.094); c=vec3<f32>(0.933,0.776,0.216); d=a; e=b; f_col=c; }
        case 25u: { a=vec3<f32>(0.933,0.439,0.071); b=vec3<f32>(0.965,0.773,0.137); c=vec3<f32>(0.439,0.298,0.737); d=a; e=b; f_col=c; }
        case 26u: { a=vec3<f32>(0.933,0.373,0.086); b=vec3<f32>(0.961,0.745,0.165); c=vec3<f32>(0.714,0.282,0.659); d=a; e=b; f_col=c; }
        case 27u: { a=vec3<f32>(0.188,0.298,0.690); b=vec3<f32>(0.345,0.439,0.804); c=vec3<f32>(0.933,0.902,0.863); d=a; e=b; f_col=c; }
        case 28u: { a=vec3<f32>(0.400,0.251,0.706); b=vec3<f32>(0.824,0.412,0.686); c=vec3<f32>(0.922,0.745,0.863); d=a; e=b; f_col=c; }
        case 29u: { a=vec3<f32>(0.824,0.294,0.510); b=vec3<f32>(0.922,0.765,0.212); c=vec3<f32>(0.361,0.384,0.765); d=a; e=b; f_col=c; }
        case 30u: { a=vec3<f32>(0.804,0.243,0.529); b=vec3<f32>(0.933,0.412,0.682); c=vec3<f32>(0.949,0.745,0.216); d=a; e=b; f_col=c; }
        // 31u: Fuji Shibazakura Motosuko
        case 31u: { a=vec3<f32>(0.88,0.16,0.48); b=vec3<f32>(0.95,0.48,0.68); c=vec3<f32>(0.96,0.94,0.95); d=a; e=b; f_col=c; }
        // 32u: Hitsujiyama Shibazakura
        case 32u: { a=vec3<f32>(0.90,0.22,0.56); b=vec3<f32>(0.76,0.48,0.86); c=vec3<f32>(0.95,0.93,0.96); d=a; e=b; f_col=c; }
        // 33u: Andalusia Sunflowers
        case 33u: { a=vec3<f32>(0.98,0.78,0.08); b=vec3<f32>(0.94,0.64,0.06); c=vec3<f32>(1.00,0.86,0.18); d=a; e=b; f_col=c; }
        // 34u: Val d'Orcia Sunflowers
        case 34u: { a=vec3<f32>(0.97,0.75,0.07); b=vec3<f32>(0.90,0.58,0.08); c=vec3<f32>(0.99,0.85,0.18); d=a; e=b; f_col=c; }
        // 35u: Hallerbos Bluebells
        case 35u: { a=vec3<f32>(0.28,0.30,0.86); b=vec3<f32>(0.40,0.38,0.92); c=vec3<f32>(0.52,0.34,0.84); d=a; e=b; f_col=c; }
        default: {}
    }
    switch variant % 6u {
        case 0u: { return a; }
        case 1u: { return b; }
        case 2u: { return c; }
        case 3u: { return d; }
        case 4u: { return e; }
        default: { return f_col; }
    }
}

// Mirrors palette::field::FLOWER and flora::generic_flower_palette_linear.
// The third band is the exact midpoint of the two authored colors.
fn generic_flower_color(palette: u32, variant: u32) -> vec3<f32> {
    var a = vec3<f32>(0.796078, 0.227451, 0.254902);
    var b = vec3<f32>(0.925490, 0.690196, 0.211765);
    var c = vec3<f32>(0.860784, 0.458824, 0.233333);
    switch palette & 3u {
        case 1u: {
            a = vec3<f32>(0.592157, 0.325490, 0.682353);
            b = vec3<f32>(0.909804, 0.670588, 0.752941);
            c = vec3<f32>(0.750980, 0.498039, 0.717647);
        }
        case 2u: {
            a = vec3<f32>(0.905882, 0.760784, 0.243137);
            b = vec3<f32>(0.898039, 0.913725, 0.862745);
            c = vec3<f32>(0.901961, 0.837255, 0.552941);
        }
        case 3u: {
            a = vec3<f32>(0.847059, 0.333333, 0.188235);
            b = vec3<f32>(0.466667, 0.356863, 0.686275);
            c = vec3<f32>(0.656863, 0.345098, 0.437255);
        }
        default: {}
    }
    return select(select(b, c, variant == 2u), a, variant == 0u);
}

fn flower_head_color(
    f: FloraInstance,
    archetype: u32,
    band_phase: f32,
    gx: u32,
    gz: u32,
    layer: u32,
) -> vec3<f32> {
    let curated_style = (f.state.x >> 16u) & 0xffu;
    let band_count = select(3u, curated_band_count(curated_style), curated_style != 0u);
    var variant = 0u;
    if (archetype == 4u) {
        variant = min(u32(floor(fract(band_phase) * f32(band_count))), band_count - 1u);
    } else if (archetype == 5u) {
        variant = candidate_hash(f, gx, gz, layer, 0x70616c65u) % band_count;
    } else {
        // A whole irregular cluster shares a restrained color identity.
        variant = candidate_hash(f, gx >> 3u, gz >> 3u, 0u, 0x636c7573u) % band_count;
    }
    if (curated_style != 0u) {
        return curated_flower_color(curated_style, variant);
    }
    let palette = (f.state.w >> 16u) & 0xffu;
    var color = generic_flower_color(palette, variant);
    if (archetype == 6u) {
        // Natural flowers stay quieter than commercial strips and formal beds.
        color = mix(color, vec3<f32>(0.76, 0.70, 0.48), 0.24);
    }
    return color;
}

struct FloraSeasonState {
    height: f32,
    density: f32,
    bloom: f32,
    maturity: f32,
    senescence: f32,
    stubble: f32,
    dormancy: f32,
};

fn cyclic_window(phase_in: f32, start_in: f32, end_in: f32, feather: f32) -> f32 {
    let phase = fract(phase_in);
    let start = fract(start_in);
    let end = fract(end_in);
    if (start <= end) {
        return smoothstep(start - feather, start + feather, phase)
            * (1.0 - smoothstep(end - feather, end + feather, phase));
    }
    return clamp(
        smoothstep(start - feather, start + feather, phase)
            + (1.0 - smoothstep(end - feather, end + feather, phase)),
        0.0,
        1.0,
    );
}

fn calendar_offset(calendar: u32, encoded: u32) -> f32 {
    var maximum = 0.055;
    switch calendar {
        case 1u: { maximum = 0.035; }
        case 2u: { maximum = 0.045; }
        case 3u: { maximum = 0.035; }
        case 4u: { maximum = 0.025; }
        case 5u: { maximum = 0.045; }
        case 6u: { maximum = 0.045; }
        case 7u: { maximum = 0.5; }
        default: {}
    }
    return (f32(encoded) * (2.0 / 255.0) - 1.0) * maximum;
}

// Mirrors vearth_gen::flora_season_state. Temperate/perennial calendars use
// the already hemisphere-correct local phase. Monsoonal and tropical fields
// use the astronomical clock plus observed moisture, avoiding a latitude-only
// six-month inversion.
fn flora_season_state(calendar: u32, encoded_offset: u32) -> FloraSeasonState {
    let offset = calendar_offset(calendar, encoded_offset);
    let local = fract(g.surface.x + offset + 1.0);
    let astronomical = fract(g.weather6.w + offset + 1.0);
    // Wet-hour frequency is not soil moisture. Humid growing regions retain
    // plant water between rain events; explicit drought still dries them.
    let humid_water = smoothstep(0.42, 0.78, g.weather0.y) * (1.0 - g.weather4.x);
    let wet = clamp(max(max(g.weather1.x, g.weather6.y), humid_water), 0.0, 1.0);
    var emergence = 0.0;
    var vegetative = 0.0;
    var bloom = 0.0;
    var maturity = 0.0;
    var senescence = 0.0;
    var stubble = 0.0;
    var dormancy = 0.0;
    switch calendar {
        case 1u: { // cool short season
            emergence = cyclic_window(local, 0.20, 0.34, 0.035);
            vegetative = cyclic_window(local, 0.27, 0.56, 0.040);
            bloom = cyclic_window(local, 0.40, 0.56, 0.035);
            maturity = cyclic_window(local, 0.50, 0.67, 0.035);
            senescence = cyclic_window(local, 0.63, 0.77, 0.035);
            stubble = cyclic_window(local, 0.72, 0.93, 0.035);
            dormancy = cyclic_window(local, 0.86, 0.23, 0.040);
        }
        case 2u: { // Mediterranean winter crop
            emergence = cyclic_window(local, 0.68, 0.84, 0.040);
            vegetative = cyclic_window(local, 0.76, 0.30, 0.055);
            bloom = cyclic_window(local, 0.12, 0.31, 0.040);
            maturity = cyclic_window(local, 0.25, 0.44, 0.040);
            senescence = cyclic_window(local, 0.40, 0.57, 0.040);
            stubble = cyclic_window(local, 0.52, 0.72, 0.040);
            dormancy = cyclic_window(local, 0.58, 0.76, 0.045);
        }
        case 3u: { // monsoonal wet-season crop
            let wet_growth = smoothstep(0.22, 0.62, wet);
            let wet_bloom = smoothstep(0.34, 0.72, wet);
            let drying = 1.0 - smoothstep(0.16, 0.46, wet);
            emergence = wet_growth * cyclic_window(astronomical, 0.02, 0.26, 0.08);
            vegetative = wet_growth;
            bloom = wet_bloom * cyclic_window(astronomical, 0.16, 0.48, 0.10);
            maturity = wet_growth * cyclic_window(astronomical, 0.38, 0.72, 0.08);
            senescence = drying;
            stubble = drying * cyclic_window(astronomical, 0.58, 0.96, 0.08);
            dormancy = drying;
        }
        case 4u: { // tropical multi-cycle
            let cycle = fract(astronomical * 2.0);
            let moisture_gate = smoothstep(0.12, 0.48, wet);
            emergence = cyclic_window(cycle, 0.00, 0.20, 0.06) * moisture_gate;
            vegetative = cyclic_window(cycle, 0.10, 0.62, 0.07) * moisture_gate;
            bloom = cyclic_window(cycle, 0.32, 0.56, 0.055) * moisture_gate;
            maturity = cyclic_window(cycle, 0.50, 0.76, 0.055) * moisture_gate;
            senescence = cyclic_window(cycle, 0.72, 0.92, 0.055);
            stubble = cyclic_window(cycle, 0.86, 0.08, 0.055);
            dormancy = (1.0 - moisture_gate) * 0.80;
        }
        case 5u: { // perennial orchard
            emergence = cyclic_window(local, 0.10, 0.24, 0.035);
            vegetative = cyclic_window(local, 0.18, 0.72, 0.055);
            bloom = cyclic_window(local, 0.12, 0.29, 0.035);
            maturity = cyclic_window(local, 0.42, 0.70, 0.055);
            senescence = cyclic_window(local, 0.66, 0.86, 0.045);
            dormancy = cyclic_window(local, 0.84, 0.18, 0.050);
        }
        case 6u: { // perennial vineyard
            emergence = cyclic_window(local, 0.16, 0.30, 0.035);
            vegetative = cyclic_window(local, 0.23, 0.75, 0.055);
            bloom = cyclic_window(local, 0.34, 0.50, 0.040);
            maturity = cyclic_window(local, 0.52, 0.72, 0.050);
            senescence = cyclic_window(local, 0.68, 0.88, 0.045);
            dormancy = cyclic_window(local, 0.86, 0.20, 0.050);
        }
        default: { // temperate summer and curated bloom
            emergence = cyclic_window(local, 0.10, 0.28, 0.045);
            vegetative = cyclic_window(local, 0.18, 0.58, 0.055);
            bloom = cyclic_window(local, 0.30, 0.54, 0.045);
            maturity = cyclic_window(local, 0.48, 0.70, 0.045);
            senescence = cyclic_window(local, 0.65, 0.84, 0.045);
            stubble = cyclic_window(local, 0.78, 0.96, 0.035);
            dormancy = cyclic_window(local, 0.90, 0.14, 0.045);
        }
    }
    let live = clamp(emergence * 0.35 + max(vegetative, maturity) + bloom * 0.18, 0.0, 1.0);
    let drought = clamp(g.weather4.x, 0.0, 1.0);
    let snow = clamp(g.weather1.y, 0.0, 1.0);
    // Lifecycle, not the current hourly temperature, owns planted structure.
    // Emergence is dense and short; senescence keeps stalks; harvest keeps
    // stubble. Frost and snow remain transient appearance inputs.
    let emerging_structure = smoothstep(0.04, 0.22, emergence);
    let standing_structure = max(
        max(max(emerging_structure, vegetative), max(bloom, maturity)),
        max(senescence, stubble),
    );
    let structural_height = max(max(live, senescence * 0.82), stubble * 0.15);
    return FloraSeasonState(
        (0.08 + structural_height * 0.92) * (1.0 - drought * 0.45) * (1.0 - snow * 0.75),
        (0.08 + standing_structure * 0.92) * (1.0 - drought * 0.70),
        bloom * (1.0 - drought * 0.85) * (1.0 - snow),
        maturity * (1.0 - snow * 0.88),
        max(senescence, drought * 0.72),
        stubble,
        max(dormancy, snow),
    );
}

// Row colors from palette::field::CROP. They are carried by the same palette
// byte as the terrain treatment, so generic crop crowns cannot select an
// unrelated shader-only family.
fn crop_field_color(palette: u32) -> vec3<f32> {
    var color = vec3<f32>(0.423529, 0.501961, 0.298039);
    switch palette & 3u {
        case 1u: { color = vec3<f32>(0.568627, 0.564706, 0.360784); }
        case 2u: { color = vec3<f32>(0.337255, 0.454902, 0.329412); }
        case 3u: { color = vec3<f32>(0.454902, 0.533333, 0.364706); }
        default: {}
    }
    return color;
}

fn archetype_color(
    f: FloraInstance,
    archetype: u32,
    head: bool,
    shade: f32,
    season: FloraSeasonState,
    band_phase: f32,
    gx: u32,
    gz: u32,
    layer: u32,
) -> vec3<f32> {
    var stem = vec3<f32>(0.27, 0.39, 0.23);
    var crown = vec3<f32>(0.49, 0.57, 0.34);
    let palette = (f.state.w >> 16u) & 0xffu;
    let field_crop = crop_field_color(palette);
    switch archetype {
        case 0u: { crown = mix(field_crop, vec3<f32>(0.69, 0.60, 0.36), 0.22); } // cereal
        case 1u: { crown = mix(field_crop, vec3<f32>(0.35, 0.50, 0.27), 0.18); }
        case 2u: {
            stem = vec3<f32>(0.24, 0.36, 0.22);
            crown = mix(field_crop, vec3<f32>(0.53, 0.48, 0.29), 0.20);
        }
        case 3u: { crown = mix(field_crop, vec3<f32>(0.38, 0.55, 0.30), 0.16); }
        case 4u: {
            let curated_style = (f.state.x >> 16u) & 0xffu;
            stem = select(vec3<f32>(0.23, 0.38, 0.22), vec3<f32>(0.42, 0.47, 0.37), is_lavender_style(curated_style));
        }
        case 5u: { stem = vec3<f32>(0.22, 0.36, 0.22); }
        case 6u: { stem = vec3<f32>(0.27, 0.37, 0.24); }
        case 7u: { stem = vec3<f32>(0.40, 0.33, 0.25); crown = vec3<f32>(0.34, 0.46, 0.28); }
        default: { stem = vec3<f32>(0.44, 0.34, 0.23); crown = vec3<f32>(0.30, 0.42, 0.26); }
    }
    if (head && archetype >= 4u && archetype <= 6u) {
        crown = flower_head_color(f, archetype, band_phase, gx, gz, layer);
    }
    stem = mix(stem, vec3<f32>(0.49, 0.48, 0.29), season.senescence * 0.62);
    crown = mix(crown, vec3<f32>(0.70, 0.60, 0.35), season.maturity * 0.46);
    crown = mix(crown, vec3<f32>(0.57, 0.40, 0.25), season.senescence * 0.78);
    if (archetype == 7u && head) {
        crown = mix(crown, vec3<f32>(0.94, 0.75, 0.80), season.bloom * 0.88);
        crown = mix(crown, vec3<f32>(0.67, 0.34, 0.21), season.senescence * 0.82);
    } else if (archetype == 8u && head) {
        crown = mix(crown, vec3<f32>(0.59, 0.32, 0.23), season.senescence * 0.76);
    }
    var color = select(stem, crown, head);
    color = mix(color, vec3<f32>(0.51, 0.44, 0.30), season.stubble * 0.72);
    color = mix(color, vec3<f32>(0.39, 0.33, 0.24), season.dormancy * 0.58);
    if (archetype <= 3u && palette >= 16u) {
        let treatment = crop_treatment(palette);
        color = mix(treatment.green, treatment.mature, season.maturity);
        color = mix(color, mix(treatment.mature, treatment.soil, 0.45), season.senescence * 0.72);
        color = mix(color, treatment.soil * 1.08, max(season.stubble * 0.78, season.dormancy * 0.92));
    }
    if (head && archetype >= 4u && archetype <= 6u) {
        return natural_petal_linear(color, shade);
    }
    return decode_flora_srgb(color, shade);
}

// These palettes, including the authored flower tables, are display sRGB.
// Decode once before the shared linear lighting, as terrain vertices do.
// Ian Taylor's cubic avoids three powers per procedural vertex:
// https://chilliant.blogspot.com/2012/08/srgb-approximations-for-hlsl.html
fn decode_flora_srgb(color: vec3<f32>, shade: f32) -> vec3<f32> {
    let srgb = clamp(color * mix(0.94, 1.06, shade), vec3<f32>(0.0), vec3<f32>(1.0));
    let decode_coefficients = vec3<f32>(0.305306011, 0.682171111, 0.012522878);
    return srgb * (srgb * (srgb * decode_coefficients.x
        + vec3<f32>(decode_coefficients.y)) + vec3<f32>(decode_coefficients.z));
}

// Calibrates authored sRGB floral pigments into natural sun-calibrated linear
// botanical reflectance so flower beds read as rich living petals, never neon.
fn natural_petal_linear(srgb: vec3<f32>, shade: f32) -> vec3<f32> {
    let raw = decode_flora_srgb(srgb, shade);
    let luma = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let desat = mix(vec3<f32>(luma), raw, 0.88);
    return desat / (vec3<f32>(1.0) + desat * 0.72);
}

fn absent_flora(terrain_fade: f32, plant_fade: f32, archetype: u32) -> FloraOut {
    var out: FloraOut;
    // All vertices of the rejected primitive share this finite position,
    // outside WebGPU's zero-to-one clip-depth interval.
    out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    out.color = vec3<f32>(0.0);
    out.normal = vec3<f32>(0.0, 1.0, 0.0);
    out.world_pos = vec3<f32>(0.0);
    out.terrain_fade = terrain_fade;
    out.plant_fade = plant_fade;
    out.archetype = archetype;
    out.field_uv = vec2<f32>(0.0);
    out.field_instance = 0u;
    out.trellis_uv = vec2<f32>(0.0);
    out.card_uv = vec2<f32>(0.0);
    out.card_meta = vec2<f32>(0.0);
    return out;
}

@vertex
fn vs_flora(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> FloraOut {
    let f = flora[instance_index];
    let packed = f.state.x;
    let archetype = packed & 0xffu;
    let phenology = (packed >> 8u) & 0xffu;
    let calendar = (packed >> 24u) & 0xffu;
    let lod = f.state.y;
    let compound_middle = archetype >= 7u && lod == 1u;
    let vertices_per_glyph = select(24u, 48u, lod == 0u || compound_middle);
    let glyph = vertex_index / vertices_per_glyph;
    if (glyph >= f.state.z) {
        return absent_flora(f.params.z, f.params.w, archetype);
    }
    let primitive_vertex = vertex_index % vertices_per_glyph;
    let level = (f.state.w >> 8u) & 0xffu;
    let shift = min(select(0u, 19u - level, level < 19u), 7u);
    let edge = 16u << shift;
    let total = edge * edge;
    // Odd multiplication permutes every power-of-two lattice. A parent
    // therefore enumerates a deterministic subset of the exact candidates
    // enumerated by its children instead of reorganizing the field.
    let flat = (glyph * 40503u) % total;
    let layer = glyph / total;
    let lx = flat % edge;
    let lz = flat / edge;
    let gx = (f.identity.z << shift) * 16u + lx;
    // Cell j follows cube-face +v while ChunkFrame local +z is -v.
    let reference_cells = 1u << (level + shift);
    let gz = (reference_cells - (f.identity.w + 1u) * (1u << shift)) * 16u + lz;
    // Multiple dense strata occupy stable, distinct subslots instead of
    // overlapping the same two positions when commercial density increases.
    let subslot = layer & 3u;
    let layer_offset_x = select(-0.27, 0.27, (subslot & 1u) != 0u);
    let layer_offset_z = select(-0.27, 0.27, (subslot & 2u) != 0u);
    var fx = (f32(lx) + 0.5 + layer_offset_x) / f32(edge);
    var fz = (f32(lz) + 0.5 + layer_offset_z) / f32(edge);
    let sx = max(length(model_axis_x(f)), 0.001);
    let sy = max(length(model_axis_y(f)), 0.001);
    let sz = max(length(model_axis_z(f)), 0.001);
    let heading = f.params.x;
    // Surface-field north follows +v; ChunkFrame local +z follows -v.
    let row_axis = vec2<f32>(cos(heading), -sin(heading));
    let cross_axis = vec2<f32>(-row_axis.y, row_axis.x);
    var row_tangent = row_axis;
    let crop = archetype <= 3u;
    let flower = archetype >= 4u && archetype <= 6u;
    let flower_crop = archetype == 4u;
    let orchard = archetype == 7u;
    let vineyard = archetype == 8u;
    let managed = orchard || vineyard;
    let curated_style = (packed >> 16u) & 0xffu;
    let flower_fam = select(0u, flower_family(curated_style), flower);
    let flower_ocean = flower && is_blossom_ocean_style(curated_style);
    // Unified continuous 4x4 terrain-hugging botanical canopy carpet for
    // curated flower destinations and cultivated/ornamental beds across every
    // LOD. Generic uncurated alpine/pasture wildflower meadows
    // (`archetype == 6u && curated_style == 0u`) skip the coarse 5x5-heightfield
    // canopy slab (which slices through steep 32x32 hillsides in horizontal
    // Z-fighting stripes) and instead emerge cleanly as 3D LOD-0 wildflower
    // stalks alongside ground cover.
    let uncurated_wildflower = archetype == 6u && curated_style == 0u;
    let flower_canopy_surface = flower
        && !uncurated_wildflower
        && (lod >= 1u || glyph < (CROP_DISTANT_GRID_EDGE * CROP_DISTANT_GRID_EDGE));
    let canopy_surface = (crop && lod >= 2u) || flower_canopy_surface;
    if (uncurated_wildflower && (lod >= 1u || glyph < (CROP_DISTANT_GRID_EDGE * CROP_DISTANT_GRID_EDGE))) {
        var collapsed = absent_flora(f.params.z, f.params.w, archetype);
        collapsed.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return collapsed;
    }
    let canopy_columns = select(select(8u, CROP_DISTANT_GRID_EDGE, lod == 3u), CROP_DISTANT_GRID_EDGE, flower_canopy_surface);
    let canopy_rows = select(select(8u, CROP_DISTANT_GRID_EDGE, lod == 3u), CROP_DISTANT_GRID_EDGE, flower_canopy_surface);
    if (canopy_surface) {
        fx = (f32(glyph % canopy_columns) + 0.5) / f32(canopy_columns);
        fz = (f32(glyph / canopy_columns) + 0.5) / f32(canopy_rows);
    }
    var season = flora_season_state(calendar, phenology);
    if (flower && curated_style == 3u) {
        // Hitachi Seaside Park dual-season support: keep summer lime-green and
        // autumn crimson Kochia domes lush outside the spring Nemophila window.
        let kochia_w = cyclic_window(fract(g.surface.x), 0.46, 0.88, 0.045)
            * (1.0 - clamp(g.weather1.y, 0.0, 1.0));
        season.bloom = max(season.bloom, kochia_w);
        season.height = max(season.height, 0.12 + kochia_w * 0.86);
        season.density = max(season.density, 0.12 + kochia_w * 0.88);
        season.senescence *= (1.0 - kochia_w * 0.90);
        season.stubble *= (1.0 - kochia_w * 0.95);
        season.dormancy *= (1.0 - kochia_w * 0.95);
    }
    let palette = (f.state.w >> 16u) & 0xffu;
    let evergreen_hedge = crop && palette >= 16u && crop_treatment(palette).evergreen;
    // Annual crops (archetype <= 3u, excluding evergreen tea hedges) never render
    // as extruded Toblerone prisms or floating overview canopy slabs; smooth
    // farmland terrain shading and 3D standing wheat stalks own them cleanly.
    if (crop && !evergreen_hedge) {
        var collapsed = absent_flora(f.params.z, f.params.w, archetype);
        collapsed.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return collapsed;
    }
    if (evergreen_hedge) {
        // Repeated picking trims an evergreen tea hedge; it does not harvest
        // the woody plant to cereal stubble each winter.
        season = FloraSeasonState(
            0.94 * (1.0 - g.weather1.y * 0.45),
            1.0 - g.weather4.x * 0.40, 0.0, 0.0,
            g.weather4.x * 0.50, 0.0, g.weather1.y * 0.60,
        );
    }
    let cultivated_rows = crop || (flower_crop && !flower_ocean) || managed;
    let nominal_cell_m = 10007557.221 / exp2(f32(level));
    // Aggregate solids cover the same conceptual world-area density even
    // when the terrain cut supplies a coarser owner cell.
    let terrain_lod_scale =
        clamp(exp2(f32(19u - min(level, 19u)) * 0.5), 1.0, 4.0);
    let local_east_m = fx * nominal_cell_m;
    let local_north_m = -fz * nominal_cell_m;
    var flower_band_phase = 0.0;
    var flower_row_center_m = 0.0;
    var flower_row_spacing_m = 1.8;
    var managed_inside = true;
    var slot_gx = gx;
    var slot_gz = gz;
    if (cultivated_rows && !canopy_surface) {
        // Snap the canonical candidate to a gently perturbed field-wide row.
        // CPU-reduced origin phases retain the f64 surface equation without
        // performing multi-million-metre face-coordinate arithmetic in f32.
        var row_spacing_m = bitcast<f32>(f.crop_rows[0]);
        var row_origin_phase = bitcast<f32>(f.crop_rows[1]);
        let perturb_origin_phase = bitcast<f32>(f.crop_rows[2]);
        let along = local_east_m * cos(heading) + local_north_m * sin(heading);
        let across = -local_east_m * sin(heading) + local_north_m * cos(heading);
        var wobble_m = 0.0;
        var along_delta_m = 0.0;
        if (crop) {
            let bend_phase = (along / 48.0 + perturb_origin_phase) * 6.28318530718;
            let bend_m = select(0.16, 2.2, evergreen_hedge);
            wobble_m =
                sin(bend_phase) * bend_m;
            if (evergreen_hedge) {
                row_tangent = normalize(row_axis - cross_axis * cos(bend_phase) * bend_m * (6.28318530718 / 48.0));
            }
        } else if (flower_crop) {
            // Match the 1.8 m botanical hedge/bed pitch used by fs_flora while
            // preserving exact phase continuity across cell boundaries.
            row_spacing_m *= 0.5;
            row_origin_phase *= 2.0;
            let packed_band = f.crop_rows[2];
            let band_spacing_m = f32(packed_band & 0xffffu) * 0.01;
            let band_origin_phase = f32(packed_band >> 16u) / 65536.0;
            flower_band_phase = fract(across / max(band_spacing_m, 0.01) + band_origin_phase);
        } else {
            let packed_along = f.crop_rows[2];
            let along_spacing_m = f32(packed_along & 0xffffu) * 0.01;
            let along_origin_phase = f32(packed_along >> 16u) / 65536.0;
            let along_center_m = (
                floor(along / along_spacing_m + along_origin_phase)
                + 0.5 - along_origin_phase
            ) * along_spacing_m;
            along_delta_m = along_center_m - along;
        }
        let row_center_m = (
            floor((across - wobble_m) / row_spacing_m + row_origin_phase)
            + 0.5 - row_origin_phase
        ) * row_spacing_m + wobble_m;
        flower_row_center_m = row_center_m;
        flower_row_spacing_m = row_spacing_m;
        let flower_spread_m = select(row_spacing_m * 0.28, row_spacing_m * 0.16, is_lavender_style(curated_style));
        let spread_m = select(0.68, flower_spread_m, flower_crop);
        let within_row_m = select(
            (hash_unit(candidate_hash(f, gx, gz, layer, 0x726f776fu)) - 0.5) * spread_m,
            0.0,
            managed || evergreen_hedge,
        );
        let row_delta_m = clamp(
            row_center_m + within_row_m - across,
            -row_spacing_m * 0.50,
            row_spacing_m * 0.50,
        );
        let east_delta_m =
            cos(heading) * along_delta_m - sin(heading) * row_delta_m;
        let north_delta_m =
            sin(heading) * along_delta_m + cos(heading) * row_delta_m;
        let snapped_fx = fx + east_delta_m / (sx * 32.0);
        let snapped_fz = fz - north_delta_m / (sz * 32.0);
        managed_inside = !managed
            || (snapped_fx >= 0.0 && snapped_fx <= 1.0
                && snapped_fz >= 0.0 && snapped_fz <= 1.0);
        fx = clamp(snapped_fx, 0.0, 1.0);
        fz = clamp(snapped_fz, 0.0, 1.0);
        if (managed) {
            // Hash the snapped world slot, not the source candidate. Duplicate
            // candidates collapse to one identical managed tree/vine form,
            // including at cell and terrain-LOD boundaries.
            slot_gx = (f.identity.z << shift) * 16u + u32(round(fx * f32(edge)));
            slot_gz = (reference_cells - (f.identity.w + 1u) * (1u << shift)) * 16u
                + u32(round(fz * f32(edge)));
        }
    } else if (flower && !canopy_surface) {
        // Formal beds and meadow flowers break the canonical lattice with a
        // stable sub-cell jitter. Their coverage remains cell/LOD coherent.
        let jitter_x = hash_unit(candidate_hash(f, gx, gz, layer, 0x6a697478u)) - 0.5;
        let jitter_z = hash_unit(candidate_hash(f, gx, gz, layer, 0x6a69747au)) - 0.5;
        fx = clamp(fx + jitter_x * 0.72 / f32(edge), 0.0, 1.0);
        fz = clamp(fz + jitter_z * 0.72 / f32(edge), 0.0, 1.0);
    }

    let mask_x = min(u32(floor(fx * 16.0)), 15u);
    let mask_z = min(u32(floor(fz * 16.0)), 15u);
    let visual_gx = select(gx, slot_gx, managed);
    let visual_gz = select(gz, slot_gz, managed);
    let visual_layer = select(layer, 0u, managed);
    let existence =
        hash_unit(candidate_hash(f, visual_gx, visual_gz, visual_layer, 0x65786973u));
    var existence_threshold = f.params.y;
    if (!managed) {
        existence_threshold *= season.density;
    }
    if (archetype == 6u) {
        let cluster =
            hash_unit(candidate_hash(f, gx >> 3u, gz >> 3u, 0u, 0x64656e73u));
        existence_threshold *= mix(0.12, 1.0, smoothstep(0.30, 0.82, cluster));
    }
    let exists = glyph < f.state.z
        && managed_inside
        && (canopy_surface || coverage_at(f, mask_x, mask_z))
        && (canopy_surface || existence < existence_threshold);
    if (!exists) {
        return absent_flora(f.params.z, f.params.w, archetype);
    }
    let root_y_m = ground_height(f, fx, fz) - 0.035;
    let individual =
        hash_unit(candidate_hash(f, visual_gx, visual_gz, visual_layer, 0x73686164u));
    // Coarse canonical-lattice patches add restrained spatial coherence
    // without unstable large-coordinate trigonometry.
    let height_patch =
        hash_unit(candidate_hash(f, visual_gx >> 4u, visual_gz >> 4u, 0u, 0x68656967u))
            * 2.0 - 1.0;
    let shade_patch =
        hash_unit(candidate_hash(f, visual_gx >> 5u, visual_gz >> 5u, 0u, 0x70617463u))
            * 2.0 - 1.0;
    let height_scale = clamp(0.88 + individual * 0.18 + height_patch * 0.045, 0.82, 1.12);
    let shade = clamp(0.42 + individual * 0.34 + shade_patch * 0.12, 0.22, 0.88);

    var height_m = (0.72 + individual * 0.38) * height_scale;
    var stem_width_m = 0.055;
    var leaf_width_m = 0.10;
    var head_diameter_m = 0.20;
    var head_enlargement = 1.0;
    if (crop || flower) {
        var form = crop_form(archetype, lod);
        if (flower) {
            form = flower_form(archetype, lod);
        }
        height_m = (form.height_min_m + individual * form.height_range_m) * height_scale;
        height_m *= season.height;
        if (canopy_surface || evergreen_hedge) {
            height_m = (form.height_min_m + form.height_range_m * 0.5) * season.height;
        }
        if (crop && ((f.state.w >> 16u) & 0xffu) >= 16u) {
            height_m *= crop_treatment((f.state.w >> 16u) & 0xffu).height;
        }
        stem_width_m = form.stem_width_m;
        leaf_width_m = form.leaf_width_m;
        head_diameter_m = form.head_diameter_m;
        let head_center_local = vec3<f32>(
            fx * 32.0,
            root_y_m / sy + (height_m - head_diameter_m * 0.10) / sy,
            fz * 32.0,
        );
        let head_center_world = model_point(f, head_center_local);
        head_enlargement = crop_head_scale(
            form,
            (g.view_proj * vec4<f32>(head_center_world, 1.0)).w,
        );
    } else if (orchard) {
        let form = orchard_form(lod);
        height_m = form.trunk_height_m + form.crown_height_m;
        stem_width_m = form.trunk_width_m;
        leaf_width_m = form.crown_across_m;
        head_diameter_m = form.crown_along_m;
    } else if (vineyard) {
        let form = vineyard_form(lod);
        height_m = form.mass_bottom_m + form.mass_height_m;
        stem_width_m = form.post_width_m;
        leaf_width_m = form.mass_across_m;
        head_diameter_m = form.mass_along_m;
    }

    let primitive = primitive_vertex / 24u;
    let box_corner_vertex = primitive_vertex % 24u;
    var horizontal = row_tangent;
    var shape_center_m = vec3<f32>(0.0, height_m * 0.5, 0.0);
    var shape_half_m = vec3<f32>(
        stem_width_m * 0.5,
        max(height_m * 0.5, 0.01),
        stem_width_m * 0.5,
    );
    var head = false;
    var primitive_exists = exists;
    let aggregate = lod >= 2u || ((crop || flower) && lod >= 1u);
    var canopy_top_lift_m = 0.0;
    var flower_card_uv = vec2<f32>(0.0);
    var flower_card_meta = vec2<f32>(0.0);
    var is_flower_card = false;
    var card_world_pos = vec3<f32>(0.0);
    var card_world_normal = vec3<f32>(0.0, 1.0, 0.0);
    if (flower) {
        let form = flower_form(archetype, lod);
        let head_size = form.head_diameter_m * head_enlargement;
        canopy_top_lift_m = flower_canopy_lift_m(archetype, curated_style, season.height);
        if (flower_canopy_surface) {
            // Unified continuous 4x4 terrain-hugging botanical canopy carpet across
            // LOD 0 (glyphs 0..15), LOD 1, LOD 2, and LOD 3 (zero LOD snap!).
            if (lod == 0u && primitive > 0u) {
                primitive_exists = false;
            }
            head = true;
            let skirt_depth_m = select(0.12, 0.04, archetype == 6u);
            shape_center_m = vec3<f32>(0.0, (canopy_top_lift_m - skirt_depth_m) * 0.5, 0.0);
            shape_half_m = vec3<f32>(
                sx * 16.0 / f32(canopy_columns),
                (canopy_top_lift_m + skirt_depth_m) * 0.5,
                sz * 16.0 / f32(canopy_rows),
            );
            horizontal = vec2<f32>(1.0, 0.0);
        } else {
            // LOD 0 (< 50 m, glyphs 16..511): 12-card multi-stem botanical bouquet
            // per glyph (6 arching foliage cards + 6 multi-blossom stalk cards)
            // using double-sided analytical SDF cutouts for lush close-up density.
            let card_face = box_corner_vertex / 4u;
            let corner_uv = face_corner(box_corner_vertex);
            let card_idx = primitive * 6u + card_face;
            let card_h0 = candidate_hash(f, visual_gx, visual_gz, card_idx + 1u, 0x63617264u);
            let card_h1 = hash_u32(card_h0 ^ 0x9e3779b9u);
            let card_h2 = hash_u32(card_h0 ^ 0x85ebca6bu);
            let card_h3 = hash_u32(card_h0 ^ 0xc2b2ae35u);
            let r0 = hash_unit(card_h0);
            let r1 = hash_unit(card_h1);
            let r2 = hash_unit(card_h2);
            let r3 = hash_unit(card_h3);

            // Scatter each card organically inside the cluster footprint while
            // staying strictly inside planted beds/rows (never inside alleys).
            let side_ax = vec2<f32>(-row_tangent.y, row_tangent.x);
            var card_fx = fx;
            var card_fz = fz;
            if (cultivated_rows && flower_crop) {
                let along_jit = (r0 - 0.5) * 1.45;
                let max_across = select(
                    flower_row_spacing_m * 0.30,
                    flower_row_spacing_m * 0.24,
                    is_lavender_style(curated_style),
                );
                // Re-center across directly on row_center_m so zero cards stray into alleys.
                let cur_e = fx * nominal_cell_m;
                let cur_n = -fz * nominal_cell_m;
                let cur_across = -cur_e * sin(heading) + cur_n * cos(heading);
                let across_target = flower_row_center_m + (r1 - 0.5) * 2.0 * max_across;
                let across_delta = across_target - cur_across;
                let d_east = cos(heading) * along_jit - sin(heading) * across_delta;
                let d_north = sin(heading) * along_jit + cos(heading) * across_delta;
                card_fx = clamp(fx + d_east / (sx * 32.0), 0.001, 0.999);
                card_fz = clamp(fz - d_north / (sz * 32.0), 0.001, 0.999);
                let new_e = card_fx * nominal_cell_m;
                let new_n = -card_fz * nominal_cell_m;
                let new_across = -new_e * sin(heading) + new_n * cos(heading);
                let packed_band = f.crop_rows[2];
                let band_spacing_m = f32(packed_band & 0xffffu) * 0.01;
                let band_origin_phase = f32(packed_band >> 16u) / 65536.0;
                flower_band_phase = fract(new_across / max(band_spacing_m, 0.01) + band_origin_phase);
            } else {
                let scatter_r = select(1.45, 1.65, archetype == 6u);
                let d_local = row_tangent * ((r0 - 0.5) * scatter_r)
                    + side_ax * ((r1 - 0.5) * scatter_r);
                card_fx = clamp(fx + d_local.x / (sx * 32.0), 0.001, 0.999);
                card_fz = clamp(fz + d_local.y / (sz * 32.0), 0.001, 0.999);
            }
            let c_mx = min(u32(floor(card_fx * 16.0)), 15u);
            let c_mz = min(u32(floor(card_fz * 16.0)), 15u);
            if (!coverage_at(f, c_mx, c_mz)) {
                primitive_exists = false;
            }

            let flower_head_present = hash_unit(candidate_hash(
                f, visual_gx, visual_gz, visual_layer,
                0x68656164u + primitive,
            )) < season.bloom;

            var card_is_blossom = false;
            var card_h_m = 0.36;
            var card_half_w_m = 0.24;
            var card_root_lift_m = 0.02;
            let is_sunflower = curated_style == 33u || curated_style == 34u;
            let is_canola = curated_style == 16u || curated_style == 17u || curated_style == 18u;
            let is_low_ocean = curated_style == 3u || curated_style == 31u || curated_style == 32u;

            if (primitive == 0u) {
                head = false;
                card_is_blossom = false;
                if (flower_fam == 1u) {
                    // Plump silvery-sage lavender shrub foliage dome.
                    card_h_m = (0.30 + 0.14 * r2) * season.height;
                    card_half_w_m = 0.24 + 0.10 * r3;
                    card_root_lift_m = canopy_top_lift_m * 0.42;
                } else if (is_low_ocean) {
                    card_h_m = (0.16 + 0.09 * r2) * season.height;
                    card_half_w_m = 0.24 + 0.09 * r3;
                    card_root_lift_m = canopy_top_lift_m * 0.55;
                } else if (is_sunflower) {
                    card_h_m = (0.58 + 0.26 * r2) * season.height;
                    card_half_w_m = 0.28 + 0.10 * r3;
                    card_root_lift_m = canopy_top_lift_m * 0.35;
                } else if (is_canola) {
                    card_h_m = (0.42 + 0.18 * r2) * season.height;
                    card_half_w_m = 0.26 + 0.08 * r3;
                    card_root_lift_m = canopy_top_lift_m * 0.38;
                } else {
                    // Arching emerald tulip / wildflower basal leaves.
                    card_h_m = (0.28 + 0.14 * r2) * season.height;
                    card_half_w_m = 0.24 + 0.08 * r3;
                    card_root_lift_m = canopy_top_lift_m * 0.45;
                }
            } else {
                head = flower_head_present;
                if (flower_head_present) {
                    card_is_blossom = true;
                    if (flower_fam == 1u) {
                        // Fanning bouquet of 5 slender lavender spikes crowning the hedge.
                        card_h_m = (0.30 + 0.14 * r2) * season.height;
                        card_half_w_m = 0.22 + 0.08 * r3;
                        card_root_lift_m = canopy_top_lift_m * 0.72;
                    } else if (flower_fam == 2u) {
                        // Tall tapered vertical Lupin / Bluebonnet spires.
                        card_h_m = (0.48 + 0.24 * r2) * season.height;
                        card_half_w_m = 0.26 + 0.08 * r3;
                        card_root_lift_m = canopy_top_lift_m * 0.52;
                    } else if (is_sunflower) {
                        // Tall golden sunflowers with dark seed centers.
                        card_h_m = (0.86 + 0.34 * r2) * season.height;
                        card_half_w_m = 0.34 + 0.10 * r3;
                        card_root_lift_m = canopy_top_lift_m * 0.45;
                    } else if (is_canola) {
                        card_h_m = (0.50 + 0.22 * r2) * season.height;
                        card_half_w_m = 0.28 + 0.10 * r3;
                        card_root_lift_m = canopy_top_lift_m * 0.58;
                    } else if (is_low_ocean) {
                        // Billowing dainty Nemophila / Shibazakura 5-petal floret sprays.
                        card_h_m = (0.20 + 0.11 * r2) * season.height;
                        card_half_w_m = 0.26 + 0.10 * r3;
                        card_root_lift_m = canopy_top_lift_m * 0.72;
                    } else {
                        // Three staggered cupped Tulips / Poppies / Ranunculus per card.
                        card_h_m = (0.34 + 0.15 * r2) * season.height;
                        card_half_w_m = 0.25 + 0.08 * r3;
                        card_root_lift_m = canopy_top_lift_m * 0.58;
                    }
                } else {
                    // The same lifecycle structure represented by middle/coarse
                    // aggregates must survive the close handoff. A non-blooming
                    // candidate becomes a bounded stem/foliage cluster instead of
                    // collapsing both close primitives to zero-area triangles.
                    card_is_blossom = false;
                    card_h_m = (0.24 + 0.12 * r2) * season.height;
                    card_half_w_m = 0.22 + 0.07 * r3;
                    card_root_lift_m = canopy_top_lift_m * 0.40;
                }
            }

            let card_ground_y = ground_height(f, card_fx, card_fz) - 0.025;
            let root_local = vec3<f32>(
                card_fx * 32.0,
                (card_ground_y + card_root_lift_m) / sy,
                card_fz * 32.0,
            );
            let root_world = model_point(f, root_local);
            let cam_dist = length(root_world);
            let dist_fade = 1.0 - smoothstep(30.0, 48.0, cam_dist);
            if (dist_fade <= 0.01) {
                primitive_exists = false;
            } else {
                let eff_h = card_h_m * mix(0.25, 1.0, dist_fade);
                let eff_w = card_half_w_m * mix(0.55, 1.0, dist_fade);
                let sink_m = (1.0 - dist_fade) * 0.16;
                let yaw = (f32(card_face) + (r2 - 0.5) * 0.65) * 0.5235988 + r3 * 0.45;
                let dir_2d = row_tangent * cos(yaw) + side_ax * sin(yaw);
                let perp_2d = vec2<f32>(-dir_2d.y, dir_2d.x);
                let card_right = normalize(model_axis_x(f) * dir_2d.x + model_axis_z(f) * dir_2d.y);
                let card_out = normalize(model_axis_x(f) * perp_2d.x + model_axis_z(f) * perp_2d.y);
                let up_vec = normalize(model_axis_y(f));

                let u_c = corner_uv.x;
                let v_c = corner_uv.y;
                let lean_amp = select(0.08, 0.14, !card_is_blossom);
                let lean = (r3 - 0.5) * 2.0 * lean_amp * v_c * v_c;
                // Traveling organic breeze wave on upper card vertices.
                let world_m = root_world + g.material_origin.xyz;
                let wave_a = sin(g.temporal.w * 2.1 + dot(world_m.xz, vec2<f32>(0.26, 0.19)) + r0 * 2.4);
                let wave_b = cos(g.temporal.w * 1.6 + dot(world_m.xz, vec2<f32>(-0.17, 0.24)) + r1 * 2.4);
                let sway_amp = min(eff_h * 0.11, 0.055) * v_c * v_c;

                card_world_pos = root_world
                    - up_vec * sink_m
                    + card_right * (u_c * eff_w)
                    + up_vec * (v_c * eff_h)
                    + card_out * lean
                    + card_right * (wave_a * sway_amp)
                    + card_out * (wave_b * sway_amp * 0.65);
                // Soft upward-biased botanical normal prevents harsh dark back-faces.
                card_world_normal = normalize(
                    up_vec * 0.78 + card_out * (select(0.32, 0.24, card_is_blossom) * (r2 - 0.5) * 2.0)
                    + card_right * (u_c * 0.16),
                );
                fx = card_fx;
                fz = card_fz;
                flower_card_uv = vec2<f32>(u_c, v_c);
                flower_card_meta = vec2<f32>(r0, select(1.0, 2.0, card_is_blossom));
                is_flower_card = true;
            }
            let _unused_head_size = head_size;
        }
    } else if (orchard) {
        let form = orchard_form(lod);
        if (aggregate) {
            head = true;
            let distance_scale = select(1.3, 1.7, lod == 3u);
            let aggregate_height_m = form.trunk_height_m + form.crown_height_m;
            shape_center_m = vec3<f32>(
                0.0,
                aggregate_height_m * 0.5,
                0.0,
            );
            shape_half_m = vec3<f32>(
                min(form.crown_along_m * distance_scale, 10.0) * 0.5,
                aggregate_height_m * 0.5,
                min(form.crown_across_m * distance_scale, 5.5) * 0.5,
            );
        } else if (primitive > 0u) {
            head = true;
            primitive_exists = primitive_exists
                && hash_unit(candidate_hash(
                    f, visual_gx, visual_gz, visual_layer, 0x73656173u,
                )) < season.density;
            shape_center_m = vec3<f32>(
                0.0,
                form.trunk_height_m + form.crown_height_m * 0.5,
                0.0,
            );
            shape_half_m = vec3<f32>(
                form.crown_along_m * 0.5,
                form.crown_height_m * 0.5,
                form.crown_across_m * 0.5,
            );
        } else {
            shape_center_m = vec3<f32>(0.0, form.trunk_height_m * 0.5, 0.0);
            shape_half_m = vec3<f32>(
                form.trunk_width_m * 0.5,
                form.trunk_height_m * 0.5,
                form.trunk_width_m * 0.5,
            );
        }
    } else if (vineyard) {
        let form = vineyard_form(lod);
        if (aggregate) {
            head = true;
            primitive_exists = primitive_exists
                && hash_unit(candidate_hash(
                    f, visual_gx, visual_gz, visual_layer, 0x73656173u,
                )) < season.density;
            let distance_scale = select(1.35, 1.8, lod == 3u);
            shape_center_m = vec3<f32>(
                0.0,
                form.mass_bottom_m + form.mass_height_m * 0.5,
                0.0,
            );
            shape_half_m = vec3<f32>(
                form.mass_along_m * distance_scale * terrain_lod_scale * 0.5,
                form.mass_height_m * 0.5,
                form.mass_across_m * terrain_lod_scale * 0.5,
            );
        } else if (primitive == 0u) {
            head = true;
            primitive_exists = primitive_exists
                && hash_unit(candidate_hash(
                    f, visual_gx, visual_gz, visual_layer, 0x73656173u,
                )) < season.density;
            shape_center_m = vec3<f32>(
                0.0,
                form.mass_bottom_m + form.mass_height_m * 0.5,
                0.0,
            );
            shape_half_m = vec3<f32>(
                form.mass_along_m * 0.56,
                form.mass_height_m * 0.5,
                form.mass_across_m * 0.5,
            );
        } else {
            let post_hash = hash_u32(visual_gx ^ (visual_gz * 0x9e3779b9u));
            primitive_exists = primitive_exists
                && form.post_period > 0u
                && post_hash % max(form.post_period, 1u) == 0u;
            shape_center_m = vec3<f32>(0.0, form.post_height_m * 0.5, 0.0);
            shape_half_m = vec3<f32>(
                form.post_width_m * 0.5,
                form.post_height_m * 0.5,
                form.post_width_m * 0.5,
            );
        }
    }

    if (crop) {
        // Every glyph carries living canopy; maturity changes its treatment,
        // not a random head's existence. Adjacent runs overlap into a field.
        head = true;
        primitive_exists = exists;
        let spacing = bitcast<f32>(f.crop_rows[0]);
        let stride = nominal_cell_m / sqrt(f32(max(f.state.z, 1u)));
        let along = max(stride * 1.65, select(select(1.35, 1.75, archetype == 2u), 3.2, evergreen_hedge));
        let across = min(spacing * 0.94, max(stride * 1.16, 0.72));
        shape_center_m = vec3<f32>(
            select(0.0, (f32(primitive) - 0.5) * along * 0.48, lod == 0u),
            height_m * 0.49,
            0.0,
        );
        shape_half_m = vec3<f32>(along * 0.54, max(height_m * 0.49, 0.045), across * 0.5);
        if (evergreen_hedge) {
            // A tea glyph represents a length of trimmed hedge, with enough
            // crown width to join its neighbors while leaving picking alleys.
            shape_half_m.z = spacing * 0.43;
        }
        if (canopy_surface) {
            // A tiled canopy becomes a continuous field at overview distance.
            // Fragment coverage cuts its actual source edges and exclusions.
            shape_center_m = vec3<f32>(0.0, height_m * 0.49, 0.0);
            shape_half_m = vec3<f32>(
                sx * 16.0 / f32(canopy_columns), max(height_m * 0.49, 0.035),
                sz * 16.0 / f32(canopy_rows),
            );
            horizontal = vec2<f32>(1.0, 0.0);
        }
    }
    if (vineyard && (aggregate || primitive == 0u) && !primitive_exists) {
        // Dormant rows retain their trained woody cordon between supports.
        primitive_exists = exists;
        head = false;
        shape_half_m.y = 0.045;
        shape_half_m.z = 0.035;
    }

    if (!primitive_exists) {
        return absent_flora(f.params.z, f.params.w, archetype);
    }
    var shape = box_vertex(box_corner_vertex, shape_center_m, shape_half_m);
    if (flower && !canopy_surface) {
        if (head) {
            shape = flower_crown_vertex(box_corner_vertex, shape_center_m, shape_half_m, flower_fam);
        } else {
            shape = flower_stem_rosette_vertex(box_corner_vertex, shape_center_m, shape_half_m, flower_fam);
        }
    } else if (head || (crop && primitive == 0u)) {
        shape = plant_mass_vertex(box_corner_vertex, shape_center_m, shape_half_m);
    }
    if (crop || (vineyard && head)) {
        if (vineyard && head) {
            shape = vineyard_canopy_vertex(
                box_corner_vertex,
                shape_center_m,
                shape_half_m,
                individual,
            );
        } else {
            shape = crop_canopy_vertex(box_corner_vertex, shape_center_m, shape_half_m);
        }
        if (evergreen_hedge) {
            shape = tea_hedge_vertex(box_corner_vertex, shape_center_m, shape_half_m);
        }
        if (crop && !evergreen_hedge && CROP_RIBBONS && lod <= 1u) {
            shape = crop_ribbon_vertex(box_corner_vertex, shape_center_m, shape_half_m);
        }
    }
    if (canopy_surface) {
        shape = box_vertex(box_corner_vertex, shape_center_m, shape_half_m);
        if (flower_canopy_surface) {
            // Keep ONLY the top terrain-hugging face (face == 2u) so adjacent
            // flower cells tile with 100% seamless zero-wall continuity across
            // rolling hills (Hitachi Nemophila, Valensole, Bollenstreek).
            let face = box_corner_vertex / 4u;
            if (face != 2u) {
                shape.position = vec3<f32>(0.0, canopy_top_lift_m, 0.0);
            }
        }
    }
    let side_axis = vec2<f32>(-horizontal.y, horizontal.x);
    let horizontal_offset_m =
        horizontal * shape.position.x + side_axis * shape.position.z;
    var local = vec3<f32>(
        fx * 32.0 + horizontal_offset_m.x / sx,
        root_y_m / sy + shape.position.y / sy,
        fz * 32.0 + horizontal_offset_m.y / sz,
    );
    if (crop || vineyard || canopy_surface) {
        let anchor_uv = clamp(local.xz / 32.0, vec2<f32>(0.0), vec2<f32>(1.0));
        let ground_y_m = ground_height(f, anchor_uv.x, anchor_uv.y);
        local.y = (ground_y_m - 0.035 + shape.position.y) / sy;
        if (flower_canopy_surface && (box_corner_vertex / 4u) == 2u) {
            // Exact hillside terrain normal and second-difference curvature
            // clearance from the 5x5 ground heightfield so rolling hills
            // (Hitachi Miharashi, Valensole, Shikisai, Tekapo) catch sun
            // naturally without Z-fighting convex 32x32 crests.
            let u0 = max(anchor_uv.x - 0.125, 0.0);
            let u1 = min(anchor_uv.x + 0.125, 1.0);
            let v0 = max(anchor_uv.y - 0.125, 0.0);
            let v1 = min(anchor_uv.y + 0.125, 1.0);
            let h_u0 = ground_height(f, u0, anchor_uv.y);
            let h_u1 = ground_height(f, u1, anchor_uv.y);
            let h_v0 = ground_height(f, anchor_uv.x, v0);
            let h_v1 = ground_height(f, anchor_uv.x, v1);
            let curv_x = max(0.5 * (h_u0 + h_u1) - ground_y_m, 0.0);
            let curv_z = max(0.5 * (h_v0 + h_v1) - ground_y_m, 0.0);
            let curv_clearance_m = clamp((curv_x + curv_z) * 0.75, 0.0, 0.45);
            local.y += curv_clearance_m / sy;
            let dh_dx = (h_u1 - h_u0) / max((u1 - u0) * sx * 32.0, 0.1);
            let dh_dz = (h_v1 - h_v0) / max((v1 - v0) * sz * 32.0, 0.1);
            shape.normal = normalize(vec3<f32>(-dh_dx, 1.0, -dh_dz));
        }
    }
    var world = model_point(f, local);
    let tangent =
        normalize(model_axis_x(f) * horizontal.x + model_axis_z(f) * horizontal.y);
    let side = normalize(model_axis_x(f) * side_axis.x + model_axis_z(f) * side_axis.y);
    let up = normalize(model_axis_y(f));
    if (flower_canopy_surface && (box_corner_vertex / 4u) == 2u) {
        // Gentle far-distance depth bias prevents z-fighting against coarse
        // terrain triangles at 1..6 km without visibly lifting close beds.
        let dist_m = length(world);
        world += up * clamp((dist_m - 220.0) * 0.00018, 0.0, 0.32);
    }
    var normal = normalize(
        tangent * shape.normal.x + up * shape.normal.y + side * shape.normal.z,
    );
    if (is_flower_card) {
        world = card_world_pos;
        normal = card_world_normal;
        local.x = fx * 32.0;
        local.z = fz * 32.0;
    }
    var out: FloraOut;
    out.clip = g.view_proj * vec4<f32>(world, 1.0);
    out.color = archetype_color(
        f,
        archetype,
        head,
        select(shade, 0.5, canopy_surface || evergreen_hedge),
        season,
        flower_band_phase,
        visual_gx,
        visual_gz,
        visual_layer,
    );
    out.normal = normal;
    out.world_pos = world;
    out.terrain_fade = f.params.z;
    out.plant_fade = f.params.w;
    out.archetype = archetype;
    out.field_uv = local.xz / 32.0;
    out.field_instance = instance_index;
    let trellis_v = clamp(
        (shape.position.y - (shape_center_m.y - shape_half_m.y))
            / max(shape_half_m.y * 2.0, 0.05),
        0.0,
        1.0,
    );
    let surface_tag = select(
        select(0.0, 1.0, (vineyard && head) || (flower && head)),
        2.0,
        flower_canopy_surface,
    );
    out.trellis_uv = vec2<f32>(select(trellis_v, flower_card_uv.y, is_flower_card), surface_tag);
    out.card_uv = flower_card_uv;
    out.card_meta = flower_card_meta;
    return out;
}

fn pixel_hash(pixel: vec2<u32>) -> f32 {
    return hash_unit(hash_u32(pixel.x ^ (pixel.y * 0x9e3779b9u)));
}

fn dither_keeps(alpha: f32, noise: f32) -> bool {
    if (alpha >= 1.0) {
        return true;
    }
    return select(noise >= 1.0 + alpha, noise < alpha, 0.0 <= alpha);
}

// Broad shadow, midtone and highlight intervals preserve facet form without
// a hard toon edge. Solar visibility still controls all directional energy.
fn illustrative_diffuse(cosine: f32) -> f32 {
    return 0.04 + 0.76 * smoothstep(-0.08, 0.70, cosine)
        + 0.20 * smoothstep(0.70, 1.0, cosine);
}

fn illustrative_fill(color: vec3<f32>, upward: f32, daylight: f32) -> vec3<f32> {
    let value = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sky = mix(color, value * vec3<f32>(0.78, 1.03, 1.35), 0.25 * daylight);
    let hemisphere = clamp(upward * 0.5 + 0.5, 0.0, 1.0);
    return sky * mix(0.38, 1.0, hemisphere)
        + vec3<f32>(0.075, 0.055, 0.026) * (1.0 - hemisphere) * daylight;
}

struct FlowerCanopySample {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    petal_mask: f32,
    keep: bool,
};

// Bilinearly interpolated + noise-warped 16x16 coverage mask so flower-bed
// borders follow organic botanical curves instead of blocky bitmask stairs.
// Interior fully-covered cells evaluate identically to 1.0 (zero cell seams).
fn flower_soft_coverage(f: FloraInstance, uv: vec2<f32>, warp: vec2<f32>) -> f32 {
    let g_uv = clamp(uv + warp, vec2<f32>(0.0), vec2<f32>(0.9999)) * 16.0 - vec2<f32>(0.5);
    let g0 = vec2<i32>(floor(g_uv));
    let ft = fract(g_uv);
    let x0 = u32(clamp(g0.x, 0, 15));
    let y0 = u32(clamp(g0.y, 0, 15));
    let x1 = u32(clamp(g0.x + 1, 0, 15));
    let y1 = u32(clamp(g0.y + 1, 0, 15));
    let c00 = select(0.0, 1.0, coverage_at(f, x0, y0));
    let c10 = select(0.0, 1.0, coverage_at(f, x1, y0));
    let c01 = select(0.0, 1.0, coverage_at(f, x0, y1));
    let c11 = select(0.0, 1.0, coverage_at(f, x1, y1));
    return mix(mix(c00, c10, ft.x), mix(c01, c11, ft.x), ft.y);
}

fn flower_style_petal_srgb(f: FloraInstance, curated_style: u32, idx: u32) -> vec3<f32> {
    if (curated_style != 0u) {
        return curated_flower_color(curated_style, idx);
    }
    let palette = (f.state.w >> 16u) & 0xffu;
    return generic_flower_color(palette, idx % 3u);
}

// Unified per-pixel procedural botanical canopy shader using world-anchored
// `landscape_noise_tex` and `landscape_slope_tex` (explicit gradients only,
// zero shimmer, zero LOD snap from 0 m to 6 km).
fn shade_flower_canopy(
    f: FloraInstance,
    archetype: u32,
    field_uv: vec2<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
    world_pos: vec3<f32>,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    base_n: vec3<f32>,
    up: vec3<f32>,
    noise: f32,
) -> FlowerCanopySample {
    let curated_style = (f.state.x >> 16u) & 0xffu;
    let phenology = (f.state.x >> 8u) & 0xffu;
    let calendar = (f.state.x >> 24u) & 0xffu;

    // Local tangent basis (east, north) on the curved planet surface so world
    // noise & canopy slope relief stay 1:1 isotropic at every latitude/longitude.
    let pole_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.y) > 0.99);
    let east_vec = normalize(cross(pole_ref, up));
    let north_vec = cross(up, east_vec);
    let world_m = world_pos + g.material_origin.xyz;
    let p_xz = vec2<f32>(dot(world_m, east_vec), dot(world_m, north_vec));
    let dx_xz = vec2<f32>(dot(world_dx, east_vec), dot(world_dx, north_vec));
    let dy_xz = vec2<f32>(dot(world_dy, east_vec), dot(world_dy, north_vec));
    let rot_p = vec2<f32>(p_xz.x * 0.8 + p_xz.y * 0.6, -p_xz.x * 0.6 + p_xz.y * 0.8);
    let rot_dx = vec2<f32>(dx_xz.x * 0.8 + dx_xz.y * 0.6, -dx_xz.x * 0.6 + dx_xz.y * 0.8);
    let rot_dy = vec2<f32>(dy_xz.x * 0.8 + dy_xz.y * 0.6, -dy_xz.x * 0.6 + dy_xz.y * 0.8);

    // Multi-scale world-anchored botanical textures (mip-filtered via textureSampleGrad).
    let n_macro = textureSampleGrad(landscape_noise_tex, smooth_samp, p_xz / 28.0, dx_xz / 28.0, dy_xz / 28.0);
    let n_mid = textureSampleGrad(
        landscape_noise_tex,
        smooth_samp,
        rot_p / 6.5 + (n_macro.rg - vec2<f32>(0.5)) * 0.14,
        rot_dx / 6.5,
        rot_dy / 6.5,
    );
    let n_micro = textureSampleGrad(landscape_noise_tex, smooth_samp, p_xz / 1.4, dx_xz / 1.4, dy_xz / 1.4);
    let n_fine = textureSampleGrad(landscape_noise_tex, smooth_samp, rot_p / 0.28, rot_dx / 0.28, rot_dy / 0.28);
    let s_canopy = textureSampleGrad(landscape_slope_tex, smooth_samp, rot_p / 4.5, rot_dx / 4.5, rot_dy / 4.5);

    // Soft noise-warped edge masking eliminates 16x16 bitmask staircases.
    let warp_amp = select(
        select(select(0.028, 0.014, archetype == 4u), 0.042, curated_style == 3u || curated_style == 31u || curated_style == 32u),
        0.055,
        archetype == 6u,
    );
    let cov = flower_soft_coverage(f, field_uv, (n_mid.rg - vec2<f32>(0.5)) * warp_amp);
    let edge_alpha = smoothstep(0.24, 0.72, cov);
    if (edge_alpha <= 0.01 || !dither_keeps(edge_alpha, noise)) {
        return FlowerCanopySample(vec3<f32>(0.0), base_n, 0.0, false);
    }
    let edge_fringe = smoothstep(0.42, 0.88, cov);

    var f_season = flora_season_state(calendar, phenology);
    if (curated_style == 3u) {
        let kochia_w = cyclic_window(fract(g.surface.x), 0.46, 0.88, 0.045)
            * (1.0 - clamp(g.weather1.y, 0.0, 1.0));
        f_season.bloom = max(f_season.bloom, kochia_w);
        f_season.senescence *= (1.0 - kochia_w * 0.90);
        f_season.stubble *= (1.0 - kochia_w * 0.95);
        f_season.dormancy *= (1.0 - kochia_w * 0.95);
    }

    let footprint_m = max(length(world_dx), length(world_dy));
    let micro_vis = 1.0 - smoothstep(0.08, 0.80, footprint_m);
    let mid_vis = 1.0 - smoothstep(0.55, 5.5, footprint_m);

    // Inverse-rotate canopy micro-slope gradient back into world (east, north).
    let g_rot = (s_canopy.rg - vec2<f32>(0.5)) * 1.45 + (s_canopy.ba - vec2<f32>(0.5)) * 0.85;
    let canopy_slope_grad = east_vec * (g_rot.x * 0.8 - g_rot.y * 0.6)
        + north_vec * (g_rot.x * 0.6 + g_rot.y * 0.8);

    let cell_m = 10007557.221 / exp2(f32((f.state.w >> 8u) & 0xffu));
    let local_m = field_uv * cell_m;
    let heading = f.params.x;
    let dir_across = vec2<f32>(-sin(heading), -cos(heading));
    let across = dot(local_m, dir_across);
    let dacross_dx = dot(uv_dx * cell_m, dir_across);
    let dacross_dy = dot(uv_dy * cell_m, dir_across);
    let across_fw = max(abs(dacross_dx) + abs(dacross_dy), 0.001);
    let row_perp = normalize(
        normalize(model_axis_x(f)) * (-sin(heading))
            + normalize(model_axis_z(f)) * (-cos(heading)),
    );

    let bloom_vis = clamp(f_season.bloom * 1.25, 0.0, 1.0);
    let vigor = 0.88 + 0.24 * n_macro.r;
    var out_albedo = vec3<f32>(0.10, 0.16, 0.07);
    var out_normal = normalize(base_n - canopy_slope_grad * (0.45 * mid_vis));
    var petal_mask = bloom_vis;

    if (is_lavender_style(curated_style) && archetype == 4u) {
        // 1. ROWED LAVENDER (Valensole Plateau, Sault Plateau):
        // Plump velvety lavender hedge mounds (~74% width) separated by narrow
        // pale warm Provençal limestone-gravel alleys (~26% width), with
        // silvery-sage flanks, deep shadowed furrows, and analytic arched normals.
        let row_pitch_m = max(bitcast<f32>(f.crop_rows[0]) * 0.5, 0.45);
        let row_coord = across / row_pitch_m + bitcast<f32>(f.crop_rows[1]) * 2.0;
        let row_fw = across_fw / row_pitch_m;
        let row_resolved = 1.0 - smoothstep(0.18, 0.72, row_fw);
        let row_u = fract(row_coord);
        let organic_wiggle = (n_mid.g - 0.5) * 0.10 * mid_vis;
        let d_center = clamp(abs(row_u - 0.5) * 2.0 + organic_wiggle, 0.0, 1.0);

        // Pale warm Provençal calcaire limestone-gravel alley (~26% of row width).
        let gravel_lo = vec3<f32>(0.26, 0.21, 0.155);
        let gravel_hi = vec3<f32>(0.42, 0.36, 0.27);
        let pebble_grain = mix(0.5, n_fine.r * 0.62 + n_fine.b * 0.38, micro_vis);
        let gravel_speck = clamp(n_mid.r * 0.38 + n_micro.b * 0.32 + pebble_grain * 0.30, 0.0, 1.0);
        let pebble_crack = mix(1.0, mix(0.76, 1.14, smoothstep(0.18, 0.82, n_fine.a)), micro_vis);
        let alley_ao = mix(0.46, 0.90, smoothstep(0.72, 0.94, d_center));
        let alley_col = mix(gravel_lo, gravel_hi, gravel_speck) * pebble_crack * alley_ao;

        // Silvery-sage foliage flanks (~24% of row width: 0.48..0.74 from center).
        let sage_dark = vec3<f32>(0.10, 0.145, 0.088);
        let sage_sun = vec3<f32>(0.23, 0.295, 0.195);
        let sage_ao = mix(0.42, 0.86, smoothstep(0.75, 0.48, d_center));
        let sage_col = mix(sage_dark, sage_sun, 0.38 + 0.38 * n_mid.a + 0.24 * mix(n_micro.b, n_fine.g, micro_vis)) * sage_ao;

        // Velvety royal-violet -> sunlit muted lilac flower crown (~50% width).
        let cool_sault = select(0.0, 1.0, curated_style == 8u);
        let lav_deep = mix(vec3<f32>(0.13, 0.055, 0.27), vec3<f32>(0.11, 0.060, 0.25), cool_sault);
        let lav_mid = mix(vec3<f32>(0.22, 0.115, 0.38), vec3<f32>(0.20, 0.120, 0.36), cool_sault);
        let lav_tip = mix(vec3<f32>(0.33, 0.195, 0.51), vec3<f32>(0.30, 0.195, 0.48), cool_sault);
        let crown_h = smoothstep(0.56, 0.06, d_center);
        let floret_speck = mix(n_micro.a * 0.58 + n_micro.b * 0.42, n_fine.r * 0.55 + n_fine.b * 0.45, micro_vis * 0.72);
        let spike_tip = smoothstep(0.28, 0.76, floret_speck);
        let spike_ao = mix(0.48, 1.0, smoothstep(0.14, 0.68, mix(n_micro.a, n_fine.a, micro_vis * 0.65) * 0.65 + n_mid.a * 0.35));
        var crown_col = mix(lav_deep, lav_mid, clamp(crown_h * 0.75 + n_macro.r * 0.25, 0.0, 1.0));
        crown_col = mix(crown_col, lav_tip, spike_tip * (0.45 + 0.55 * crown_h) * (0.45 + 0.55 * micro_vis));
        crown_col *= mix(1.0, spike_ao, 0.72 * mid_vis) * vigor;
        // Blend toward sage foliage outside peak bloom.
        let bloom_crown = mix(sage_col * 1.15, crown_col, bloom_vis);

        // Smooth cross-section transition across the row.
        let hedge_mask = 1.0 - smoothstep(0.70, 0.78, d_center);
        let crown_mask = 1.0 - smoothstep(0.44, 0.60, d_center);
        let hedge_col = mix(sage_col, bloom_crown, crown_mask);
        let resolved_col = mix(alley_col, hedge_col, hedge_mask);

        // Exact area-weighted distant average (0.26 alley + 0.24 sage + 0.50 crown)
        // eliminates distance shimmer and color shift when rows sub-pixelize.
        let far_mean = mix(gravel_lo, gravel_hi, 0.52) * 0.72 * 0.26
            + mix(sage_dark, sage_sun, 0.56) * 0.70 * 0.24
            + mix(sage_sun * 0.80, mix(lav_deep, lav_tip, 0.54) * vigor, bloom_vis) * 0.86 * 0.50;
        out_albedo = mix(far_mean, resolved_col, row_resolved);
        petal_mask = mix(0.50, crown_mask * hedge_mask, row_resolved) * bloom_vis;

        // Analytic arched row normal + fluffy canopy micro-relief.
        let arch_angle = clamp((row_u - 0.5) * 2.0 / 0.74, -1.0, 1.0) * 1.18;
        let arch_push = sin(arch_angle) * hedge_mask * row_resolved * 0.65;
        let slope_push = (0.45 * hedge_mask + 0.14) * mid_vis;
        out_normal = normalize(base_n + row_perp * arch_push - canopy_slope_grad * slope_push);
    } else if (is_blossom_ocean_style(curated_style)) {
        // 2. ROLLING BLOSSOM OCEANS (Hitachi Nemophila/Kochia, Fuji & Hitsujiyama
        // Shibazakura, Luoping/Wuyuan/Jeju Canola, Andalusia & Val d'Orcia Sunflowers):
        // 100% unbroken, organically undulating botanical blanket (ZERO dirt stripes).
        let leaf_pocket = smoothstep(0.14, 0.42, n_micro.a * 0.65 + n_mid.a * 0.35);
        let pocket_ao = mix(0.48, 1.0, leaf_pocket);

        if (curated_style == 3u) {
            let phase = fract(g.surface.x);
            if (phase >= 0.65 && phase <= 0.88) {
                // Autumn crimson Kochia: dense fuzzy cushion domes.
                let dome = smoothstep(0.18, 0.78, n_mid.a * 0.65 + n_micro.a * 0.35);
                let kochia_dark = vec3<f32>(0.15, 0.022, 0.032);
                let kochia_mid = vec3<f32>(0.34, 0.048, 0.056);
                let kochia_tip = vec3<f32>(0.48, 0.088, 0.082);
                var k_col = mix(kochia_dark, kochia_mid, dome);
                k_col = mix(k_col, kochia_tip, smoothstep(0.45, 0.88, n_micro.b) * dome * micro_vis);
                out_albedo = k_col * mix(0.55, 1.0, dome) * vigor;
                petal_mask = 0.85 * dome;
            } else if (phase > 0.45 && phase < 0.65) {
                // Summer lime-green Kochia cushion domes.
                let dome = smoothstep(0.18, 0.78, n_mid.a * 0.65 + n_micro.a * 0.35);
                let lime_dark = vec3<f32>(0.065, 0.165, 0.028);
                let lime_sun = vec3<f32>(0.185, 0.365, 0.052);
                out_albedo = mix(lime_dark, lime_sun, dome * (0.75 + 0.25 * n_micro.b)) * vigor;
                petal_mask = 0.40 * dome;
            } else {
                // Spring Nemophila: sun-calibrated baby-blue-eyes linear albedo
                // (never blowing out to icy snow under ACES daylight) with delicate
                // pale-blue star centers and crisp spring-green ferny foliage pockets.
                let nemo_shade = vec3<f32>(0.028, 0.105, 0.365);
                let nemo_mid = vec3<f32>(0.058, 0.200, 0.545);
                let nemo_sun = vec3<f32>(0.112, 0.315, 0.705);
                let nemo_eye = vec3<f32>(0.420, 0.535, 0.725);
                let leaf_green = vec3<f32>(0.048, 0.145, 0.038);
                let hill_wave = clamp(n_macro.r * 0.55 + n_mid.g * 0.45, 0.0, 1.0);
                let fine_floret = mix(n_micro.b, n_fine.r * 0.55 + n_fine.b * 0.45, micro_vis * 0.78);
                let blossom_t = clamp(hill_wave * 0.52 + fine_floret * 0.48, 0.0, 1.0);
                var nemo_col = mix(nemo_shade, nemo_mid, smoothstep(0.08, 0.62, blossom_t));
                nemo_col = mix(nemo_col, nemo_sun, smoothstep(0.50, 0.94, blossom_t));
                let white_eye = pow(clamp(mix(n_micro.b, n_fine.b, micro_vis * 0.82) * 0.65 + n_fine.a * 0.35, 0.0, 1.0), 4.0) * (0.20 + 0.80 * micro_vis);
                nemo_col = mix(nemo_col, nemo_eye, white_eye * 0.58);
                let fine_pocket = mix(leaf_pocket, smoothstep(0.18, 0.58, n_fine.a * 0.60 + n_micro.a * 0.40), micro_vis * 0.65);
                let leaf_peek = (1.0 - fine_pocket) * 0.68;
                let nemo_mat = mix(nemo_col, leaf_green, clamp(0.16 + leaf_peek * 0.34 * mid_vis, 0.0, 0.48));
                out_albedo = mix(leaf_green * 1.15, nemo_mat, bloom_vis) * mix(1.0, mix(0.44, 1.0, fine_pocket), 0.50 * mid_vis);
                petal_mask = bloom_vis * mix(0.55, 0.92, fine_pocket);
            }
            out_normal = normalize(base_n - canopy_slope_grad * (0.48 * mid_vis));
        } else if (curated_style == 31u || curated_style == 32u) {
            // Fuji & Hitsujiyama Shibazakura: sweeping organic curved patchwork drifts
            // of vivid magenta, soft rose (or lilac), and pure white moss-phlox.
            let drift_uv = p_xz / 34.0 + (n_macro.rg - vec2<f32>(0.5)) * 0.55 + (n_mid.rg - vec2<f32>(0.5)) * 0.16;
            let wave = fract(drift_uv.x * 0.85 + sin(drift_uv.y * 4.2) * 0.32 + drift_uv.y * 0.45);
            let mag = vec3<f32>(0.46, 0.055, 0.24);
            let mid_col = select(vec3<f32>(0.60, 0.24, 0.42), vec3<f32>(0.34, 0.17, 0.54), curated_style == 32u);
            let wht = vec3<f32>(0.68, 0.65, 0.67);
            var phlox = mix(mag, mid_col, smoothstep(0.28, 0.42, wave));
            phlox = mix(phlox, wht, smoothstep(0.64, 0.76, wave));
            phlox = mix(phlox, mag, smoothstep(0.90, 0.99, wave));
            let sparkle = 0.84 + 0.30 * n_micro.b * micro_vis;
            let moss_leaf = vec3<f32>(0.055, 0.135, 0.045);
            let phlox_mat = mix(phlox * sparkle, moss_leaf, clamp(0.10 + (1.0 - leaf_pocket) * 0.24 * mid_vis, 0.0, 0.36));
            out_albedo = mix(moss_leaf * 1.15, phlox_mat, bloom_vis) * mix(1.0, pocket_ao, 0.48 * mid_vis) * vigor;
            petal_mask = bloom_vis * mix(0.60, 1.0, leaf_pocket);
            out_normal = normalize(base_n - canopy_slope_grad * (0.42 * mid_vis));
        } else {
            // Canola (16u..18u) & Sunflowers (33u, 34u): lush golden-yellow blossom
            // ocean with rich olive-emerald foliage crevices (+ dark bronze discs on sunflowers).
            let is_sunflower = curated_style == 33u || curated_style == 34u;
            let gold_deep = select(vec3<f32>(0.40, 0.26, 0.015), vec3<f32>(0.42, 0.24, 0.012), is_sunflower);
            let gold_sun = select(vec3<f32>(0.64, 0.48, 0.040), vec3<f32>(0.62, 0.41, 0.024), is_sunflower);
            let olive_leaf = vec3<f32>(0.056, 0.125, 0.030);
            var bloom_col = mix(gold_deep, gold_sun, clamp(n_macro.r * 0.45 + n_mid.g * 0.30 + n_micro.b * 0.25, 0.0, 1.0));
            if (is_sunflower) {
                let disc = smoothstep(0.74, 0.89, n_micro.a) * (0.20 + 0.80 * micro_vis);
                bloom_col = mix(bloom_col, vec3<f32>(0.048, 0.028, 0.012), disc * 0.85);
            }
            let leaf_ratio = select(0.20, 0.26, is_sunflower);
            let ocean_mat = mix(bloom_col, olive_leaf, clamp(leaf_ratio + (1.0 - leaf_pocket) * 0.32 * mid_vis, 0.0, 0.56));
            out_albedo = mix(olive_leaf * 1.20, ocean_mat, bloom_vis) * mix(1.0, pocket_ao, 0.58 * mid_vis) * vigor;
            petal_mask = bloom_vis * mix(0.45, 1.0, leaf_pocket);
            out_normal = normalize(base_n - canopy_slope_grad * (0.50 * mid_vis));
        }
    } else if (archetype == 4u) {
        // 3. DUTCH TULIP / RAINBOW BULB STRIPS (Bollenstreek/Lisse, Farm Tomita,
        // Shikisai no Oka, Carlsbad, Skagit, Wooden Shoe, Srinagar, Tesselaar, generic):
        // Crisp anti-aliased multi-hue parcel bands, narrow dark moist Dutch peat-loam
        // wheel tracks (~16%), fresh emerald tulip-leaf skirts (~12%), and dense
        // cellular individual blossom heads with deep green leafy shadow pockets.
        let band_count = select(3u, curated_band_count(curated_style), curated_style != 0u);
        let packed_band = f.crop_rows[2];
        let band_spacing_m = max(f32(packed_band & 0xffffu) * 0.01, 0.50);
        let band_origin_phase = f32(packed_band >> 16u) / 65536.0;
        let band_coord = across / band_spacing_m + band_origin_phase;
        let band_pos = fract(band_coord) * f32(band_count);
        let idx0 = u32(floor(band_pos)) % band_count;
        let idx1 = (idx0 + 1u) % band_count;
        let band_fw = across_fw * f32(band_count) / band_spacing_m;
        let band_aa = clamp(band_fw * 0.85, 0.012, 0.45);
        let band_f = fract(band_pos);
        let edge_t = smoothstep(1.0 - band_aa, 1.0, band_f);
        let p0 = natural_petal_linear(flower_style_petal_srgb(f, curated_style, idx0), 0.5);
        let p1 = natural_petal_linear(flower_style_petal_srgb(f, curated_style, idx1), 0.5);
        let petal_base = mix(p0, p1, edge_t);

        // Individual cellular tulip/bulb blossom heads vs deep emerald leafy pockets.
        let petal_deep = petal_base * 0.58;
        let luma_p = dot(petal_base, vec3<f32>(0.2126, 0.7152, 0.0722));
        let petal_tip = mix(petal_base * 1.18, vec3<f32>(luma_p * 1.14), 0.14);
        let head_cell = smoothstep(0.24, 0.74, mix(n_micro.a * 0.58 + n_micro.b * 0.42, n_fine.r * 0.56 + n_fine.b * 0.44, micro_vis * 0.68));
        let tulip_leaf_dark = vec3<f32>(0.040, 0.100, 0.042);
        let tulip_leaf_sun = vec3<f32>(0.086, 0.192, 0.076);
        let leaf_col = mix(tulip_leaf_dark, tulip_leaf_sun, 0.35 + 0.65 * n_mid.a);
        let pocket_ao = mix(0.46, 1.0, smoothstep(0.12, 0.66, mix(n_micro.a, n_fine.a, micro_vis * 0.60) * 0.65 + n_mid.a * 0.35));
        let blossom_head = mix(petal_deep, petal_tip, clamp(head_cell * 0.70 + n_macro.r * 0.30, 0.0, 1.0));
        let leaf_gap = mix(0.26, 0.46, 1.0 - head_cell) * (0.45 + 0.55 * mid_vis);
        let bed_col = mix(leaf_col, mix(blossom_head, leaf_col * 0.85, leaf_gap), bloom_vis)
            * mix(1.0, pocket_ao, 0.65 * mid_vis) * vigor;

        // Sub-bed wheel tracks (~16%) + emerald leaf skirts (~12%) on 1.8 m pitch.
        let row_pitch_m = max(bitcast<f32>(f.crop_rows[0]) * 0.5, 0.45);
        let row_coord = across / row_pitch_m + bitcast<f32>(f.crop_rows[1]) * 2.0;
        let row_fw = across_fw / row_pitch_m;
        let row_resolved = 1.0 - smoothstep(0.20, 0.74, row_fw);
        let row_u = fract(row_coord);
        let d_center = clamp(abs(row_u - 0.5) * 2.0 + (n_mid.g - 0.5) * 0.06 * mid_vis, 0.0, 1.0);

        let peat_grain = mix(n_mid.r * 0.55 + n_micro.b * 0.45, n_fine.r * 0.60 + n_fine.a * 0.40, micro_vis * 0.75);
        let peat_loam = mix(vec3<f32>(0.044, 0.034, 0.024), vec3<f32>(0.095, 0.074, 0.050), peat_grain)
            * mix(0.46, 0.88, smoothstep(0.82, 0.96, d_center));
        let track_mask = smoothstep(0.80, 0.88, d_center);
        let skirt_mask = smoothstep(0.66, 0.78, d_center) * (1.0 - track_mask);
        let resolved_col = mix(mix(bed_col, leaf_col * 0.86, skirt_mask), peat_loam, track_mask);

        // Area-weighted far mean (0.16 peat + 0.12 leaf skirt + 0.72 flower bed).
        let far_mean = vec3<f32>(0.056, 0.044, 0.030) * 0.16
            + mix(tulip_leaf_dark, tulip_leaf_sun, 0.52) * 0.84 * 0.12
            + mix(leaf_col, mix(petal_base * 0.90, tulip_leaf_dark, 0.28), bloom_vis) * 0.86 * vigor * 0.72;
        out_albedo = mix(far_mean, resolved_col, row_resolved);
        petal_mask = mix(0.70, (1.0 - track_mask) * (1.0 - skirt_mask * 0.8), row_resolved) * bloom_vis;

        let arch_angle = clamp((row_u - 0.5) * 2.0 / 0.84, -1.0, 1.0) * 0.72;
        let bed_mask = 1.0 - track_mask;
        out_normal = normalize(
            base_n
                + row_perp * (sin(arch_angle) * bed_mask * row_resolved * 0.36)
                - canopy_slope_grad * ((0.40 * bed_mask + 0.10) * mid_vis),
        );
    } else if (archetype == 5u) {
        // 4. FORMAL ORNAMENTAL PARKS (Keukenhof, Ashikaga, Dubai Miracle, Butchart):
        // Sinuous domain-warped floral garden ribbons with crisp emerald border
        // foliage and rich cellular blossom-head texture.
        let band_count = select(3u, curated_band_count(curated_style), curated_style != 0u);
        let swirl_uv = p_xz / 24.0 + (n_macro.rg - vec2<f32>(0.5)) * 0.42;
        let sweep = fract(swirl_uv.x * 0.72 + sin(swirl_uv.y * 3.8) * 0.26 + swirl_uv.y * 0.38);
        let band_pos = sweep * f32(band_count);
        let idx0 = u32(floor(band_pos)) % band_count;
        let idx1 = (idx0 + 1u) % band_count;
        let f_band = fract(band_pos);
        let edge_t = smoothstep(0.84, 1.0, f_band);
        let p0 = natural_petal_linear(flower_style_petal_srgb(f, curated_style, idx0), 0.5);
        let p1 = natural_petal_linear(flower_style_petal_srgb(f, curated_style, idx1), 0.5);
        let petal_base = mix(p0, p1, edge_t);

        let head_cell = smoothstep(0.22, 0.74, n_micro.a * 0.56 + n_micro.b * 0.44);
        let park_leaf = mix(vec3<f32>(0.045, 0.115, 0.044), vec3<f32>(0.095, 0.205, 0.080), n_mid.a);
        let pocket_ao = mix(0.50, 1.0, smoothstep(0.12, 0.66, n_micro.a * 0.65 + n_mid.a * 0.35));
        let ribbon_trim = 1.0 - smoothstep(0.02, 0.11, min(f_band, 1.0 - f_band));
        let blossom_col = mix(petal_base * 0.62, petal_base * 1.15, head_cell);
        let bed_mat = mix(blossom_col, park_leaf, clamp(0.22 + (1.0 - head_cell) * 0.22 * mid_vis + ribbon_trim * 0.48, 0.0, 0.78));
        out_albedo = mix(park_leaf, bed_mat, bloom_vis) * mix(1.0, pocket_ao, 0.58 * mid_vis) * vigor;
        petal_mask = bloom_vis * (1.0 - ribbon_trim * 0.75);
        out_normal = normalize(base_n - canopy_slope_grad * (0.44 * mid_vis));
    } else {
        // 5. WILDFLOWER MEADOWS (Antelope Valley poppies, Lake Tekapo lupins,
        // Hallerbos bluebells, Namaqualand, Postberg, Castelluccio, Texas bluebonnets):
        // Organic noise-drifted wildflower sweeps (NEVER boxy squares!) that softly
        // feather into natural emerald or golden meadow grass.
        let drift = n_macro.r * 0.60 + n_mid.g * 0.40;
        let bloom_patch = smoothstep(0.32, 0.68, drift);
        let meadow_presence = clamp(bloom_patch * mix(0.68, 1.38, f.params.y) * max(bloom_vis, 0.18), 0.0, 1.0);
        let meadow_alpha = smoothstep(0.06, 0.42, meadow_presence);
        if (meadow_alpha <= 0.01 || !dither_keeps(meadow_alpha, noise)) {
            return FlowerCanopySample(vec3<f32>(0.0), base_n, 0.0, false);
        }

        let band_count = select(3u, curated_band_count(curated_style), curated_style != 0u);
        let hue_wave = fract(n_macro.g * 1.35 + n_mid.r * 0.45);
        let band_pos = hue_wave * f32(band_count);
        let idx0 = u32(floor(band_pos)) % band_count;
        let idx1 = (idx0 + 1u) % band_count;
        let p0 = natural_petal_linear(flower_style_petal_srgb(f, curated_style, idx0), 0.5);
        let p1 = natural_petal_linear(flower_style_petal_srgb(f, curated_style, idx1), 0.5);
        let petal_base = mix(p0, p1, smoothstep(0.60, 1.0, fract(band_pos)));

        let dry_zone = is_dry_superbloom_style(curated_style);
        let grass_col = select(
            mix(vec3<f32>(0.058, 0.132, 0.042), vec3<f32>(0.105, 0.185, 0.056), n_mid.a),
            mix(vec3<f32>(0.125, 0.112, 0.046), vec3<f32>(0.195, 0.165, 0.068), n_mid.a),
            dry_zone,
        );
        let flower_cluster = smoothstep(0.28, 0.76, n_micro.a * 0.55 + n_micro.b * 0.45)
            * smoothstep(0.18, 0.78, meadow_presence);
        let pocket_ao = mix(0.54, 1.0, smoothstep(0.14, 0.72, n_micro.a * 0.6 + n_mid.a * 0.4));
        let petal_mix = clamp(flower_cluster * mix(0.55, 0.92, bloom_vis), 0.0, 0.92);
        let wild_col = mix(grass_col, mix(petal_base * 0.68, petal_base * 1.15, n_micro.b), petal_mix);
        out_albedo = wild_col * mix(1.0, pocket_ao, 0.46 * mid_vis) * vigor;
        petal_mask = petal_mix;
        out_normal = normalize(base_n - canopy_slope_grad * (0.38 * mid_vis));
    }

    // Soft leafy skirt right along outer cell coverage border so beds meet roads
    // and paths organically rather than clipping bright petals sharply.
    let border_leaf = vec3<f32>(0.062, 0.135, 0.048);
    out_albedo = mix(border_leaf, out_albedo, mix(0.45, 1.0, edge_fringe));

    // Seasonal senescence / stubble / dormancy progression in linear space.
    let senesce_lin = vec3<f32>(0.24, 0.14, 0.055);
    let stubble_lin = vec3<f32>(0.20, 0.15, 0.075);
    let dormant_lin = vec3<f32>(0.12, 0.095, 0.052);
    out_albedo = mix(out_albedo, senesce_lin, f_season.senescence * 0.62);
    out_albedo = mix(out_albedo, stubble_lin, f_season.stubble * 0.70);
    out_albedo = mix(out_albedo, dormant_lin, f_season.dormancy * 0.58);
    petal_mask *= (1.0 - max(f_season.senescence * 0.7, max(f_season.stubble, f_season.dormancy)));

    return FlowerCanopySample(out_albedo, out_normal, clamp(petal_mask, 0.0, 1.0), true);
}

struct FlowerCardSample {
    albedo: vec3<f32>,
    petal_mask: f32,
    keep: bool,
};

// Analytical double-sided botanical silhouette shader for LOD 0 multi-stem
// flower & foliage cards (6 foliage cards + 6 blossom cards per glyph).
fn shade_flower_card(
    f: FloraInstance,
    archetype: u32,
    base_color: vec3<f32>,
    card_uv: vec2<f32>,
    card_rand: f32,
    is_blossom_card: bool,
    world_pos: vec3<f32>,
    up: vec3<f32>,
) -> FlowerCardSample {
    let u = card_uv.x;
    let v = clamp(card_uv.y, 0.0, 1.0);
    let curated_style = (f.state.x >> 16u) & 0xffu;
    let fam = flower_family(curated_style);
    let is_sunflower = curated_style == 33u || curated_style == 34u;
    let is_canola = curated_style == 16u || curated_style == 17u || curated_style == 18u;

    // Species-calibrated linear foliage base & sunlit tip colors.
    var leaf_dark = vec3<f32>(0.036, 0.096, 0.038);
    var leaf_sun = vec3<f32>(0.092, 0.210, 0.076);
    if (fam == 1u) {
        // Silvery-sage Mediterranean lavender foliage.
        leaf_dark = vec3<f32>(0.095, 0.135, 0.082);
        leaf_sun = vec3<f32>(0.225, 0.290, 0.195);
    } else if (curated_style == 3u) {
        let phase = fract(g.surface.x);
        if (phase >= 0.65 && phase <= 0.88) {
            leaf_dark = vec3<f32>(0.15, 0.024, 0.032);
            leaf_sun = vec3<f32>(0.38, 0.056, 0.062);
        } else if (phase > 0.45 && phase < 0.65) {
            leaf_dark = vec3<f32>(0.065, 0.165, 0.028);
            leaf_sun = vec3<f32>(0.190, 0.375, 0.052);
        } else {
            leaf_dark = vec3<f32>(0.042, 0.125, 0.034);
            leaf_sun = vec3<f32>(0.098, 0.235, 0.062);
        }
    } else if (is_sunflower || is_canola) {
        leaf_dark = vec3<f32>(0.048, 0.105, 0.026);
        leaf_sun = vec3<f32>(0.115, 0.225, 0.048);
    }

    let root_ao = mix(0.45, 1.0, smoothstep(0.0, 0.50, v));

    if (!is_blossom_card) {
        // 5 graceful arching tapered foliage leaves fanning outward across u in [-1, 1].
        var hit = false;
        var leaf_t = 0.0;
        var vein = 0.0;
        for (var i = 0; i < 5; i = i + 1) {
            let fi = f32(i);
            let h_i = fract(card_rand * (3.7 + fi * 2.13) + fi * 0.29);
            let base_u = (fi - 2.0) * 0.30 + (h_i - 0.5) * 0.14;
            let arch = (fi - 2.0) * 0.19 + (h_i - 0.5) * 0.14;
            let leaf_h = 0.68 + 0.30 * fract(card_rand * 7.1 + fi * 0.41);
            let tv = v / leaf_h;
            if (tv >= 0.0 && tv <= 1.0) {
                let center_u = base_u + arch * tv * tv;
                let half_w = select(0.145, 0.095, fam == 1u) * sin(tv * 3.14159265) * (1.12 - 0.38 * tv);
                let du = abs(u - center_u);
                if (du <= half_w) {
                    hit = true;
                    leaf_t = max(leaf_t, tv);
                    vein = max(vein, 1.0 - du / max(half_w, 0.001));
                }
            }
        }
        if (!hit) {
            return FlowerCardSample(vec3<f32>(0.0), 0.0, false);
        }
        let col = mix(leaf_dark, leaf_sun, clamp(leaf_t * 0.78 + vein * 0.22, 0.0, 1.0)) * root_ao;
        return FlowerCardSample(col, select(0.05, 0.35, curated_style == 3u && fract(g.surface.x) >= 0.65 && fract(g.surface.x) <= 0.88), true);
    }

    // Species-calibrated linear petal pigment matching the canopy carpet underneath.
    var petal_base = base_color;
    if (fam == 1u) {
        let cool_sault = select(0.0, 1.0, curated_style == 8u);
        petal_base = mix(vec3<f32>(0.21, 0.11, 0.38), vec3<f32>(0.19, 0.115, 0.36), cool_sault);
    } else if (curated_style == 3u) {
        let phase = fract(g.surface.x);
        if (phase >= 0.65 && phase <= 0.88) {
            petal_base = vec3<f32>(0.36, 0.052, 0.060);
        } else if (phase > 0.45 && phase < 0.65) {
            petal_base = vec3<f32>(0.16, 0.34, 0.048);
        } else {
            petal_base = vec3<f32>(0.072, 0.225, 0.595);
        }
    } else if (curated_style == 31u || curated_style == 32u) {
        // Match the exact swirling Shibazakura drift pattern at world_pos.
        let pole_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.y) > 0.99);
        let east_vec = normalize(cross(pole_ref, up));
        let north_vec = cross(up, east_vec);
        let world_m = world_pos + g.material_origin.xyz;
        let p_xz = vec2<f32>(dot(world_m, east_vec), dot(world_m, north_vec));
        let drift_uv = p_xz / 34.0;
        let wave = fract(drift_uv.x * 0.85 + sin(drift_uv.y * 4.2) * 0.32 + drift_uv.y * 0.45);
        let mag = vec3<f32>(0.46, 0.055, 0.24);
        let mid_col = select(vec3<f32>(0.60, 0.24, 0.42), vec3<f32>(0.34, 0.17, 0.54), curated_style == 32u);
        let wht = vec3<f32>(0.68, 0.65, 0.67);
        var phlox = mix(mag, mid_col, smoothstep(0.28, 0.42, wave));
        phlox = mix(phlox, wht, smoothstep(0.64, 0.76, wave));
        petal_base = mix(phlox, mag, smoothstep(0.90, 0.99, wave));
    } else if (is_sunflower) {
        petal_base = vec3<f32>(0.58, 0.38, 0.022);
    } else if (is_canola) {
        petal_base = vec3<f32>(0.56, 0.40, 0.028);
    }

    let luma_p = dot(petal_base, vec3<f32>(0.2126, 0.7152, 0.0722));
    let petal_deep = petal_base * 0.62;
    let petal_tip = mix(petal_base * 1.24, vec3<f32>(luma_p * 1.18), 0.12);

    if (fam == 1u) {
        // LAVENDER: 5 slender organically fanning stems topped with beaded
        // violet-lilac flower spikes — zero thick bowling pins!
        var hit_petal = false;
        var hit_stem = false;
        var petal_v = 0.0;
        var spike_whorl = 0.0;
        for (var i = 0; i < 5; i = i + 1) {
            let fi = f32(i);
            let h_i = fract(card_rand * (5.3 + fi * 1.91) + fi * 0.37);
            let base_u = (fi - 2.0) * 0.22 + (h_i - 0.5) * 0.08;
            let splay = (fi - 2.0) * 0.24 + (h_i - 0.5) * 0.12;
            let stalk_h = 0.72 + 0.26 * fract(card_rand * 9.7 + fi * 0.53);
            let spike_start = stalk_h * 0.42;
            if (v <= stalk_h) {
                let tv = v / stalk_h;
                let cx = base_u + splay * tv * tv;
                let du = abs(u - cx);
                if (v < spike_start) {
                    if (du <= 0.024) {
                        hit_stem = true;
                    }
                } else {
                    let st = (v - spike_start) / max(stalk_h - spike_start, 0.05);
                    let whorl = 0.74 + 0.26 * sin(st * 26.0 + fi * 1.7);
                    let taper = sin(pow(st, 0.78) * 3.14159265);
                    let half_w = 0.088 * taper * whorl;
                    if (du <= half_w) {
                        hit_petal = true;
                        petal_v = max(petal_v, st);
                        spike_whorl = max(spike_whorl, whorl);
                    }
                }
            }
        }
        if (hit_petal) {
            let col = mix(petal_deep, petal_tip, clamp(petal_v * 0.72 + (spike_whorl - 0.74) * 1.1, 0.0, 1.0)) * mix(0.76, 1.0, root_ao);
            return FlowerCardSample(col, 0.95, true);
        }
        if (hit_stem) {
            return FlowerCardSample(mix(leaf_dark, leaf_sun, v * 0.85) * root_ao, 0.05, true);
        }
        return FlowerCardSample(vec3<f32>(0.0), 0.0, false);
    }

    if (fam == 2u) {
        // LUPIN / BLUEBONNET: 3 tall tapered scalloped floral spires on leafy stalks.
        var hit_petal = false;
        var hit_stem = false;
        var spire_t = 0.0;
        var whorl_val = 0.0;
        for (var i = 0; i < 3; i = i + 1) {
            let fi = f32(i);
            let h_i = fract(card_rand * (4.1 + fi * 2.71) + fi * 0.31);
            let base_u = (fi - 1.0) * 0.52 + (h_i - 0.5) * 0.14;
            let lean = (h_i - 0.5) * 0.18;
            let stalk_h = 0.76 + 0.22 * fract(card_rand * 8.3 + fi * 0.47);
            let spire_start = stalk_h * 0.26;
            if (v <= stalk_h) {
                let tv = v / stalk_h;
                let cx = base_u + lean * tv * tv;
                let du = abs(u - cx);
                if (v < spire_start) {
                    if (du <= 0.036) {
                        hit_stem = true;
                    }
                } else {
                    let st = (v - spire_start) / max(stalk_h - spire_start, 0.05);
                    let whorl = 0.76 + 0.24 * sin(st * 30.0 + fi * 2.0);
                    let half_w = 0.145 * pow(max(1.0 - st, 0.0), 0.62) * smoothstep(0.0, 0.10, st) * whorl;
                    if (du <= half_w) {
                        hit_petal = true;
                        spire_t = max(spire_t, st);
                        whorl_val = max(whorl_val, whorl);
                    }
                }
            }
        }
        if (hit_petal) {
            let col = mix(petal_deep, petal_tip, clamp(spire_t * 0.70 + (whorl_val - 0.76) * 1.1, 0.0, 1.0)) * root_ao;
            return FlowerCardSample(col, 0.95, true);
        }
        if (hit_stem) {
            return FlowerCardSample(mix(leaf_dark, leaf_sun, v) * root_ao, 0.05, true);
        }
        return FlowerCardSample(vec3<f32>(0.0), 0.0, false);
    }

    if (fam == 3u) {
        if (is_sunflower) {
            // SUNFLOWERS: 2 sturdy green stalks with radiant 14-petal golden heads
            // and textured dark-chocolate seed discs.
            var hit_petal = false;
            var hit_disc = false;
            var hit_stem = false;
            var rad_t = 0.0;
            for (var i = 0; i < 2; i = i + 1) {
                let fi = f32(i);
                let h_i = fract(card_rand * (5.7 + fi * 3.1) + fi * 0.43);
                let hx = (fi - 0.5) * 0.82 + (h_i - 0.5) * 0.18;
                let hy = 0.68 + 0.18 * fract(card_rand * 9.1 + fi * 0.59);
                let d = vec2<f32>((u - hx) * 1.05, (v - hy) * 1.55);
                let r = length(d);
                let ang = atan2(d.y, d.x);
                let r_head = 0.25 * (0.80 + 0.20 * cos(14.0 * ang + h_i * 6.283));
                if (r <= 0.115) {
                    hit_disc = true;
                } else if (r <= r_head) {
                    hit_petal = true;
                    rad_t = clamp((r - 0.11) / 0.15, 0.0, 1.0);
                }
                if (v < hy) {
                    let sx = hx + sin(v * 3.5 + fi) * 0.04;
                    if (abs(u - sx) <= 0.042) {
                        hit_stem = true;
                    }
                }
            }
            if (hit_disc) {
                return FlowerCardSample(vec3<f32>(0.042, 0.024, 0.010), 0.12, true);
            }
            if (hit_petal) {
                return FlowerCardSample(mix(petal_deep, petal_tip, rad_t), 0.96, true);
            }
            if (hit_stem) {
                return FlowerCardSample(mix(leaf_dark, leaf_sun, v) * root_ao, 0.05, true);
            }
            return FlowerCardSample(vec3<f32>(0.0), 0.0, false);
        }

        // NEMOPHILA / SHIBAZAKURA / CANOLA / KOCHIA: 5 dainty 5-petal starry
        // florets scattered over delicate branching spring-green stems!
        var hit_petal = false;
        var hit_eye = false;
        var hit_stem = false;
        var eye_blend = 0.0;
        let is_nemophila = curated_style == 3u && !(fract(g.surface.x) >= 0.45 && fract(g.surface.x) <= 0.88);
        let is_kochia_autumn = curated_style == 3u && fract(g.surface.x) >= 0.65 && fract(g.surface.x) <= 0.88;
        for (var i = 0; i < 5; i = i + 1) {
            let fi = f32(i);
            let h_a = fract(card_rand * (4.7 + fi * 2.31) + fi * 0.37);
            let h_b = fract(card_rand * (8.9 + fi * 1.73) + fi * 0.61);
            let fx_c = (fi - 2.0) * 0.34 + (h_a - 0.5) * 0.18;
            let fy_c = 0.46 + 0.42 * h_b;
            let d = vec2<f32>((u - fx_c) * 1.15, (v - fy_c) * 1.05);
            let r = length(d);
            let ang = atan2(d.y, d.x);
            let star = select(0.64 + 0.36 * cos(5.0 * ang + h_a * 6.283), 0.85 + 0.15 * cos(9.0 * ang), is_kochia_autumn);
            let r_floret = select(0.165, 0.22, is_kochia_autumn) * (0.82 + 0.32 * h_b) * star;
            if (r <= r_floret) {
                hit_petal = true;
                let r_norm = r / max(r_floret, 0.001);
                if (!is_kochia_autumn && r_norm < 0.36) {
                    hit_eye = true;
                    eye_blend = max(eye_blend, 1.0 - r_norm / 0.36);
                }
            }
            if (v < fy_c) {
                let stem_u = mix(fx_c * 0.65, fx_c, v / max(fy_c, 0.05));
                if (abs(u - stem_u) <= 0.022) {
                    hit_stem = true;
                }
            }
        }
        if (hit_petal) {
            var col = mix(petal_deep, petal_tip, clamp(v * 0.85 + 0.15, 0.0, 1.0));
            if (hit_eye) {
                let eye_col = select(vec3<f32>(0.58, 0.44, 0.12), vec3<f32>(0.48, 0.58, 0.76), is_nemophila);
                col = mix(col, eye_col, eye_blend * 0.85);
            }
            return FlowerCardSample(col * mix(0.75, 1.0, root_ao), 0.92, true);
        }
        if (hit_stem) {
            return FlowerCardSample(mix(leaf_dark, leaf_sun, v) * root_ao, 0.05, true);
        }
        return FlowerCardSample(vec3<f32>(0.0), 0.0, false);
    }

    // DEFAULT (family 0): TULIPS / POPPIES / RANUNCULUS / WILDFLOWERS:
    // 3 staggered individual flowers per card — slender green stems, flanking
    // basal leaf blades, and sculpted cupped 3-petal goblets!
    var hit_petal = false;
    var hit_stem = false;
    var cup_v = 0.0;
    var cup_shade = 1.0;
    for (var i = 0; i < 3; i = i + 1) {
        let fi = f32(i);
        let h_i = fract(card_rand * (6.1 + fi * 2.47) + fi * 0.33);
        let base_u = (fi - 1.0) * 0.58 + (h_i - 0.5) * 0.14;
        let lean = (fi - 1.0) * 0.10 + (h_i - 0.5) * 0.14;
        let stalk_h = 0.74 + 0.24 * fract(card_rand * 11.3 + fi * 0.41);
        let cup_h = 0.26 + 0.05 * h_i;
        let cup_base = stalk_h - cup_h;
        if (v <= stalk_h) {
            let tv = v / stalk_h;
            let cx = base_u + lean * tv * tv;
            let du = abs(u - cx);
            if (v >= cup_base) {
                let ct = (v - cup_base) / max(cup_h, 0.05);
                // Rounded chalice belly that flares gently to a 3-petal scalloped rim.
                let scallop = 1.0 + 0.09 * cos((u - cx) * 26.0) * smoothstep(0.55, 1.0, ct);
                let rim_cut = 1.0 - 0.10 * sin(clamp(du / 0.16, 0.0, 1.0) * 6.283) * smoothstep(0.72, 1.0, ct);
                let half_w = 0.155 * sin(clamp(ct * 0.78 + 0.12, 0.0, 1.0) * 3.14159265) * scallop;
                if (du <= half_w && ct <= rim_cut) {
                    hit_petal = true;
                    cup_v = max(cup_v, ct);
                    // Subtle petal-fold shading across the cupped goblet.
                    cup_shade = 0.84 + 0.16 * cos((u - cx) * 18.0);
                }
            } else {
                // Slender green stem + flanking leaf blade at lower half.
                let stem_w = 0.028;
                let leaf_u = cx + select(-1.0, 1.0, (i & 1) == 0) * (0.04 + 0.18 * tv);
                let leaf_w = 0.075 * sin(clamp(v / max(cup_base, 0.1), 0.0, 1.0) * 3.14159265);
                if (du <= stem_w || abs(u - leaf_u) <= leaf_w) {
                    hit_stem = true;
                }
            }
        }
    }
    if (hit_petal) {
        let col = mix(petal_deep, petal_tip, clamp(cup_v * 0.85 + 0.10, 0.0, 1.0)) * cup_shade;
        return FlowerCardSample(col, 0.96, true);
    }
    if (hit_stem) {
        return FlowerCardSample(mix(leaf_dark, leaf_sun, v * 0.90) * root_ao, 0.05, true);
    }
    return FlowerCardSample(vec3<f32>(0.0), 0.0, false);
}

struct LeafSurface { normal: vec3<f32>, tone: f32 };

// Reuse the terrain/tree material atlas: three mip-filtered projections carry
// leaf-clump color and normal relief without new textures or plant geometry.
fn leaf_surface(position: vec3<f32>, normal: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> LeafSurface {
    let footprint = max(length(dx), length(dy));
    let micro_vis = 1.0 - smoothstep(0.6, 2.2, footprint);
    if (micro_vis <= 0.005) {
        return LeafSurface(normal, 1.0);
    }
    let period = 2.0;
    let p = (position + g.material_origin.xyz) / period;
    let pdx = dx / period;
    let pdy = dy / period;
    let squared = normal * normal;
    let raw_w = squared * squared / max(dot(squared, squared), 0.0001);
    let w_trim = max(raw_w - vec3<f32>(0.04), vec3<f32>(0.0));
    let weights = w_trim / max(w_trim.x + w_trim.y + w_trim.z, 1e-5);
    var painted = vec4<f32>(0.0);
    var gradient = vec3<f32>(0.0);
    if (weights.x > 0.0) {
        let tx = textureSampleGrad(leaf_atlas, leaf_sampler, p.yz, 14, pdx.yz, pdy.yz);
        painted += tx * weights.x;
        let gx = (tx.gb - vec2<f32>(0.5)) * 2.0;
        gradient += vec3<f32>(0.0, gx) * weights.x;
    }
    if (weights.y > 0.0) {
        let ty = textureSampleGrad(leaf_atlas, leaf_sampler, p.xz, 14, pdx.xz, pdy.xz);
        painted += ty * weights.y;
        let gy = (ty.gb - vec2<f32>(0.5)) * 2.0;
        gradient += vec3<f32>(gy.x, 0.0, gy.y) * weights.y;
    }
    if (weights.z > 0.0) {
        let tz = textureSampleGrad(leaf_atlas, leaf_sampler, p.xy, 14, pdx.xy, pdy.xy);
        painted += tz * weights.z;
        let gz = (tz.gb - vec2<f32>(0.5)) * 2.0;
        gradient += vec3<f32>(gz, 0.0) * weights.z;
    }
    let relief = gradient - normal * dot(normal, gradient);
    return LeafSurface(
        normalize(normal - relief * (0.45 * micro_vis)),
        1.0 + (painted.r - 0.5) * micro_vis,
    );
}

@fragment
fn fs_flora(in: FloraOut) -> @location(0) vec4<f32> {
    let world_dx = dpdx(in.world_pos);
    let world_dy = dpdy(in.world_pos);
    let uv_dx = dpdx(in.field_uv);
    let uv_dy = dpdy(in.field_uv);
    let footprint_uv = max(length(uv_dx), length(uv_dy));
    let is_flower = in.archetype >= 4u && in.archetype <= 6u;
    let is_flower_canopy = is_flower && in.trellis_uv.y > 1.5;
    let is_flower_card = is_flower && in.card_meta.y > 0.5;
    if (in.archetype <= 3u || in.archetype == 8u) {
        // Canopy swathes stop at the same field/road/building mask as roots.
        // This also prevents adjacent owning cells from drawing each other's
        // enlarged overview representation.
        if (any(in.field_uv < vec2<f32>(0.0)) || any(in.field_uv >= vec2<f32>(1.0))) {
            discard;
        }
        let mask = vec2<u32>(floor(in.field_uv * 16.0));
        if (!coverage_at(flora[in.field_instance], mask.x, mask.y)) {
            discard;
        }
    } else if (is_flower_canopy) {
        if (any(in.field_uv < vec2<f32>(0.0)) || any(in.field_uv >= vec2<f32>(1.0))) {
            discard;
        }
    }
    let noise = pixel_hash(vec2<u32>(floor(in.clip.xy)));
    // Terrain-cut and plant-LOD swaps use the same complementary predicate.
    // Each paired transition is a partition: one side keeps h < a and the
    // other keeps h >= a, so there is no density hole or double-write.
    if (!dither_keeps(in.terrain_fade, noise) || !dither_keeps(in.plant_fade, noise)) {
        discard;
    }

    var n = normalize(in.normal);
    let up = normalize(in.world_pos - g.planet_center.xyz);
    if (in.archetype == 7u || in.archetype == 8u) {
        // Soften managed orchard/vineyard normals upward so crowns read as leafy
        // foliage rather than faceted plastic boxes.
        n = normalize(mix(n, up, 0.28));
    }
    var leaf_tone = 1.0;
    if (in.archetype <= 3u || in.archetype == 8u) {
        let f = flora[in.field_instance];
        let palette = (f.state.w >> 16u) & 0xffu;
        if (in.archetype <= 3u && palette >= 16u && crop_treatment(palette).evergreen && f.state.y >= 2u) {
            let cell_m = 10007557.221 / exp2(f32((f.state.w >> 8u) & 0xffu));
            let p = in.field_uv * cell_m;
            let along = p.x * cos(f.params.x) - p.y * sin(f.params.x);
            let across = -p.x * sin(f.params.x) - p.y * cos(f.params.x);
            let bend = sin((along / 48.0 + bitcast<f32>(f.crop_rows[2])) * 6.28318530718) * 2.2;
            let phase = (across - bend) / bitcast<f32>(f.crop_rows[0]) + bitcast<f32>(f.crop_rows[1]);
            let side = normalize(model_axis_x(f) * sin(f.params.x) + model_axis_z(f) * cos(f.params.x));
            let resolved = 1.0 - smoothstep(0.35, 1.1, footprint_uv * cell_m / bitcast<f32>(f.crop_rows[0]));
            n = normalize(n - side * (fract(phase) - 0.5) * 2.4 * resolved);
        }
        let material = leaf_surface(in.world_pos, n, world_dx, world_dy);
        n = material.normal;
        leaf_tone = material.tone;
    }

    var albedo = in.color * leaf_tone;
    var petal_sss_weight = select(0.0, 1.0, is_flower && in.trellis_uv.y > 0.5);
    let geom_n = n;
    if (is_flower_canopy) {
        let canopy = shade_flower_canopy(
            flora[in.field_instance],
            in.archetype,
            in.field_uv,
            uv_dx,
            uv_dy,
            in.world_pos,
            world_dx,
            world_dy,
            n,
            up,
            noise,
        );
        if (!canopy.keep) {
            discard;
        }
        albedo = canopy.albedo;
        n = canopy.normal;
        petal_sss_weight = canopy.petal_mask;
    } else if (is_flower_card) {
        let card = shade_flower_card(
            flora[in.field_instance],
            in.archetype,
            in.color,
            in.card_uv,
            in.card_meta.x,
            in.card_meta.y > 1.5,
            in.world_pos,
            up,
        );
        if (!card.keep) {
            discard;
        }
        albedo = card.albedo;
        petal_sss_weight = card.petal_mask;
    } else if (is_flower && in.trellis_uv.y > 0.5) {
        // Close-up LOD 0 3D blossom heads match the calibrated canopy pigment
        // palette underneath (lavender spikes, Hitachi Nemophila/Kochia,
        // Shibazakura drifts) so 3D stalks emerge seamlessly out of the carpet.
        let f = flora[in.field_instance];
        let curated_style = (f.state.x >> 16u) & 0xffu;
        let v_petal = clamp(in.trellis_uv.x, 0.0, 1.0);
        if (is_lavender_style(curated_style)) {
            let sage_base = smoothstep(0.34, 0.04, v_petal);
            let lav_grad = mix(vec3<f32>(0.14, 0.06, 0.28), vec3<f32>(0.34, 0.20, 0.52), v_petal);
            albedo = mix(lav_grad, vec3<f32>(0.18, 0.24, 0.15), sage_base * 0.80);
        } else if (curated_style == 3u) {
            let phase = fract(g.surface.x);
            if (phase >= 0.65 && phase <= 0.88) {
                albedo = mix(vec3<f32>(0.22, 0.032, 0.040), vec3<f32>(0.46, 0.075, 0.078), v_petal);
            } else if (phase > 0.45 && phase < 0.65) {
                albedo = mix(vec3<f32>(0.08, 0.20, 0.032), vec3<f32>(0.18, 0.36, 0.052), v_petal);
            } else {
                albedo = mix(vec3<f32>(0.18, 0.40, 0.78), vec3<f32>(0.42, 0.64, 0.94), v_petal);
            }
        } else {
            // Subtle sunlit-tip to shaded-calyx gradient on 3D tulip/poppy/lupin cups.
            albedo *= mix(0.72, 1.12, v_petal);
        }
    }

    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let solar_alt = dot(up, sun_dir);
    let daylight = smoothstep(-0.03, 0.12, solar_alt);
    let lunar_alt = dot(up, moon_dir);
    let moon_horizon = smoothstep(-0.01, 0.025, lunar_alt);
    let moon_phase = g.moon_dir.w;
    let moon_visibility = moon_horizon * moon_phase;
    let sun_height = max(solar_alt, 0.0);
    // Match terrain (`shader.wgsl` / `terrain_baked.wgsl`) LookDev irradiance
    // and cloud-shadow floor so passing cumulus clouds never make flora patches
    // flash dark relative to the surrounding hillside.
    let direct_color = ld.sun_color_intensity.rgb;
    let sky_up = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
    var ambient = mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, sky_up);
    let bf = clamp(dot(n, -sun_dir) * 0.5 + 0.5, 0.0, 1.0);
    ambient += ld.bounce_color.rgb * (0.65 + 0.55 * (bf * bf)) * (1.0 - sky_up * 0.45) * daylight;
    ambient += vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;
    let ndl = max(dot(geom_n, sun_dir), 0.0);
    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w);
    let cloud_floor = mix(0.24, 0.35, local_overcast);
    let raw_cloud = cloud_sunlight(in.world_pos, 1.0, 1.0 - local_overcast);
    let broken_cloud = smoothstep(0.08, 0.94, raw_cloud);
    let shaped_cloud = mix(
        broken_cloud * pow(max(broken_cloud, 1e-5), 0.35),
        raw_cloud,
        local_overcast,
    );
    let cloud_transmission = mix(cloud_floor, 1.0, shaped_cloud);
    let cloud_cool_tint = mix(
        vec3<f32>(0.76, 0.89, 1.12),
        vec3<f32>(1.0),
        smoothstep(0.24, 0.88, cloud_transmission),
    );
    let key_visibility = sun_visibility(in.world_pos, ndl);
    let base_direct = direct_color * cloud_cool_tint * illustrative_diffuse(dot(n, sun_dir))
        * daylight * cloud_transmission * mix(0.08, 1.0, key_visibility);
    let moon = vec3<f32>(0.04, 0.065, 0.13)
        * max(dot(n, moon_dir), 0.0) * moon_visibility;
    if (in.archetype == 8u && in.trellis_uv.y > 0.5) {
        // Woody vine-trunk & cordon underside shading + distance-filtered 2-wire
        // horizontal trellis bands so close vineyard rows read as trained vines.
        let v_row = clamp(in.trellis_uv.x, 0.0, 1.0);
        let under_wood = smoothstep(0.28, 0.02, v_row);
        let bark_tint = vec3<f32>(0.14, 0.095, 0.055);
        albedo = mix(albedo, bark_tint, under_wood * 0.68);
        let side_facing = 1.0 - smoothstep(0.45, 0.85, abs(dot(n, up)));
        let wire_fade = (1.0 - smoothstep(0.012, 0.055, footprint_uv)) * side_facing;
        if (wire_fade > 0.005) {
            let wire_lo = 1.0 - smoothstep(0.012, 0.036, abs(v_row - 0.33));
            let wire_hi = 1.0 - smoothstep(0.012, 0.036, abs(v_row - 0.66));
            let wire_band = max(wire_lo, wire_hi) * wire_fade;
            // Subtle dark tie-in shadow crease immediately below each trellis wire.
            let crease_lo = 1.0 - smoothstep(0.018, 0.065, abs(v_row - 0.30));
            let crease_hi = 1.0 - smoothstep(0.018, 0.065, abs(v_row - 0.63));
            albedo *= 1.0 - max(crease_lo, crease_hi) * 0.24 * wire_fade;
            albedo = mix(albedo, vec3<f32>(0.36, 0.37, 0.39), wire_band * 0.52);
        }
    }
    if (in.archetype <= 3u) {
        let f = flora[in.field_instance];
        let cell_m = 10007557.221 / exp2(f32((f.state.w >> 8u) & 0xffu));
        let spacing = bitcast<f32>(f.crop_rows[0]);
        let local_m = in.field_uv * cell_m;
        let across = -local_m.x * sin(f.params.x) - local_m.y * cos(f.params.x);
        let palette = (f.state.w >> 16u) & 0xffu;
        let tea = palette >= 16u && crop_treatment(palette).evergreen;
        let along = local_m.x * cos(f.params.x) - local_m.y * sin(f.params.x);
        let bend = sin((along / 48.0 + bitcast<f32>(f.crop_rows[2])) * 6.28318530718) * 2.2;
        let row_phase = (across - select(0.0, bend, tea)) / spacing + bitcast<f32>(f.crop_rows[1]);
        let resolved = 1.0 - smoothstep(0.35, 1.1, footprint_uv * cell_m / spacing);
        let row_shade = 0.96 + 0.04 * cos(row_phase * 6.28318530718);
        albedo *= mix(1.0, row_shade, resolved);
        if (tea) {
            // Overlapping hedge glyphs share a field-wide picking alley.
            // Unresolved rows converge to their area mean rather than shimmer.
            let distance_from_row = abs(fract(row_phase) - 0.5);
            if (distance_from_row > mix(0.5, 0.40, resolved)) { discard; }
            albedo *= mix(0.85, 1.0, resolved);
        }
    }
    let drought = clamp(g.weather4.x, 0.0, 1.0);
    // Phenology already carries senescence; weather adds a small straw tint
    // in linear albedo without replacing the authored crop/flower family.
    albedo = mix(albedo, vec3<f32>(0.27383842, 0.17886750, 0.06847817), drought * 0.18);
    var lit = albedo * (ambient + base_direct + moon);
    if (is_flower && petal_sss_weight > 0.01) {
        // Warm backlit translucent petal subsurface scattering & velvety rim glow.
        let view_dir = normalize(-in.world_pos);
        let back_through = pow(max(dot(-view_dir, sun_dir), 0.0), 2.4);
        let petal_wrap = max(dot(-n, sun_dir) * 0.55 + 0.45, 0.0);
        let rim_petal = pow(1.0 - max(dot(n, view_dir), 0.0), 2.0) * max(solar_alt, 0.0);
        let sss_scale = select(0.62, 0.92, !is_flower_canopy) * petal_sss_weight;
        lit += albedo * vec3<f32>(1.26, 1.14, 0.94)
            * direct_color * daylight * cloud_transmission * mix(0.16, 1.0, key_visibility)
            * (back_through * 0.42 + petal_wrap * 0.16 + rim_petal * 0.18) * sss_scale;
    }
    let wet = clamp(g.weather1.x, 0.0, 1.0);
    lit *= mix(1.0, 0.72, wet);
    let snow = clamp(g.weather1.y, 0.0, 1.0) * smoothstep(0.25, 0.8, dot(n, up));
    lit = mix(
        lit,
        vec3<f32>(0.72, 0.80, 0.88)
            * (ambient + base_direct * 0.7),
        snow,
    );

    // Flora is emitted only at fine terrain LODs, before orbital fog fades.
    return vec4<f32>(apply_aerial_perspective(lit, in.world_pos, 0.0), 1.0);
}

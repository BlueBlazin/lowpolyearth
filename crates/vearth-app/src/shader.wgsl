// World surface shader: camera-relative positions, face-id normals resolved
// through the chunk frame basis, per-vertex AO, single sun + sky ambient.

struct Globals {
    view_proj: mat4x4<f32>,
    sun_dir: vec4<f32>,     // ECEF, normalized
    moon_dir: vec4<f32>,    // xyz = ECEF, w = illuminated fraction
    ambient: vec4<f32>,     // rgb = sky ambient, w = exposure
    inv_view_proj: mat4x4<f32>,
    planet_center: vec4<f32>, // xyz = center (camera-relative), w = ground R
    viewport: vec4<f32>,      // xy = pixels, z = tan(fov_y / 2), w = building lights
    sky: vec4<f32>,
    horizon_glow_0: vec4<f32>,
    horizon_glow_1: vec4<f32>,
    weather0: vec4<f32>, // temperature, humidity, visibility, precipitation
    weather1: vec4<f32>, // wetness, snow, cloud coverage, convection
    wind: vec4<f32>,     // east/north/up/gust m/s
    surface: vec4<f32>,  // vegetation phase, sea state, aerosol, quality
    weather2: vec4<f32>, // time, seed phase, camera effects, lightning
    weather3: vec4<f32>, // cloud base/top, sea ice, weather mode
    weather4: vec4<f32>, // drought, turbulence, strike latitude/longitude
    weather5: vec4<f32>, // low/mid/high cloud fraction, optical depth
    weather6: vec4<f32>, // dust fraction, wet fraction, conditional rate, year phase
    wind_low: vec4<f32>,
    wind_mid: vec4<f32>,
    wind_upper: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_to_prev: vec4<f32>,
    temporal: vec4<f32>, // w = simulation seconds since the hour mark
    material_origin: vec4<f32>, // camera ECEF modulo 8192 metres
    aerial_sunward: vec4<f32>,
    aerial_side: vec4<f32>,
    aerial_away: vec4<f32>,
    cloud_drift: vec4<f32>, // xyz wrapped ECEF cloud advection, w history sample cap
};

struct TerrainU {
    model: mat4x4<f32>,     // cell-frame coordinates -> camera-relative ECEF
    bx: vec4<f32>,          // xyz: unit face normal; w: signed X cofactor magnitude
    by: vec4<f32>,          // xyz: unit face normal; w: construction height phase
    bz: vec4<f32>,          // xyz: unit face normal; w: signed Z cofactor magnitude
    fade: vec4<f32>,        // LOD fade, near-tree blend, signed Y cofactor magnitude, pitch
};

struct LandmarkU {
    model: mat4x4<f32>,
    bx: vec4<f32>,
    by: vec4<f32>,
    bz: vec4<f32>,
    fade: vec4<f32>,
    landmark_model: mat4x4<f32>, // tagged landmark coordinates -> camera-relative ECEF
};

// Dedicated 128-byte near-tree record. Trees retain the exact precomputed
// normal frame used by the general surface path, but need none of its
// night-light or calibration-landmark data.
struct TreeU {
    model: mat4x4<f32>,
    bx: vec4<f32>,
    by: vec4<f32>,
    bz: vec4<f32>,
    fade: vec4<f32>,
};

struct SunShadow {
    light_view_proj_0: mat4x4<f32>,
    light_view_proj_1: mat4x4<f32>,
    // x = near end, y = far end, z = near blend start, w = far fade start.
    splits: vec4<f32>,
    // x = inverse resolution, y = shadow strength (0 disables), z/w = receiver bias.
    tuning: vec4<f32>,
    // x = near texel m, y = far texel m, z = inv near depth, w = inv far depth.
    normal_bias: vec4<f32>,
};


@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<storage, read> chunks: array<TerrainU>;
@group(1) @binding(1) var<storage, read> trees: array<TreeU>;
@group(1) @binding(2) var<storage, read> landmark_chunks: array<LandmarkU>;
// Physical material atlas: tone, two signed height derivatives, roughness.
@group(2) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(2) @binding(1) var atlas_samp: sampler;
@group(2) @binding(2) var vehicle_tex: texture_2d_array<f32>;
@group(2) @binding(3) var landscape_noise_tex: texture_2d<f32>;
@group(2) @binding(4) var rock_struct_tex: texture_2d<f32>;
@group(2) @binding(5) var foliage_atlas_tex: texture_2d<f32>;
@group(2) @binding(6) var landscape_slope_tex: texture_2d<f32>;
@group(2) @binding(7) var smooth_samp: sampler;
@group(3) @binding(0) var sun_shadow_tex: texture_depth_2d_array;
@group(3) @binding(1) var sun_shadow_samp: sampler_comparison;
@group(3) @binding(2) var<uniform> sun_shadow: SunShadow;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) face_ao: u32,
    @location(2) rgba: vec4<u32>,
};

struct PlayerVsIn {
    @location(0) pos: vec3<f32>,
    @location(1) face_ao: u32,
    @location(2) rgba: vec4<u32>,
    @location(3) uv: vec2<f32>,
};

struct PackedVsIn {
    @location(0) pos_xy: u32,
    @location(1) pos_z_face: u32,
    @location(2) rgba: vec4<u32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) ao: f32,
    @location(3) world_pos: vec3<f32>, // camera-relative
    @location(4) sample_pitch_m: f32,
    @location(5) fade: f32,
    // x = geodetic construction height, y = emissive (1 = booster flames: skip sun/AO/fog).
    // Packed into one location so `terrain_subweights` stays within <= 15 inter-stage locations.
    @location(6) height_emissive: vec2<f32>,
    // Cell-local position in grid units. Facade aperture masks use the
    // fractional in-plane coordinates of the submitted surface triangles.
    @location(7) local_pos: vec3<f32>,
    @location(8) @interpolate(flat) face_mat: u32,
    // Chunk vertices carry near-tree blend in [0, 1]. Near-tree vertices use
    // -(1 + blend), preserving an unambiguous representation at blend zero.
    @location(9) @interpolate(flat) tree_transition: f32,
    // Base surface normal remains available for shadow bias, snow and wetting;
    // the material normal adds relief only to illumination.
    @location(10) base_normal: vec3<f32>,
    @location(11) @interpolate(flat) tree_lod_alpha: f32,
    @location(12) terrain_subweights: vec4<f32>,
    @location(13) vehicle_uv: vec2<f32>,
    @location(14) terrain_weights: vec4<f32>,
};

struct TreeVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) base_normal: vec3<f32>,
    @location(3) ao: f32,
    @location(4) world_pos: vec3<f32>,
    @location(5) sample_pitch_m: f32,
    @location(6) fade: f32,
    @location(7) @interpolate(flat) face_mat: u32,
    @location(8) @interpolate(flat) tree_transition: f32,
    @location(9) @interpolate(flat) tree_lod_alpha: f32,
    @location(10) card_uv: vec2<f32>,
    @location(11) aerial_trans: vec3<f32>,
    @location(12) aerial_inscatter: vec3<f32>,
};

struct VertexAerialTerms {
    trans: vec3<f32>,
    inscatter: vec3<f32>,
};

fn compute_vertex_aerial(position: vec3<f32>, sample_pitch_m: f32) -> VertexAerialTerms {
    let distance_m = length(position);
    if (distance_m < 0.001) {
        return VertexAerialTerms(vec3<f32>(1.0), vec3<f32>(0.0));
    }
    let visibility = clamp(g.weather0.z, 120.0, 250000.0);
    let dead_zone = 35.0 * smoothstep(3000.0, 18000.0, visibility);
    if (distance_m <= dead_zone) {
        return VertexAerialTerms(vec3<f32>(1.0), vec3<f32>(0.0));
    }
    let planet_r = length(g.planet_center.xyz);
    let observer_height = max(planet_r - g.planet_center.w, 0.0);
    let orbital_fade = 1.0 - smoothstep(250000.0, 420000.0, observer_height);
    let high_alt_pitch_guard = mix(
        1.0,
        clamp((4000.0 - sample_pitch_m) / 3000.0, 0.0, 1.0),
        smoothstep(25000.0, 60000.0, observer_height),
    );
    let coarse_fade = high_alt_pitch_guard * orbital_fade;
    if (coarse_fade <= 0.0) {
        return VertexAerialTerms(vec3<f32>(1.0), vec3<f32>(0.0));
    }
    let observer_up = -g.planet_center.xyz / max(planet_r, 1.0);
    let depth = min(
        aerial_optical_depth_with(position, distance_m, observer_height, observer_up),
        40.0,
    );
    let spectral_w = smoothstep(3500.0, 14000.0, visibility) * ld.sun_color_intensity.w;
    let spectral_k = mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.84, 0.98, 1.24), spectral_w);
    let trans = mix(vec3<f32>(1.0), exp(-spectral_k * depth), coarse_fade);
    let horizon = aerial_haze_color(position / distance_m, observer_up, normalize(g.sun_dir.xyz));
    return VertexAerialTerms(trans, horizon * (vec3<f32>(1.0) - trans));
}

// Authored vertex colours have only 256 possible values per channel. Baking
// the exact IEC 61966-2-1 conversion avoids three power operations for every
// submitted surface vertex without reducing colour precision.
const SRGB_TO_LINEAR: array<f32, 256> = array<f32, 256>(
    0.00000000,
    0.000303526991,
    0.000607053982,
    0.000910580973,
    0.00121410796,
    0.00151763496,
    0.00182116195,
    0.00212468882,
    0.00242821593,
    0.00273174280,
    0.00303526991,
    0.00334653584,
    0.00367650739,
    0.00402471703,
    0.00439144205,
    0.00477695325,
    0.00518151652,
    0.00560539169,
    0.00604883302,
    0.00651209056,
    0.00699541019,
    0.00749903219,
    0.00802319311,
    0.00856812578,
    0.00913405884,
    0.00972121768,
    0.0103298230,
    0.0109600937,
    0.0116122449,
    0.0122864880,
    0.0129830325,
    0.0137020834,
    0.0144438436,
    0.0152085144,
    0.0159962941,
    0.0168073755,
    0.0176419541,
    0.0185002200,
    0.0193823613,
    0.0202885624,
    0.0212190095,
    0.0221738853,
    0.0231533665,
    0.0241576321,
    0.0251868591,
    0.0262412224,
    0.0273208916,
    0.0284260400,
    0.0295568351,
    0.0307134446,
    0.0318960324,
    0.0331047662,
    0.0343398079,
    0.0356013142,
    0.0368894488,
    0.0382043719,
    0.0395462364,
    0.0409151986,
    0.0423114114,
    0.0437350310,
    0.0451862030,
    0.0466650873,
    0.0481718257,
    0.0497065671,
    0.0512694567,
    0.0528606474,
    0.0544802770,
    0.0561284907,
    0.0578054301,
    0.0595112368,
    0.0612460524,
    0.0630100146,
    0.0648032650,
    0.0666259378,
    0.0684781671,
    0.0703600943,
    0.0722718537,
    0.0742135718,
    0.0761853829,
    0.0781874210,
    0.0802198201,
    0.0822827071,
    0.0843762085,
    0.0865004584,
    0.0886555836,
    0.0908417106,
    0.0930589661,
    0.0953074694,
    0.0975873470,
    0.0998987257,
    0.102241732,
    0.104616486,
    0.107023105,
    0.109461710,
    0.111932427,
    0.114435375,
    0.116970666,
    0.119538426,
    0.122138776,
    0.124771819,
    0.127437681,
    0.130136475,
    0.132868320,
    0.135633335,
    0.138431609,
    0.141263291,
    0.144128472,
    0.147027269,
    0.149959788,
    0.152926147,
    0.155926466,
    0.158960834,
    0.162029371,
    0.165132195,
    0.168269396,
    0.171441108,
    0.174647406,
    0.177888423,
    0.181164250,
    0.184474990,
    0.187820777,
    0.191201687,
    0.194617838,
    0.198069319,
    0.201556250,
    0.205078736,
    0.208636865,
    0.212230757,
    0.215860501,
    0.219526201,
    0.223227963,
    0.226965874,
    0.230740055,
    0.234550580,
    0.238397568,
    0.242281124,
    0.246201321,
    0.250158280,
    0.254152089,
    0.258182853,
    0.262250662,
    0.266355604,
    0.270497799,
    0.274677306,
    0.278894275,
    0.283148736,
    0.287440836,
    0.291770637,
    0.296138257,
    0.300543785,
    0.304987311,
    0.309468925,
    0.313988715,
    0.318546772,
    0.323143214,
    0.327778101,
    0.332451522,
    0.337163627,
    0.341914415,
    0.346704066,
    0.351532608,
    0.356400132,
    0.361306787,
    0.366252601,
    0.371237695,
    0.376262128,
    0.381326020,
    0.386429429,
    0.391572475,
    0.396755219,
    0.401977777,
    0.407240212,
    0.412542611,
    0.417885065,
    0.423267663,
    0.428690493,
    0.434153646,
    0.439657182,
    0.445201188,
    0.450785786,
    0.456411034,
    0.462076992,
    0.467783809,
    0.473531485,
    0.479320168,
    0.485149950,
    0.491020858,
    0.496932983,
    0.502886474,
    0.508881330,
    0.514917672,
    0.520995557,
    0.527115107,
    0.533276379,
    0.539479494,
    0.545724452,
    0.552011430,
    0.558340371,
    0.564711511,
    0.571124852,
    0.577580452,
    0.584078431,
    0.590618849,
    0.597201765,
    0.603827357,
    0.610495567,
    0.617206573,
    0.623960376,
    0.630757153,
    0.637596846,
    0.644479692,
    0.651405632,
    0.658374846,
    0.665387273,
    0.672443151,
    0.679542482,
    0.686685324,
    0.693871737,
    0.701101899,
    0.708375752,
    0.715693474,
    0.723055124,
    0.730460763,
    0.737910390,
    0.745404184,
    0.752942204,
    0.760524511,
    0.768151164,
    0.775822222,
    0.783537805,
    0.791297913,
    0.799102724,
    0.806952238,
    0.814846575,
    0.822785735,
    0.830769897,
    0.838799000,
    0.846873224,
    0.854992628,
    0.863157213,
    0.871367097,
    0.879622400,
    0.887923121,
    0.896269381,
    0.904661179,
    0.913098633,
    0.921581864,
    0.930110872,
    0.938685715,
    0.947306514,
    0.955973327,
    0.964686275,
    0.973445296,
    0.982250571,
    0.991102099,
    1.00000000,
);

fn srgb_to_linear_u8(c: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(
        SRGB_TO_LINEAR[c.r],
        SRGB_TO_LINEAR[c.g],
        SRGB_TO_LINEAR[c.b],
    );
}

fn cascade_sun_visibility(
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    ndl: f32,
    cascade: u32,
    taps: u32,
    pixel: vec2<u32>,
) -> f32 {
    var light_view_proj = sun_shadow.light_view_proj_0;
    if (cascade == 1u) {
        light_view_proj = sun_shadow.light_view_proj_1;
    }
    let texel_m = select(sun_shadow.normal_bias.x, sun_shadow.normal_bias.y, cascade == 1u);
    let inv_depth = select(sun_shadow.normal_bias.z, sun_shadow.normal_bias.w, cascade == 1u);
    let sin_slope = sqrt(max(1.0 - ndl * ndl, 0.0));
    let normal_offset = min(
        texel_m * (0.55 + 1.25 * sin_slope),
        select(2.2, 5.5, cascade == 1u),
    );
    let receiver_pos = world_pos + geom_n * normal_offset;
    let projected = light_view_proj * vec4<f32>(receiver_pos, 1.0);
    let uv = projected.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (projected.z <= 0.0 || projected.z >= 1.0
        || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return 1.0;
    }
    let bias_scale = select(1.0, 1.35, cascade == 1u);
    let depth_bias = select(
        (sun_shadow.tuning.z + sun_shadow.tuning.w * (1.0 - ndl)) * bias_scale,
        (0.30 + 0.50 * (1.0 - ndl)) * inv_depth,
        inv_depth > 0.0,
    );
    let reference = projected.z - depth_bias;
    var visibility: f32;
    if (taps <= 1u) {
        visibility = textureSampleCompare(
            sun_shadow_tex, sun_shadow_samp, uv, i32(cascade), reference,
        );
    } else {
        // Interleaved-gradient-noise rotated opposing 2-tap Poisson pair
        // (2 taps * hardware 2x2 PCF; TAA temporally resolves smooth penumbras
        // at half the shadow texture ops of 4-tap PCF).
        let ign = fract(52.9829189 * fract(dot(vec2<f32>(pixel), vec2<f32>(0.06711056, 0.00583715))));
        let angle = ign * 6.28318530718;
        let ca = cos(angle);
        let sa = sin(angle);
        let radius = sun_shadow.tuning.x * select(1.95, 2.85, cascade == 1u);
        let rot = vec2<f32>(0.55 * ca, 0.55 * sa) * radius;
        let s0 = textureSampleCompare(
            sun_shadow_tex, sun_shadow_samp, clamp(uv + rot, vec2<f32>(0.001), vec2<f32>(0.999)),
            i32(cascade), reference,
        );
        let s1 = textureSampleCompare(
            sun_shadow_tex, sun_shadow_samp, clamp(uv - rot, vec2<f32>(0.001), vec2<f32>(0.999)),
            i32(cascade), reference,
        );
        visibility = (s0 + s1) * 0.5;
    }
    // Reduce obstruction contrast without changing fully sunlit surfaces.
    return mix(1.0, visibility, sun_shadow.tuning.y);
}

fn sun_visibility(world_pos: vec3<f32>, geom_n: vec3<f32>, ndl: f32, pixel: vec2<u32>) -> f32 {
    if (sun_shadow.tuning.y <= 0.0 || ndl <= 0.0) {
        return 1.0;
    }
    let distance_m = length(world_pos);
    if (distance_m >= sun_shadow.splits.y) {
        return 1.0;
    }
    // Distance-tiered PCF: 2-tap IGN-rotated PCF (<1800 m), 1-tap hardware 2x2 far.
    let taps = select(1u, 2u, distance_m < 1800.0);
    var visibility: f32;
    if (distance_m < sun_shadow.splits.z) {
        visibility = cascade_sun_visibility(world_pos, geom_n, ndl, 0u, taps, pixel);
    } else if (distance_m < sun_shadow.splits.x) {
        let cascade_blend = smoothstep(sun_shadow.splits.z, sun_shadow.splits.x, distance_m);
        let v0 = cascade_sun_visibility(world_pos, geom_n, ndl, 0u, taps, pixel);
        let v1 = cascade_sun_visibility(world_pos, geom_n, ndl, 1u, taps, pixel);
        visibility = mix(v0, v1, cascade_blend);
    } else {
        visibility = cascade_sun_visibility(world_pos, geom_n, ndl, 1u, taps, pixel);
    }
    if (distance_m >= sun_shadow.splits.w) {
        let fade = smoothstep(sun_shadow.splits.w, sun_shadow.splits.y, distance_m);
        return mix(visibility, 1.0, fade);
    }
    return visibility;
}

const TERRAIN_SLOPE_LEVELS: array<f32, 8> = array<f32, 8>(
    0.0, 0.125, 0.25, 0.4, 0.6, 0.9, 1.3, 2.0,
);

fn terrain_slope_component(nibble: u32) -> f32 {
    let signed = i32(nibble) - 7;
    let magnitude = TERRAIN_SLOPE_LEVELS[u32(abs(signed))];
    return select(magnitude, -magnitude, signed < 0);
}

fn terrain_lighting_normal(
    encoded: u32,
    model: mat4x4<f32>,
    geometric: vec3<f32>,
) -> vec3<f32> {
    if (encoded == 255u) {
        return geometric;
    }
    let slope_x = terrain_slope_component(encoded & 15u);
    let slope_z = terrain_slope_component((encoded >> 4u) & 15u);
    // The encoded derivatives live in cell-grid coordinates. Building
    // tangents from the model columns preserves anisotropic scale and the
    // intentionally skewed cube-sphere horizontal basis exactly.
    let tangent_x = model[0].xyz + model[1].xyz * slope_x;
    let tangent_z = model[2].xyz + model[1].xyz * slope_z;
    return normalize(cross(tangent_z, tangent_x));
}

// Explicit normals share the packed material/AO payload. Cofactors
// transform their normals correctly through the skewed cube-sphere frame.
fn surface_normal(payload: u32, model: mat4x4<f32>, fallback: vec3<f32>) -> vec3<f32> {
    if ((payload & 0x80000000u) == 0u) { return fallback; }
    let p = vec2<f32>(f32((payload >> 16u) & 127u), f32((payload >> 23u) & 127u))
        * (2.0 / 127.0) - vec2<f32>(1.0);
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    let cofactor_normal = cross(model[1].xyz, model[2].xyz) * n.x
        + cross(model[2].xyz, model[0].xyz) * n.y
        + cross(model[0].xyz, model[1].xyz) * n.z;
    let determinant = dot(model[0].xyz, cross(model[1].xyz, model[2].xyz));
    // The inverse transpose retains the determinant sign for reflected
    // transforms; omitting it points their lit surfaces inward.
    return normalize(cofactor_normal) * select(1.0, -1.0, determinant < 0.0);
}

// World-frame directions already occupy this record. Their cofactor
// magnitudes and pitch are immutable and supplied in its spare scalar lanes.
fn world_surface_normal(
    payload: u32,
    bx: vec4<f32>, by: vec4<f32>, bz: vec4<f32>, y_weight: f32,
    fallback: vec3<f32>,
) -> vec3<f32> {
    if ((payload & 0x80000000u) == 0u) { return fallback; }
    let p = vec2<f32>(f32((payload >> 16u) & 127u), f32((payload >> 23u) & 127u))
        * (2.0 / 127.0) - vec2<f32>(1.0);
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(bx.xyz * (n.x * bx.w) + by.xyz * (n.y * y_weight)
        + bz.xyz * (n.z * bz.w));
}

// Face 6 is reserved for source terrain tops. Its AO lane carries the
// physical family while bits 13..=14 carry the 2-bit corner sub-biome.
fn terrain_corner_weights(payload: u32) -> vec4<f32> {
    var weights = vec4<f32>(0.0);
    if ((payload & 0x80000007u) == 0x80000006u) {
        weights[(payload >> 3u) & 3u] = 1.0;
    }
    return weights;
}

fn terrain_corner_subweights(payload: u32) -> vec4<f32> {
    var subweights = vec4<f32>(0.0);
    if ((payload & 0x80000007u) == 0x80000006u) {
        subweights[(payload >> 13u) & 3u] = 1.0;
    }
    return subweights;
}

fn surface_vertex(
    pos: vec3<f32>,
    face_ao: u32,
    rgba: vec4<u32>,
    chunk_index: u32,
    terrain_vertex: bool,
) -> VsOut {
    return surface_vertex_with_height(pos, face_ao, rgba, chunk_index, terrain_vertex, true);
}

fn surface_vertex_with_height(
    pos: vec3<f32>,
    face_ao: u32,
    rgba: vec4<u32>,
    chunk_index: u32,
    terrain_vertex: bool,
    compute_roof_height: bool,
) -> VsOut {
    var out: VsOut;
    let c = chunks[chunk_index];
    let landmark_tag = 128u << 5u;
    let world = c.model * vec4<f32>(pos, 1.0);
    out.clip = g.view_proj * world;
    out.world_pos = world.xyz;
    out.sample_pitch_m = c.fade.w;
    if !terrain_vertex { out.sample_pitch_m = length(c.model[0].xyz); }
    let face = face_ao & 7u;
    let water_context = ((face_ao >> 5u) & 127u) == 1u && ((face_ao >> 13u) & 3u) != 0u;
    var n: vec3<f32>;
    switch face {
        case 0u: { n = c.bx.xyz; }
        case 1u: { n = -c.bx.xyz; }
        case 2u: { n = c.by.xyz; }
        case 3u: { n = -c.by.xyz; }
        case 4u: { n = c.bz.xyz; }
        default: { n = -c.bz.xyz; }
    }
    if terrain_vertex {
        n = world_surface_normal(face_ao, c.bx, c.by, c.bz, c.fade.z, n);
    } else {
        n = surface_normal(face_ao, c.model, n);
    }
    out.normal = n;
    if terrain_vertex && !water_context && (face_ao & 0x80000000u) == 0u {
        out.normal = terrain_lighting_normal(rgba.a, c.model, n);
    }
    out.base_normal = out.normal;
    out.terrain_weights = terrain_corner_weights(face_ao);
    out.terrain_subweights = terrain_corner_subweights(face_ao);
    out.ao = select(f32((face_ao >> 3u) & 3u) / 3.0, 1.0,
        dot(out.terrain_weights, vec4<f32>(1.0)) > 0.0);
    // Tints are authored in sRGB; all lighting is linear.
    out.color = srgb_to_linear_u8(rgba.rgb);
    out.fade = c.fade.x;
    var emissive_val = select(select(0.0, 1.0, rgba.a < 128u), 0.0, terrain_vertex);
    out.local_pos = pos;
    var constr_h = 0.0;
    out.vehicle_uv = vec2<f32>(0.0);
    if water_context {
        emissive_val = 0.0;
    }
    let construction_id = (face_ao >> 5u) & 127u;
    if ((construction_id >= 81u && construction_id <= 93u) || (construction_id >= 103u && construction_id <= 118u) || construction_id == 119u) {
        // These roof layers always replace height-based UVs with world-position
        // UVs before sampling in construction_material. Wall courses retain
        // their exact geodetic height; the reference path computes both.
        let roof = construction_id == 85u || construction_id == 86u || construction_id == 88u
            || construction_id == 90u || construction_id == 91u || construction_id == 92u;
        if (compute_roof_height || !roof) {
            constr_h = construction_height(pos, c.model, c.by.w);
        }
    }
    out.height_emissive = vec2<f32>(constr_h, emissive_val);
    out.face_mat = face_ao & ~landmark_tag;
    out.tree_transition = c.fade.y;
    out.tree_lod_alpha = 1.0;
    return out;
}

fn landmark_vertex(pos: vec3<f32>, face_ao: u32, rgba: vec4<u32>, chunk_index: u32) -> VsOut {
    var out: VsOut;
    let c = landmark_chunks[chunk_index];
    let landmark_tag = 128u << 5u;
    let is_landmark = (face_ao & landmark_tag) != 0u;
    let water_context = !is_landmark && ((face_ao >> 5u) & 127u) == 1u
        && ((face_ao >> 13u) & 3u) != 0u;
    var world = c.model * vec4<f32>(pos, 1.0);
    var sample_pitch_m = length(c.model[0].xyz);
    var bx = c.bx.xyz;
    var by = c.by.xyz;
    var bz = c.bz.xyz;
    // Only the rare tagged vertices enter this branch. Ordinary chunks use
    // surface_vertex and never fetch or evaluate the landmark transform.
    if (is_landmark) {
        world = c.landmark_model * vec4<f32>(pos, 1.0);
        sample_pitch_m = length(c.landmark_model[0].xyz);
        bx = normalize(c.landmark_model[0].xyz);
        by = normalize(c.landmark_model[1].xyz);
        bz = normalize(c.landmark_model[2].xyz);
    }
    out.clip = g.view_proj * world;
    out.world_pos = world.xyz;
    out.sample_pitch_m = sample_pitch_m;
    let face = face_ao & 7u;
    var n: vec3<f32>;
    switch face {
        case 0u: { n = bx; }
        case 1u: { n = -bx; }
        case 2u: { n = by; }
        case 3u: { n = -by; }
        case 4u: { n = bz; }
        default: { n = -bz; }
    }
    var normal_model = c.model;
    if (is_landmark) { normal_model = c.landmark_model; }
    n = surface_normal(face_ao, normal_model, n);
    out.normal = n;
    if !is_landmark && !water_context && (face_ao & 0x80000000u) == 0u {
        out.normal = terrain_lighting_normal(rgba.a, c.model, n);
    }
    out.base_normal = out.normal;
    out.terrain_weights = terrain_corner_weights(face_ao);
    out.terrain_subweights = terrain_corner_subweights(face_ao);
    out.ao = select(f32((face_ao >> 3u) & 3u) / 3.0, 1.0,
        dot(out.terrain_weights, vec4<f32>(1.0)) > 0.0);
    out.color = srgb_to_linear_u8(rgba.rgb);
    out.fade = c.fade.x;
    // Cell terrain uses alpha for its macro normal, while the tagged authored
    // landmark retains the existing alpha/emission convention.
    let lm_emissive = select(0.0, select(0.0, 1.0, rgba.a < 128u), is_landmark);
    out.local_pos = pos;
    var lm_constr_h = 0.0;
    out.vehicle_uv = vec2<f32>(0.0);
    let construction_id = (face_ao >> 5u) & 127u;
    if ((construction_id >= 81u && construction_id <= 93u) || (construction_id >= 103u && construction_id <= 118u) || construction_id == 119u) {
        lm_constr_h = construction_height(pos, c.model, c.by.w);
    }
    out.height_emissive = vec2<f32>(lm_constr_h, lm_emissive);
    out.face_mat = face_ao & ~landmark_tag;
    out.tree_transition = c.fade.y;
    out.tree_lod_alpha = 1.0;
    return out;
}

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) chunk_index: u32) -> VsOut {
    return surface_vertex(in.pos, in.face_ao, in.rgba, chunk_index, true);
}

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

@vertex
fn vs_player(in: PlayerVsIn, @builtin(instance_index) chunk_index: u32) -> VsOut {
    var out = surface_vertex(in.pos, in.face_ao, in.rgba, chunk_index, false);
    let mat_id = (in.face_ao >> 5u) & 255u;
    if (mat_id >= 22u && mat_id < 66u && in.rgba.a < 255u) {
        out.height_emissive.y = 0.0;
        out.vehicle_uv = decode_foliage_card_uv(in.rgba.a);
        out.ao = f32((in.rgba.a >> 6u) & 3u) / 3.0;
        out.face_mat = out.face_mat | (1u << 13u);
    } else {
        out.vehicle_uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    }
    return out;
}

@vertex
fn vs_landmark(in: VsIn, @builtin(instance_index) chunk_index: u32) -> VsOut {
    return landmark_vertex(in.pos, in.face_ao, in.rgba, chunk_index);
}

fn tree_vertex(pos: vec3<f32>, face_ao: u32, rgba: vec4<u32>, tree_index: u32) -> TreeVsOut {
    var out: TreeVsOut;
    let t = trees[tree_index];
    var world = t.model * vec4<f32>(pos, 1.0);
    // Unified phase-coherent canopy wind sway matching tree_impostor.wgsl & ground cover.
    let wind_len = length(g.wind.xy);
    let wind_strength = clamp(wind_len + g.wind.w * 0.35, 0.0, 18.0);
    let height_frac = clamp(pos.y / 12.0, 0.0, 1.25);
    if (wind_strength > 0.05 && height_frac > 0.04) {
        let up_t = normalize(t.by.xyz);
        let pole_t = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up_t.z) > 0.92);
        let east_t = normalize(cross(pole_t, up_t));
        let north_t = cross(up_t, east_t);
        let wind_vec = east_t * g.wind.x + north_t * g.wind.y;
        let wind_dir = select(
            east_t * 0.8 + north_t * 0.6,
            wind_vec / max(wind_len, 1e-4),
            wind_len > 0.05,
        );
        let root_m = t.model[3].xyz + g.material_origin.xyz;
        let root_phase = dot(root_m, wind_dir) * 0.08 + dot(root_m, cross(up_t, wind_dir)) * 0.03;
        let h2 = height_frac * height_frac;
        let sway = sin(g.temporal.w * 1.4 + root_phase) * wind_strength * 0.025 * h2;
        let cross_sway = cos(g.temporal.w * 2.1 + root_phase * 1.37) * wind_strength * 0.008 * h2;
        world = vec4<f32>(world.xyz + wind_dir * sway + cross(up_t, wind_dir) * cross_sway, 1.0);
    }
    out.clip = g.view_proj * world;
    out.world_pos = world.xyz;
    out.sample_pitch_m = length(t.model[0].xyz) * t.fade.w;
    let face = face_ao & 7u;
    var n: vec3<f32>;
    switch face {
        case 0u: { n = t.bx.xyz; }
        case 1u: { n = -t.bx.xyz; }
        case 2u: { n = t.by.xyz; }
        case 3u: { n = -t.by.xyz; }
        case 4u: { n = t.bz.xyz; }
        default: { n = -t.bz.xyz; }
    }
    n = surface_normal(face_ao, t.model, n);
    out.normal = n;
    out.base_normal = n;
    out.ao = f32((face_ao >> 3u) & 3u) / 3.0;
    out.color = srgb_to_linear_u8(rgba.rgb) * t.fade.z;
    out.fade = t.fade.x;
    let mat_id = (face_ao >> 5u) & 255u;
    let is_foliage_card = mat_id >= 22u && mat_id < 66u && rgba.a < 255u;
    out.card_uv = select(vec2<f32>(0.0), decode_foliage_card_uv(rgba.a), is_foliage_card);
    if (is_foliage_card) {
        out.ao = f32((rgba.a >> 6u) & 3u) / 3.0;
    }
    out.face_mat = (face_ao & ~(128u << 5u)) | select(0u, 1u << 13u, is_foliage_card);
    out.tree_transition = -(1.0 + t.fade.y);
    out.tree_lod_alpha = t.bx.w;
    let aerial = compute_vertex_aerial(out.world_pos, out.sample_pitch_m);
    out.aerial_trans = aerial.trans;
    out.aerial_inscatter = aerial.inscatter;
    return out;
}

@vertex
fn vs_tree(in: VsIn, @builtin(instance_index) tree_index: u32) -> TreeVsOut {
    return tree_vertex(in.pos, in.face_ao, in.rgba, tree_index);
}

fn unpack_fixed_i16(value: u32) -> f32 {
    // Shift the selected 16-bit lane into the sign position, bitcast, then
    // arithmetic-shift it back before decoding signed 8.8 fixed point.
    return f32(bitcast<i32>(value << 16u) >> 16) * (1.0 / 256.0);
}

fn packed_surface_normal(in: PackedVsIn) -> bool {
    return (in.pos_z_face & 0x80000000u) != 0u;
}

fn unpack_fixed_i14(value: u32) -> f32 {
    return f32(bitcast<i32>(value << 18u) >> 18) * (1.0 / 64.0);
}

fn unpack_packed_position(in: PackedVsIn) -> vec3<f32> {
    if (packed_surface_normal(in)) {
        return vec3<f32>(
            unpack_fixed_i14(in.pos_xy),
            unpack_fixed_i14(in.pos_xy >> 14u),
            unpack_fixed_i14(in.pos_z_face),
        );
    }
    return vec3<f32>(
        unpack_fixed_i16(in.pos_xy),
        unpack_fixed_i16(in.pos_xy >> 16u),
        unpack_fixed_i16(in.pos_z_face),
    );
}

fn unpack_packed_face(in: PackedVsIn) -> u32 {
    if (packed_surface_normal(in)) {
        let normal = (in.pos_xy >> 28u)
            | (((in.pos_z_face >> 27u) & 15u) << 4u)
            | ((in.rgba.a & 63u) << 8u);
        return ((in.pos_z_face >> 14u) & 0x1fffu) | ((in.rgba.a >> 6u) << 13u)
            | (normal << 16u) | 0x80000000u;
    }
    return in.pos_z_face >> 16u;
}

fn unpack_packed_rgba(in: PackedVsIn) -> vec4<u32> {
    return vec4<u32>(in.rgba.rgb, select(in.rgba.a, 255u, packed_surface_normal(in)));
}

@vertex
fn vs_packed(in: PackedVsIn, @builtin(instance_index) chunk_index: u32) -> VsOut {
    return surface_vertex(
        unpack_packed_position(in), unpack_packed_face(in), unpack_packed_rgba(in), chunk_index, true,
    );
}

@vertex
fn vs_packed_landmark(in: PackedVsIn, @builtin(instance_index) chunk_index: u32) -> VsOut {
    return landmark_vertex(
        unpack_packed_position(in), unpack_packed_face(in), unpack_packed_rgba(in), chunk_index,
    );
}

fn pixel_hash(pixel: vec2<u32>) -> f32 {
    // A compact integer avalanche avoids directional screen-space patterns.
    var h = pixel.x * 1664525u + pixel.y * 1013904223u + 0x9e3779b9u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Analytic soft transitions keep a readable core shadow and a broad lit
// region while retaining the material normal's response to moving sunlight.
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

struct MaterialSample {
    tone: f32,
    normal: vec3<f32>,
    roughness: f32,
};

fn material_hash(value: u32) -> u32 {
    var x = value;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn material_cell_noise(cell: vec3<i32>) -> f32 {
    // The field repeats only with the camera's 8192 m origin. Modulo-32
    // addressing keeps the pattern continuous when that origin wraps.
    let wrapped = vec3<u32>(cell & vec3<i32>(31));
    return f32(material_hash(wrapped.x + wrapped.y * 32u + wrapped.z * 1024u) & 65535u)
        / 65535.0;
}

fn material_selector(position_m: vec3<f32>) -> f32 {
    let p = position_m / 256.0;
    let cell = vec3<i32>(floor(p));
    let f = fract(p);
    let w = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let low = mix(mix(material_cell_noise(cell), material_cell_noise(cell + vec3<i32>(1, 0, 0)), w.x),
        mix(material_cell_noise(cell + vec3<i32>(0, 1, 0)), material_cell_noise(cell + vec3<i32>(1, 1, 0)), w.x), w.y);
    let high = mix(mix(material_cell_noise(cell + vec3<i32>(0, 0, 1)), material_cell_noise(cell + vec3<i32>(1, 0, 1)), w.x),
        mix(material_cell_noise(cell + vec3<i32>(0, 1, 1)), material_cell_noise(cell + vec3<i32>(1, 1, 1)), w.x), w.y);
    return mix(low, high, w.z) * 7.0;
}

fn material_offset(index: u32) -> vec2<f32> {
    let h = material_hash(index + 1879u);
    return vec2<f32>(f32(h & 65535u), f32(h >> 16u)) / 65536.0;
}

fn varied_material(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, layer: u32, selector: f32) -> vec4<f32> {
    let index = u32(floor(selector));
    let blend = smoothstep(0.15, 0.85, fract(selector));
    // Translation leaves height derivatives in the same basis. Explicit
    // texture gradients prevent the changing offset index from selecting a
    // coarse mip at a blend boundary, including inside the endpoint branches.
    // The RGBA8Unorm atlas is finite, so a zero-weight endpoint contributes
    // nothing and its texture sample can be omitted.
    if (blend <= 0.0) {
        return textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index), i32(layer), dx, dy);
    }
    if (blend >= 1.0) {
        return textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index + 1u), i32(layer), dx, dy);
    }
    let a = textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index), i32(layer), dx, dy);
    let b = textureSampleGrad(atlas_tex, atlas_samp, uv + material_offset(index + 1u), i32(layer), dx, dy);
    return mix(a, b, blend);
}

fn sample_material(position_m: vec3<f32>, normal: vec3<f32>, layer: u32,
                   period_m: f32, detail: f32) -> MaterialSample {
    return sample_material_grad(position_m, normal, layer, period_m, detail,
        dpdx(position_m), dpdy(position_m));
}

fn sample_material_grad(position_m: vec3<f32>, normal: vec3<f32>, layer: u32,
                        period_m: f32, detail: f32, world_dx: vec3<f32>,
                        world_dy: vec3<f32>) -> MaterialSample {
    if (detail <= 0.0) { return MaterialSample(0.0, normal, 1.0); }
    // Unit paving keeps one world-anchored bond. Crossfading arbitrary tile
    // offsets would double the joints and make slabs slide across the surface.
    var selector = 0.0;
    if (layer < 39u || layer == 42u || layer > 44u) {
        selector = material_selector(position_m);
    }
    return sample_material_selected_grad(position_m, normal, layer, period_m, detail,
        world_dx, world_dy, selector);
}

fn sample_material_selected_grad(position_m: vec3<f32>, normal: vec3<f32>, layer: u32,
                                 period_m: f32, detail: f32, world_dx: vec3<f32>,
                                 world_dy: vec3<f32>, selector: f32) -> MaterialSample {
    var p = position_m / period_m;
    if (layer >= 39u && layer <= 44u && layer != 42u) {
        // Reduce the repeated bond before adding its fractional atlas offset.
        // Otherwise large UVs round that offset differently at origin wraps.
        // Explicit derivatives retain the same filtering across tile seams.
        p = fract(p);
    }
    let pixel_dx = world_dx / period_m;
    let pixel_dy = world_dy / period_m;
    let squared = normal * normal;
    let raw_w = squared * squared / max(dot(squared, squared), 1e-5);
    let w_trim = max(raw_w - vec3<f32>(0.04), vec3<f32>(0.0));
    let weights = w_trim / max(w_trim.x + w_trim.y + w_trim.z, 1e-5);
    var painted = vec4<f32>(0.0);
    var gradient = vec3<f32>(0.0);
    let inv_grad = 4.0 / period_m;
    // Blending height gradients in the tangent plane avoids the opposing-axis
    // seams of ordinary triplanar normal-vector blending (Mikkelsen, JCGT 2020).
    if (weights.x > 0.0) {
        let x = varied_material(p.yz, pixel_dx.yz, pixel_dy.yz, layer, selector);
        painted += x * weights.x;
        let dx = (x.gb - vec2<f32>(0.5)) * inv_grad;
        gradient += vec3<f32>(0.0, dx) * weights.x;
    }
    if (weights.y > 0.0) {
        let y = varied_material(p.xz, pixel_dx.xz, pixel_dy.xz, layer, selector);
        painted += y * weights.y;
        let dy = (y.gb - vec2<f32>(0.5)) * inv_grad;
        gradient += vec3<f32>(dy.x, 0.0, dy.y) * weights.y;
    }
    if (weights.z > 0.0) {
        let z = varied_material(p.xy, pixel_dx.xy, pixel_dy.xy, layer, selector);
        painted += z * weights.z;
        let dz = (z.gb - vec2<f32>(0.5)) * inv_grad;
        gradient += vec3<f32>(dz, 0.0) * weights.z;
    }
    let tangent_gradient = gradient - normal * dot(normal, gradient);
    var result: MaterialSample;
    result.tone = ((painted.r - 0.5) * 1.4 + (selector / 7.0 - 0.5) * 0.12) * detail;
    result.normal = normalize(normal - tangent_gradient * (1.5 * detail));
    result.roughness = painted.a;
    return result;
}

struct VehicleMaterial {
    roughness: f32,
    metallic: f32,
    reflectance: f32,
    clearcoat: f32,
    emission: f32,
};

// Vehicle ids belong to transient authored meshes, outside persistent terrain
// and construction semantics. Panel boundaries and bevels come from geometry;
// these surfaces do not inherit the world's stone/grain atlas.
fn vehicle_material(material_id: u32) -> VehicleMaterial {
    switch material_id {
        case 97u, 102u: { return VehicleMaterial(0.30, 1.0, 0.04, 0.0, 0.0); }
        case 98u: { return VehicleMaterial(0.72, 0.0, 0.035, 0.0, 0.0); }
        case 99u: { return VehicleMaterial(0.16, 0.0, 0.055, 0.0, 0.0); }
        case 100u: { return VehicleMaterial(0.40, 0.0, 0.04, 0.0, 3.6); }
        case 101u: { return VehicleMaterial(0.40, 0.0, 0.04, 0.0, 2.1); }
        default: { return VehicleMaterial(0.36, 0.0, 0.04, 0.32, 0.0); }
    }
}

fn vehicle_fresnel(f0: vec3<f32>, cosine: f32) -> vec3<f32> {
    let g1 = 1.0 - clamp(cosine, 0.0, 1.0);
    let g2 = g1 * g1;
    let grazing = g2 * g2 * g1;
    return f0 + (vec3<f32>(1.0) - f0) * grazing;
}

fn vehicle_specular_lobe(roughness: f32, normal_variance: f32,
                        ndv: f32, ndl: f32, ndh: f32) -> f32 {
    // GGX distribution with correlated Smith visibility. Unresolved normal
    // variance broadens the lobe before evaluation, keeping small bevels stable.
    let r2 = roughness * roughness;
    let alpha_squared = clamp(r2 * r2 + normal_variance, 0.0005, 1.0);
    let denominator = ndh * ndh * (alpha_squared - 1.0) + 1.0;
    let distribution = alpha_squared / (3.14159265 * denominator * denominator);
    let visibility_v = ndl * sqrt(ndv * ndv * (1.0 - alpha_squared) + alpha_squared);
    let visibility_l = ndv * sqrt(ndl * ndl * (1.0 - alpha_squared) + alpha_squared);
    return distribution * 0.5 / max(visibility_v + visibility_l, 0.0001);
}

fn vehicle_direct_response(material: VehicleMaterial, albedo: vec3<f32>,
                           n: vec3<f32>, view: vec3<f32>, light: vec3<f32>,
                           normal_variance: f32) -> vec3<f32> {
    let ndl = max(dot(n, light), 0.0);
    let ndv = max(dot(n, view), 0.001);
    let sum = view + light;
    let half_direction = sum / max(length(sum), 0.0001);
    let ndh = max(dot(n, half_direction), 0.0);
    let vdh = max(dot(view, half_direction), 0.0);
    let f0 = mix(vec3<f32>(material.reflectance), albedo, material.metallic);
    let fresnel = vehicle_fresnel(f0, vdh);
    let specular = fresnel * vehicle_specular_lobe(material.roughness,
        normal_variance, ndv, ndl, ndh);
    let diffuse = albedo * (vec3<f32>(1.0) - fresnel)
        * ((1.0 - material.metallic) / 3.14159265);
    let coat_fresnel = vehicle_fresnel(vec3<f32>(0.04), vdh).r * material.clearcoat;
    let coat = coat_fresnel * vehicle_specular_lobe(0.22,
        normal_variance, ndv, ndl, ndh);
    // The world key is irradiance divided by pi; compensate here so the
    // vehicle's Lambert term remains in the same exposure range as terrain.
    return ((diffuse + specular) * (1.0 - coat_fresnel) + vec3<f32>(coat))
        * (3.14159265 * ndl);
}

fn vehicle_environment_radiance(sky: vec3<f32>) -> vec3<f32> {
    let radiance = max(sky, vec3<f32>(0.0));
    let luminance = dot(radiance, vec3<f32>(0.2126, 0.7152, 0.0722));
    // Diffuse sky fill uses this scene exposure range on the CPU. Reflections
    // need the same compression, or HDR sky erases dark painted albedo.
    // A common gain preserves sky hue and leaves faint night reflections alone.
    return radiance * min(1.0, 0.32 / (0.09 + luminance));
}

fn vehicle_lighting(in: VsOut, material_id: u32, n: vec3<f32>, up: vec3<f32>,
                    ambient: vec3<f32>, direct_color: vec3<f32>,
                    key_visibility: f32, sun_horizon: f32, moon_visibility: f32,
                    ao: f32, normal_variance: f32, uv_dx: vec2<f32>, uv_dy: vec2<f32>) -> vec3<f32> {
    let material = vehicle_material(material_id);
    let view = -normalize(in.world_pos);
    var albedo = in.color;
    // Only authored player meshes own bits 13..15. Layer zero is untextured.
    let texture_layer = (in.face_mat >> 13u) & 7u;
    if (texture_layer > 0u) {
        albedo *= textureSampleGrad(vehicle_tex, atlas_samp, in.vehicle_uv, i32(texture_layer - 1u), uv_dx, uv_dy).rgb;
    }
    if (material.metallic > 0.5) {
        albedo = clamp(albedo, vec3<f32>(0.12), vec3<f32>(0.95));
    }
    if (material_id == 99u) { albedo *= 0.14; }
    let f0 = mix(vec3<f32>(material.reflectance), albedo, material.metallic);
    let ndv = max(dot(n, view), 0.0);
    let g1 = 1.0 - ndv;
    let g2 = g1 * g1;
    let grazing = g2 * g2 * g1;
    let environment_fresnel = f0
        + (max(vec3<f32>(1.0 - material.roughness), f0) - f0) * grazing;
    let reflected_direction = reflect(-view, n);
    let sharp_environment = vehicle_environment_radiance(sample_reflected_environment(reflected_direction));
    // The cached sky has no reflected terrain. Fade its lower hemisphere to
    // a diffuse ground estimate; rough finishes soften toward the same sky fill.
    let sky_weight = smoothstep(-0.18, 0.06, dot(reflected_direction, up));
    let environment = mix(ambient * vec3<f32>(0.45, 0.38, 0.32),
        mix(sharp_environment, ambient * 1.8, material.roughness * material.roughness * 0.72),
        sky_weight);
    let diffuse = albedo * ambient * (vec3<f32>(1.0) - environment_fresnel)
        * (1.0 - material.metallic);
    let coat_fresnel = (0.04 + 0.96 * grazing) * material.clearcoat;
    var lit = (diffuse + environment * environment_fresnel)
        * (1.0 - coat_fresnel) * ao
        + environment * coat_fresnel * ao;
    lit += vehicle_direct_response(material, albedo, n, view,
        normalize(g.sun_dir.xyz), normal_variance)
        * direct_color * key_visibility * sun_horizon;
    lit += vehicle_direct_response(material, albedo, n, view,
        normalize(g.moon_dir.xyz), normal_variance)
        * vec3<f32>(0.070, 0.100, 0.180) * moon_visibility;
    // Actual nozzle and navigation surfaces remain opaque and depth-writing.
    // The separate exhaust pass supplies the transparent light around them.
    return lit + in.color * material.emission;
}


// Persistent sculptures share the existing GGX and sky cache, but never read
// player texture payloads. The sky has no buildings; its lower hemisphere is
// a restrained ground estimate. No additional capture, pass or binding is used.
fn sculpture_metal_lighting(in: VsOut, n: vec3<f32>, up: vec3<f32>,
                           ambient: vec3<f32>, direct_color: vec3<f32>,
                           key_visibility: f32, sun_horizon: f32, moon_visibility: f32,
                           ao: f32, normal_variance: f32) -> vec3<f32> {
    let material = VehicleMaterial(0.28, 1.0, 0.04, 0.0, 0.0);
    let albedo = clamp(in.color, vec3<f32>(0.02), vec3<f32>(0.95));
    let view = -normalize(in.world_pos);
    let reflected = reflect(-view, n);
    let sky = vehicle_environment_radiance(sample_reflected_environment(reflected));
    let sky_weight = smoothstep(-0.18, 0.06, dot(reflected, up));
    let environment = mix(ambient * vec3<f32>(0.45, 0.38, 0.32),
        mix(sky, ambient * 1.8, material.roughness * material.roughness * 0.72), sky_weight);
    let fresnel = vehicle_fresnel(albedo, max(dot(n, view), 0.0));
    var lit = environment * fresnel * ao;
    lit += vehicle_direct_response(material, albedo, n, view,
        normalize(g.sun_dir.xyz), normal_variance)
        * direct_color * key_visibility * sun_horizon;
    lit += vehicle_direct_response(material, albedo, n, view,
        normalize(g.moon_dir.xyz), normal_variance)
        * vec3<f32>(0.070, 0.100, 0.180) * moon_visibility;
    return lit;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let vehicle_uv_dx = dpdx(in.vehicle_uv);
    let vehicle_uv_dy = dpdy(in.vehicle_uv);
    let pixel_noise = pixel_hash(vec2<u32>(floor(in.clip.xy)));
    // LOD crossfade: screen-door dither on direction-free pixel noise.
    // Fading in (a > 0) keeps pixels where h < a; fading out (a < 0,
    // weight |a|) keeps the exact complement h >= 1-|a|, so a paired
    // refine/merge swap writes every pixel exactly once — no z-fight, no
    // punch-through. a == 1 (steady state) skips the whole block.
    let a = in.fade;
    if (a < 1.0) {
        let keep = select(pixel_noise >= 1.0 + a, pixel_noise < a, 0.0 <= a);
        if (!keep) {
            discard;
        }
    }
    // Emissive (booster flames): self-lit, no sun/AO/fog.
    if (in.height_emissive.y > 0.5) {
        return vec4<f32>(in.color * 1.4, 1.0);
    }
    let material_id = (in.face_mat >> 5u) & 255u;
    // Semantic foliage ids retain season and motion while sharing one leaf-art
    // layer. Material id is not necessarily the atlas layer.
    let is_foliage = material_id >= 22u && material_id < 66u;
    let is_tree_material = material_id == 13u || is_foliage;
    let is_near_tree = in.tree_transition < 0.0;
    if (is_tree_material) {
        let near_blend = select(
            clamp(in.tree_transition, 0.0, 1.0),
            clamp(-in.tree_transition - 1.0, 0.0, 1.0),
            is_near_tree,
        );
        // Complementary masks retain exactly one representation at every
        // pixel while the detailed mesh replaces the streamed fallback.
        let keep_tree = select(
            pixel_noise >= near_blend,
            pixel_noise < near_blend,
            is_near_tree,
        );
        if (!keep_tree) {
            discard;
        }
        if (in.tree_lod_alpha < 1.0) {
            // An independent screen-space mask preserves both adjacent-LOD
            // coverage and the streamed/instanced tree transition above.
            let lod_noise = pixel_hash(vec2<u32>(floor(in.clip.xy)) + vec2<u32>(173u, 941u));
            let alpha = in.tree_lod_alpha;
            let keep_lod = select(lod_noise >= 1.0 + alpha, (lod_noise < alpha), 0.0 <= alpha);
            if (!keep_lod) { discard; }
        }
    }
    let material_id_f = (in.face_mat >> 5u) & 255u;
    let is_foliage_card_f = material_id_f >= 22u && material_id_f < 66u
        && ((in.face_mat & (1u << 13u)) != 0u);
    var foliage_card = vec4<f32>(0.72, 0.5, 0.0, 1.0);
    if (is_foliage_card_f) {
        foliage_card = textureSampleGrad(
            foliage_atlas_tex, atlas_samp, in.vehicle_uv, vehicle_uv_dx, vehicle_uv_dy,
        );
        if (foliage_card.a < 0.44) {
            discard;
        }
    }
    return shade_surface(in, vehicle_uv_dx, vehicle_uv_dy, foliage_card);
}

// Selected only for positively opaque ordinary chunks without tree materials.
// Keep this entry point's reachable call graph free of discard, so opaque
// hidden-surface removal can run before material shading.
@fragment
fn fs_opaque(in: VsOut) -> @location(0) vec4<f32> {
    let vehicle_uv_dx = dpdx(in.vehicle_uv);
    let vehicle_uv_dy = dpdy(in.vehicle_uv);
    return shade_surface(in, vehicle_uv_dx, vehicle_uv_dy, vec4<f32>(0.72, 0.5, 0.0, 1.0));
}


// Analytic box filtering preserves glazing coverage when bays become subpixel.
// Pattern periods divide the floating-origin period; height uses the CPU's
// common 256 m phase so neighbouring chunks agree for both 3.2 m and 4 m floors.
struct HighriseSample {
    glass: f32,
    color: vec3<f32>,
    roughness: f32,
    emission: vec3<f32>,
};
fn highrise_integral(x: f32, width: f32) -> f32 {
    return floor(x) * width + min(fract(x), width);
}
fn highrise_coverage(x: f32, low: f32, high: f32, footprint: f32) -> f32 {
    let radius = max(footprint, 0.001) * 0.5;
    let p = x - low;
    return clamp((highrise_integral(p + radius, high - low)
        - highrise_integral(p - radius, high - low)) / (2.0 * radius), 0.0, 1.0);
}
fn highrise_sample(wall: vec3<f32>, id: u32, variant: u32, floor_coord: f32, footprint: f32, profile: HighriseProfile) -> HighriseSample {
    let system = (id - 103u) % 8u;
    let residential = system >= 5u;
    // Variant 1 is an area-integrated linear-light pigment encoded
    // into existing vertex RGB. Reflectance/emission retain a bounded typical
    // bay estimate; the coarse mesh has no spatial aperture information.
    if variant == 1u {
        return HighriseSample(profile.coarse_glass, wall, mix(0.76, profile.roughness, profile.coarse_glass),
            select(vec3<f32>(0.55, 0.58, 0.55) * 0.28, vec3<f32>(0.86, 0.58, 0.29) * 0.38, residential) * profile.coarse_glass * 0.16 * select(0.0, 1.0, id >= 111u));
    }
    let opening = highrise_coverage(floor_coord, profile.glazing.x, profile.glazing.y, footprint);
    let resolved = 1.0 - smoothstep(0.18, 0.65, footprint);
    // The mesh fits vertical frames to source edges. Only geodetic floor
    // divisions are shaded here: world-axis projection would slope up walls.
    let filtered_opening = mix(profile.glazing.y - profile.glazing.x, opening, resolved);
    let glass = select(0.72 + 0.28 * filtered_opening, filtered_opening, residential);
    let row_period = select(64.0, 80.0, residential);
    let row = u32(floor(fract(floor_coord / row_period) * row_period));
    var state = row * 1013904223u + system * 747796405u;
    state = (state ^ (state >> 16u)) * 2246822519u;
    let room = f32((state ^ (state >> 13u)) & 65535u) / 65536.0;
    let occupancy = select(0.28, 0.38, residential);
    let lit_room = mix(occupancy, select(0.0, 1.0, room < occupancy), resolved);
    let interior = mix(0.93, 1.03, smoothstep(0.0, 0.6, fract(floor_coord)));
    let glazing = profile.glass * mix(1.0, interior, resolved);
    let spandrel = wall;
    let emission_color = select(vec3<f32>(0.55, 0.58, 0.55), vec3<f32>(0.86, 0.58, 0.29), residential);
    return HighriseSample(glass, mix(spandrel, glazing, glass), mix(0.76, profile.roughness, glass),
        emission_color * lit_room * select(opening, glass, residential) * 0.16 * select(0.0, 1.0, id >= 111u));
}
fn highrise_material(in: VsOut, id: u32) -> HighriseSample {
    let profile = highrise_profile((id - 103u) % 8u);
    let floor_coord = in.height_emissive.x / profile.floor_m;
    let footprint = abs(dpdx(floor_coord)) + abs(dpdy(floor_coord));
    return highrise_sample(in.color, id, (in.face_mat >> 13u) & 3u, floor_coord, footprint, profile);
}

// Only the authored player pipeline draws vehicle materials. World pipelines
// override this to false so their register allocation excludes the unused
// vehicle lighting path.
override VEHICLE_SURFACES: bool = true;
// Highrise facades, sculpture metal and landmark fixtures are rare, but their
// paths raise register allocation for every fragment. Chunks without them
// (see prepared_render::material_has_rare_surface) use pipelines that
// override this to false.
override RARE_SURFACES: bool = true;
// Pure-terrain opaque chunks contain only natural ground (blended terrain,
// soil/rock/snow/ice/wetland, or farmland). Compiling out architectural, road,
// foliage, water, and atlas paths slashes VGPR pressure on terrain pixels.
override TERRAIN_ONLY: bool = false;
// Pure built-structure opaque chunks (buildings, roofs, roads, bridges,
// landmarks) contain zero natural ground or farmland. Compiling out the
// multi-scale terrain & farmland shaders slashes VGPR pressure on urban pixels.
override ARCH_ONLY: bool = false;

fn arch_hash2(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn arch_hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}

struct ArchSurfaceMod {
    normal: vec3<f32>,
    roughness: f32,
    ao_mul: f32,
    albedo_mul: vec3<f32>,
    albedo_mix: vec3<f32>,
    albedo_mix_w: f32,
    mullion: f32,
    slate_sheen: f32,
    dusk_lit: f32,
    room_warm: f32,
    emissive: vec3<f32>,
};

fn default_arch_mod(n: vec3<f32>, roughness: f32) -> ArchSurfaceMod {
    return ArchSurfaceMod(
        n, roughness, 1.0, vec3<f32>(1.0), vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0, 0.5, vec3<f32>(0.0),
    );
}

struct RoomParallax {
    day_tint: vec3<f32>,
    night_luma: f32,
    blind_mask: f32,
};

// Analytical single-intersection 3D interior room box parallax in wall tangent space.
// Pure f32 inputs keep Original, Compact, and Half world interfaces bit-consistent.
fn interior_room_parallax(
    cell_uv: vec2<f32>,
    room_size: vec3<f32>,
    world_pos: vec3<f32>,
    wall_right: vec3<f32>,
    wall_up: vec3<f32>,
    geom_n: vec3<f32>,
    blind_drop: f32,
    is_office: bool,
    is_storefront: bool,
) -> RoomParallax {
    let ray_w = world_pos / max(length(world_pos), 1e-4);
    let r_box = vec3<f32>(
        dot(ray_w, wall_right) / max(room_size.x, 0.25),
        dot(ray_w, wall_up) / max(room_size.y, 0.25),
        max(-dot(ray_w, geom_n), 0.10) / max(room_size.z, 0.5),
    );
    let p0 = vec3<f32>(clamp(cell_uv.x, 0.002, 0.998), clamp(cell_uv.y, 0.002, 0.998), 0.0);
    let t_x = select((0.0 - p0.x) / min(r_box.x, -1e-4), (1.0 - p0.x) / max(r_box.x, 1e-4), r_box.x >= 0.0);
    let t_y = select((0.0 - p0.y) / min(r_box.y, -1e-4), (1.0 - p0.y) / max(r_box.y, 1e-4), r_box.y >= 0.0);
    let t_z = 1.0 / max(r_box.z, 1e-4);
    let t_hit = min(min(t_x, t_y), t_z);
    let hit = clamp(p0 + r_box * t_hit, vec3<f32>(0.0), vec3<f32>(1.0));

    let hit_y = t_y <= t_x && t_y <= t_z;
    let hit_ceil = hit_y && r_box.y > 0.0;
    let hit_floor = hit_y && r_box.y <= 0.0;
    let hit_back = !hit_y && t_z <= t_x;

    let depth_ao = mix(1.0, 0.42, hit.z);
    var day_val = 0.085 * depth_ao;
    var night_val = 0.72 * depth_ao;

    if (hit_ceil) {
        if (is_storefront) {
            let track = smoothstep(0.28, 0.12, abs(hit.z - 0.34))
                + smoothstep(0.22, 0.08, abs(hit.z - 0.72)) * 0.85;
            day_val = mix(0.11, 0.24, clamp(track, 0.0, 1.0)) * depth_ao;
            night_val = 0.96 + 0.68 * clamp(track, 0.0, 1.0);
        } else if (is_office) {
            // Crisp linear recessed ceiling light troffers across office ceilings.
            let strip_x = 1.0 - smoothstep(0.09, 0.21, abs(fract(hit.x * 2.0) - 0.5));
            let strip_z = smoothstep(0.10, 0.20, hit.z) * (1.0 - smoothstep(0.80, 0.90, hit.z));
            let troffer = strip_x * strip_z;
            day_val = mix(0.095, 0.20, troffer) * depth_ao;
            night_val = mix(0.76, 1.54, troffer);
        } else {
            // Warm residential ceiling lamp pool.
            let d_lamp = length((vec2<f32>(hit.x, hit.z) - vec2<f32>(0.5, 0.46)) * vec2<f32>(1.4, 1.2));
            let lamp = 1.0 - smoothstep(0.12, 0.42, d_lamp);
            day_val = mix(0.075, 0.145, lamp) * depth_ao;
            night_val = mix(0.66, 1.38, lamp);
        }
    } else if (hit_floor) {
        day_val = select(0.042, 0.115, is_storefront) * depth_ao;
        night_val = select(0.45, 0.92, is_storefront) * depth_ao;
    } else if (hit_back) {
        let upper_wall = smoothstep(0.24, 0.44, hit.y);
        if (is_storefront) {
            let display_band = 0.5 + 0.5 * sin(hit.y * 16.0);
            day_val = mix(0.10, 0.22, upper_wall * 0.6 + display_band * 0.4) * depth_ao;
            night_val = mix(0.88, 1.34, upper_wall * 0.55 + display_band * 0.45);
        } else {
            day_val = mix(0.042, 0.105, upper_wall) * depth_ao;
            night_val = mix(0.56, 1.06, upper_wall);
        }
    } else {
        let wall_grad = smoothstep(0.15, 0.85, hit.y);
        day_val = mix(0.046, 0.092, wall_grad) * depth_ao;
        night_val = mix(0.58, 0.94, wall_grad) * depth_ao;
    }

    var blind = 0.0;
    if (!is_storefront && blind_drop > 0.02) {
        let b_edge = 1.0 - blind_drop;
        let b_mask = smoothstep(b_edge - 0.025, b_edge + 0.025, cell_uv.y);
        let slat = 0.82 + 0.18 * sin(cell_uv.y * 52.0);
        blind = b_mask;
        day_val = mix(day_val, 0.135 * slat, b_mask * 0.82);
        night_val = mix(night_val, night_val * (0.34 + 0.16 * slat), b_mask);
    }

    return RoomParallax(vec3<f32>(day_val), night_val, blind);
}

struct HighriseDetail {
    color: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    glass: f32,
    metal_mask: f32,
    ao_mul: f32,
    emission: vec3<f32>,
};

// Next-gen 2D skyscraper curtain-wall facades (mat 103..118):
// band-limited mullions/transoms/spandrels, variant 2 diagrid X-truss supertalls,
// variant 3 recessed balcony Asian high-rises, mechanical louver floors,
// per-pane glass normal bow, analytical 3D room parallax (< 320 m), and
// 2D suite-clustered HDR night windows with varied color temperatures.
fn highrise_curtain_wall_detail(
    tower: HighriseSample,
    wall_color: vec3<f32>,
    material_id: u32,
    variant: u32,
    floor_h: f32,
    material_position: vec3<f32>,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    up: vec3<f32>,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    footprint: f32,
    detail: f32,
) -> HighriseDetail {
    let system = (material_id - 103u) % 8u;
    let residential = system >= 5u;
    let night_eligible = material_id >= 111u;
    let profile = highrise_profile(system);
    let floor_m = profile.floor_m;
    let bay_m = select(2.4, 2.8, residential);

    let wall_up_ref = select(up, vec3<f32>(1.0, 0.0, 0.0), abs(dot(geom_n, up)) > 0.92);
    let wall_right = normalize(cross(wall_up_ref, geom_n));
    let wall_up = cross(geom_n, wall_right);

    let wall_u = dot(material_position, wall_right);
    let du_m = abs(dot(world_dx, wall_right)) + abs(dot(world_dy, wall_right));
    let dv_m = abs(dot(world_dx, up)) + abs(dot(world_dy, up));
    let px_m = max(footprint, max(du_m, dv_m));

    // Deterministic per-building seed (20 m quantization keeps facades coherent).
    let bldg_cell = floor(material_position / 20.0);
    let bldg_h1 = arch_hash3(bldg_cell);
    let bldg_h2 = arch_hash3(bldg_cell + vec3<f32>(19.7, 43.1, 11.3));
    let bldg_id = floor(bldg_h1 * 251.0);

    // Coarse LOD (variant == 1u): sleek dark reflective glass body punctured by
    // crisp sparse multi-scale golden/warm-ivory twinkling window clusters —
    // never a solid flat glowing cardboard slab at 1..3 km (e.g. Victoria Harbour).
    if (variant == 1u) {
        let m_bay = bay_m * 1.5;
        let m_col = floor(wall_u / m_bay);
        let m_row = floor(floor_h / floor_m);
        let v_row_f = fract(floor_h / floor_m);
        let u_col_f = fract(wall_u / m_bay);
        let m_suite = floor(m_col / 2.0);
        let m_seed = vec2<f32>(m_suite + bldg_id * 17.0, m_row + bldg_id * 31.0);
        let m_occ = arch_hash2(m_seed);
        let m_cell_occ = arch_hash2(vec2<f32>(m_col + bldg_id * 13.0, m_row + bldg_id * 29.0));
        let m_temp = arch_hash2(m_seed + vec2<f32>(23.1, 41.7));
        let m_bright = arch_hash2(m_seed + vec2<f32>(67.3, 13.9));
        let macro_vis = (1.0 - smoothstep(2.5, 16.0, px_m)) * detail;

        // Keep dark structural spandrel & vertical mullion breaks readable at mid-distance.
        let floor_band = smoothstep(0.14, 0.28, v_row_f) * (1.0 - smoothstep(0.76, 0.90, v_row_f));
        let bay_band = smoothstep(0.08, 0.20, u_col_f) * (1.0 - smoothstep(0.80, 0.92, u_col_f));
        let window_mask = mix(0.46, floor_band * bay_band, macro_vis);

        // Sparse realistic skyline occupancy (~18..28% lit) with dark unlit floors.
        let occ_prob = mix(0.17, 0.27, bldg_h2);
        let floor_active = step(0.22, arch_hash2(vec2<f32>(m_row, bldg_id * 7.3 + 5.1)));
        let lit_cell = select(0.0, 1.0, m_occ < occ_prob && m_cell_occ < 0.78) * floor_active;
        let lit_weight = mix(occ_prob * 0.24, lit_cell, macro_vis) * window_mask;

        // Warm architectural gold/amber + soft warm-ivory + rare cool office accent.
        let res_tint = mix(vec3<f32>(1.08, 0.56, 0.16), vec3<f32>(1.04, 0.74, 0.36), m_temp);
        let off_tint = mix(
            mix(vec3<f32>(1.04, 0.72, 0.34), vec3<f32>(0.96, 0.90, 0.78), smoothstep(0.25, 0.78, m_temp)),
            vec3<f32>(0.68, 0.86, 1.08),
            smoothstep(0.88, 0.98, m_temp),
        );
        let win_tint = select(off_tint, res_tint, residential);
        let avg_tint = select(vec3<f32>(1.02, 0.76, 0.42), vec3<f32>(1.05, 0.62, 0.22), residential);
        let final_tint = mix(avg_tint, win_tint, macro_vis);

        // Subtle macro glass pane normal shimmer faded cleanly before distant
        // pixels become sub-pane so skyline towers do not sparkle under TAA.
        let bow_vis = (1.0 - smoothstep(0.8, 4.0, px_m)) * detail;
        let bow_u = (arch_hash2(m_seed + vec2<f32>(5.3, 9.1)) - 0.5) * 0.036 * bow_vis;
        let bow_v = (arch_hash2(m_seed + vec2<f32>(11.7, 3.7)) - 0.5) * 0.036 * bow_vis;
        let n_coarse = normalize(geom_n + wall_right * bow_u + wall_up * bow_v);

        let dark_glass_base = mix(tower.color, tower.color * 0.28 + profile.glass * 0.16, tower.glass * 0.78);
        let coarse_hdr = mix(0.22, 0.78, m_bright) * lit_weight * tower.glass
            * select(0.0, 1.0, night_eligible);
        let coarse_rough = mix(0.46, 0.10, tower.glass);
        return HighriseDetail(
            dark_glass_base,
            n_coarse,
            coarse_rough,
            tower.glass,
            0.0,
            1.0,
            final_tint * coarse_hdr,
        );
    }

    let floor_coord = floor_h / floor_m;
    let floor_idx = floor(floor_coord);
    let v_f = fract(floor_coord);
    let bay_coord = wall_u / bay_m;
    let bay_idx = floor(bay_coord);
    let u_f = fract(bay_coord);

    let grid_vis = (1.0 - smoothstep(0.20, 1.45, px_m)) * detail;
    let fine_vis = (1.0 - smoothstep(0.06, 0.48, px_m)) * detail;

    // Mechanical louver floors every 18 floors (floor_idx >= 10 && floor_idx % 18 == 14).
    let f_i = i32(floor_idx);
    let f_mod18 = ((f_i % 18) + 18) % 18;
    let is_mech = f_i >= 10 && f_mod18 == 14;
    let mech_vis = select(0.0, (1.0 - smoothstep(0.8, 3.5, px_m)) * detail, is_mech);

    // 1. Band-limited 2D aluminum/anodized mullions, transoms & dark opaque spandrels.
    let aa_u = max(du_m / bay_m, 0.012);
    let aa_v = max(dv_m / floor_m, 0.012);
    let mul_half = select(0.030, 0.052, residential);
    let mullion_v = (1.0 - smoothstep(mul_half, mul_half + aa_u, min(u_f, 1.0 - u_f))) * grid_vis;

    let spandrel_bot = 1.0 - smoothstep(profile.glazing.x - aa_v, profile.glazing.x + aa_v, v_f);
    let spandrel_top = smoothstep(profile.glazing.y - aa_v, profile.glazing.y + aa_v, v_f);
    let spandrel = clamp(max(spandrel_bot, spandrel_top), 0.0, 1.0) * grid_vis;

    let transom_y = profile.glazing.y - 0.14;
    let transom = (1.0 - smoothstep(0.016, 0.016 + aa_v, abs(v_f - transom_y))) * fine_vis * select(1.0, 0.5, residential);

    var frame_mask = clamp(max(mullion_v, max(spandrel, transom)), 0.0, 1.0);
    var metal_mask = clamp(max(mullion_v, transom) * 0.85, 0.0, 1.0);
    var ao_mul = 1.0 - 0.14 * spandrel_top * fine_vis;
    var normal_delta = vec3<f32>(0.0);

    // Metallic anodized mullion and darker opaque glass/metal spandrel palette.
    let mullion_col = mix(wall_color * 0.65, vec3<f32>(0.22, 0.24, 0.27), 0.58);
    let spandrel_col = mix(wall_color * 0.42, profile.glass * 0.28 + vec3<f32>(0.025, 0.030, 0.038), 0.62);
    var frame_col = mix(mullion_col, spandrel_col, spandrel * (1.0 - mullion_v * 0.7));

    // Variant 2: Sleek Contemporary Architectural Fin & Express-Band Supertall
    // (One WTC / Two IFC / Hudson Yards stainless-titanium vertical fins over mirror glass).
    var diagrid_mask = 0.0;
    if (variant == 2u) {
        let fin_vis = (1.0 - smoothstep(0.45, 3.2, px_m)) * detail;
        let f_aa = max(du_m / (bay_m * 2.0), 0.012);
        let fin_u = fract(wall_u / (bay_m * 2.0));
        let v_fin = (1.0 - smoothstep(0.038, 0.038 + f_aa, min(fin_u, 1.0 - fin_u))) * fin_vis;
        // Subtle crisp double-height express-floor metallic belt every 8 floors.
        let belt_f = fract(floor_coord / 8.0);
        let belt_aa = max(dv_m / (floor_m * 8.0), 0.008);
        let h_belt = (1.0 - smoothstep(0.022, 0.022 + belt_aa, min(belt_f, 1.0 - belt_f))) * fin_vis;
        diagrid_mask = clamp(max(v_fin, h_belt), 0.0, 1.0);
        let fin_col = mix(vec3<f32>(0.36, 0.40, 0.45), vec3<f32>(0.58, 0.62, 0.68), 0.55);
        frame_col = mix(frame_col, fin_col, diagrid_mask);
        frame_mask = clamp(max(frame_mask, diagrid_mask), 0.0, 1.0);
        metal_mask = clamp(max(metal_mask, diagrid_mask), 0.0, 1.0);
        let fin_bevel = (1.0 - smoothstep(0.028, 0.068, min(fin_u, 1.0 - fin_u))) * select(-1.0, 1.0, fin_u < 0.5);
        normal_delta += wall_right * (fin_bevel * 0.14 * fin_vis);
        ao_mul *= 1.0 - 0.16 * (1.0 - smoothstep(0.038, 0.11, min(fin_u, 1.0 - fin_u))) * (1.0 - diagrid_mask) * fin_vis;
    }

    // Variant 3: Recessed Balcony / Asian High-Rise Tower.
    var balcony_mask = 0.0;
    if (variant == 3u) {
        let soffit = smoothstep(0.68, 0.94, v_f) * grid_vis;
        let slab_lip = smoothstep(0.90, 0.99, v_f) * grid_vis;
        let rail_zone = (1.0 - smoothstep(0.30, 0.35 + aa_v, v_f)) * grid_vis;
        let handrail = (1.0 - smoothstep(0.018, 0.018 + aa_v, abs(v_f - 0.32))) * fine_vis;
        let loggia_alt = step(0.45, arch_hash2(vec2<f32>(bay_idx + bldg_id * 7.0, floor_idx * 0.5)));
        let side_cheek = (1.0 - smoothstep(0.04, 0.16, min(u_f, 1.0 - u_f))) * grid_vis * (0.45 + 0.55 * loggia_alt);
        ao_mul *= (1.0 - 0.48 * soffit) * (1.0 - 0.24 * side_cheek) * (1.0 - 0.14 * loggia_alt * grid_vis);
        let concrete_col = mix(wall_color, vec3<f32>(0.42, 0.41, 0.39), 0.45);
        let frosted_rail = mix(concrete_col, profile.glass * 0.72 + vec3<f32>(0.12, 0.15, 0.18), 0.42);
        balcony_mask = clamp(max(slab_lip, max(handrail, rail_zone * 0.72)), 0.0, 1.0);
        let bal_col = mix(frosted_rail, concrete_col * 1.12, clamp(max(slab_lip, handrail), 0.0, 1.0));
        frame_col = mix(frame_col, bal_col, balcony_mask);
        frame_mask = clamp(max(frame_mask, balcony_mask), 0.0, 1.0);
        normal_delta += wall_up * (0.18 * handrail - 0.12 * soffit);
    }

    // 2. Per-pane subtle glass normal bow (±0.028) so curtain walls shimmer naturally.
    let pane_id = vec2<f32>(bay_idx, floor_idx);
    let pane_h1 = arch_hash2(pane_id + vec2<f32>(bldg_id * 13.0, 7.3));
    let pane_h2 = arch_hash2(pane_id + vec2<f32>(41.9, bldg_id * 29.0));
    let pane_open = 1.0 - frame_mask;
    let bow_u = clamp((u_f - 0.5) * 0.024 + (pane_h1 - 0.5) * 0.056, -0.028, 0.028) * grid_vis * pane_open;
    let bow_v = clamp((v_f - 0.5) * 0.024 + (pane_h2 - 0.5) * 0.056, -0.028, 0.028) * grid_vis * pane_open;
    normal_delta += wall_right * bow_u + wall_up * bow_v;

    // 3. 2D suite-clustered room occupancy & varied interior color temperatures.
    let suite_span = select(
        2.0 + floor(arch_hash2(vec2<f32>(floor_idx, bldg_id + 3.0)) * 2.0),
        1.0 + floor(arch_hash2(vec2<f32>(floor_idx, bldg_id + 11.0)) * 1.6),
        residential,
    );
    let suite_idx = floor(bay_idx / suite_span);
    let room_seed = vec2<f32>(suite_idx + bldg_id * 37.0, floor_idx + bldg_id * 53.0);
    let occ_h = arch_hash2(room_seed);
    let temp_h = arch_hash2(room_seed + vec2<f32>(19.3, 47.7));
    let bright_h = arch_hash2(room_seed + vec2<f32>(83.1, 29.7));
    let blind_h = arch_hash2(pane_id + vec2<f32>(bldg_id * 11.0 + 3.1, 17.7));

    let occ_prob = mix(0.18, 0.32, bldg_h2);
    let floor_active = step(0.18, arch_hash2(vec2<f32>(floor_idx, bldg_id * 5.7 + 11.3)));
    let room_is_lit = select(0.0, 1.0, occ_h < occ_prob)
        * floor_active
        * select(0.0, 1.0, night_eligible)
        * (1.0 - mech_vis);
    let lit_coverage = mix(occ_prob * 0.26 * select(0.0, 1.0, night_eligible), room_is_lit, grid_vis);

    // Rich photographic night color temperatures: warm 2700-3400K tungsten/gold,
    // soft 4200K warm-ivory office, and rare cool pale-cyan monitor glow.
    let res_temp = mix(
        mix(vec3<f32>(1.08, 0.54, 0.16), vec3<f32>(1.04, 0.72, 0.34), smoothstep(0.15, 0.82, temp_h)),
        vec3<f32>(0.68, 0.84, 1.06),
        smoothstep(0.91, 0.99, temp_h),
    );
    let off_temp = mix(
        mix(vec3<f32>(1.04, 0.72, 0.36), vec3<f32>(0.96, 0.90, 0.78), smoothstep(0.24, 0.78, temp_h)),
        vec3<f32>(0.68, 0.86, 1.08),
        smoothstep(0.89, 0.98, temp_h),
    );
    let room_tint = select(off_temp, res_temp, residential);

    // 4. Analytical 3D interior room parallax (distance-faded < 320 m).
    // Dark tinted architectural glass interior lets mirror sky reflections dominate by day.
    let cam_dist = length(world_pos);
    let parallax_fade = (1.0 - smoothstep(180.0, 320.0, cam_dist)) * grid_vis * pane_open * (1.0 - mech_vis);
    var glass_col = mix(tower.color * 0.30, profile.glass * 0.16 + vec3<f32>(0.008, 0.014, 0.022), grid_vis * 0.82);
    // Natural vertical room light falloff (darker floor/desk at bottom, warm ceiling at top).
    let gl_span_safe = max(profile.glazing.y - profile.glazing.x, 0.25);
    let pane_v_norm = clamp((v_f - profile.glazing.x) / gl_span_safe, 0.0, 1.0);
    let desk_silhouette = smoothstep(0.10, 0.34, pane_v_norm);
    var interior_night_luma = mix(0.22, 0.68, bright_h) * (0.28 + 0.72 * desk_silhouette);
    if (parallax_fade > 0.005) {
        let cell_uv = vec2<f32>(u_f, pane_v_norm);
        let blind_drop = smoothstep(0.42, 0.94, blind_h) * select(0.56, 0.64, residential);
        let pr = interior_room_parallax(
            cell_uv,
            vec3<f32>(bay_m, floor_m * gl_span_safe, 4.2),
            world_pos,
            wall_right,
            wall_up,
            geom_n,
            blind_drop,
            !residential,
            false,
        );
        let day_room = pr.day_tint * mix(vec3<f32>(0.78, 0.88, 1.00), vec3<f32>(1.00, 0.92, 0.80), temp_h);
        glass_col = mix(glass_col, mix(profile.glass * 0.12, day_room * 0.42, 0.55), parallax_fade * 0.75);
        // Real 3D room dynamic range: dark floor/desks (0.08..0.22), soft walls (0.32..0.55),
        // glowing ceiling troffers (0.85..1.25) — NEVER a flat white rectangle!
        let pr_night = pr.night_luma * mix(0.46, 0.84, bright_h) * (0.35 + 0.65 * desk_silhouette);
        interior_night_luma = mix(interior_night_luma, pr_night, parallax_fade);
    }

    var final_col = mix(glass_col, frame_col, frame_mask);
    var final_glass = clamp(mix(tower.glass, 0.96, grid_vis * 0.65) * pane_open, 0.0, 1.0);
    var final_rough = mix(mix(0.04, 0.11, pane_h2), mix(0.36, 0.52, spandrel), frame_mask);
    if (diagrid_mask > 0.01) {
        final_rough = mix(final_rough, 0.26, diagrid_mask);
    }
    var emission = room_tint * clamp(interior_night_luma, 0.04, 1.28) * lit_coverage * pane_open;

    // 5. Mechanical louver floor override: sleek dark horizontal metallic slats, zero glass emission.
    if (mech_vis > 0.005) {
        let slat_f = fract(v_f * 12.0);
        let slat_aa = max(dv_m * 12.0 / floor_m, 0.04);
        let slat_vis = (1.0 - smoothstep(0.08, 0.38, px_m)) * mech_vis;
        let slat_gap = (1.0 - smoothstep(0.18, 0.18 + slat_aa, min(slat_f, 1.0 - slat_f))) * slat_vis;
        let louver_col = mix(vec3<f32>(0.08, 0.088, 0.098), vec3<f32>(0.025, 0.028, 0.032), slat_gap);
        final_col = mix(final_col, louver_col, mech_vis);
        final_glass = mix(final_glass, 0.06, mech_vis);
        final_rough = mix(final_rough, 0.42, mech_vis);
        metal_mask = mix(metal_mask, 0.75, mech_vis);
        ao_mul *= mix(1.0, 0.64 + 0.22 * (1.0 - slat_gap), mech_vis);
        normal_delta = mix(normal_delta, wall_up * (0.24 * (slat_f - 0.5) * slat_vis), mech_vis);
        emission *= 1.0 - mech_vis;
    }

    return HighriseDetail(
        final_col,
        normalize(geom_n + normal_delta),
        final_rough,
        final_glass,
        metal_mask,
        ao_mul,
        emission,
    );
}

// Physical recessed glazing for WINDOW (15) and LIT_WINDOW (18):
// band-limited mullion grid (or wide 1.8 m retail storefront bays for LIT_WINDOW variant 1),
// subtle per-pane glass bevels, discrete per-room hashes, 3D interior room parallax,
// varied room color temperatures, and dusk/night HDR glow.
fn window_glazing_detail(
    base_color: vec3<f32>,
    material_id: u32,
    variant: u32,
    material_position: vec3<f32>,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    up: vec3<f32>,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    detail: f32,
) -> ArchSurfaceMod {
    var out = default_arch_mod(geom_n, 0.09);
    let win_up_ref = select(up, vec3<f32>(1.0, 0.0, 0.0), abs(dot(geom_n, up)) > 0.92);
    let win_right = normalize(cross(win_up_ref, geom_n));
    let win_up = cross(geom_n, win_right);

    let win_u = dot(material_position, win_right);
    let win_v = dot(material_position, up);
    let du_m = abs(dot(world_dx, win_right)) + abs(dot(world_dy, win_right));
    let dv_m = abs(dot(world_dx, up)) + abs(dot(world_dy, up));
    let is_storefront = material_id == 18u && variant == 1u;

    let cam_dist = length(world_pos);
    let parallax_fade = (1.0 - smoothstep(130.0, 240.0, cam_dist)) * detail;

    if (is_storefront) {
        // Ground-floor retail storefront / illuminated lobby: wide 1.8 m plate-glass bays.
        let bay_w = 1.80;
        let bay_h = 3.20;
        let pane_vis = (1.0 - smoothstep(0.08, 0.55, max(du_m, dv_m))) * detail;
        let u_cell = win_u / bay_w;
        let v_cell = win_v / bay_h;
        let u_f = fract(u_cell);
        let v_f = fract(v_cell);
        let aa_u = max(du_m / bay_w, 0.012);
        let aa_v = max(dv_m / bay_h, 0.012);
        let mullion_u = 1.0 - smoothstep(0.028, 0.028 + aa_u, min(u_f, 1.0 - u_f));
        let mullion_top = smoothstep(0.92 - aa_v, 0.92 + aa_v, v_f);
        let bulkhead_bot = 1.0 - smoothstep(0.08 - aa_v, 0.08 + aa_v, v_f);
        let frame_mask = clamp(max(mullion_u, max(mullion_top, bulkhead_bot)), 0.0, 1.0) * pane_vis;

        let shop_id = floor(vec2<f32>(win_u / 5.4, win_v / bay_h));
        let shop_h1 = arch_hash2(shop_id);
        let shop_h2 = arch_hash2(shop_id + vec2<f32>(27.3, 51.9));
        let pane_bow = ((u_f - 0.5) * 0.028 + (shop_h1 - 0.5) * 0.022) * pane_vis * (1.0 - frame_mask);
        out.normal = normalize(geom_n + win_right * pane_bow);
        out.roughness = mix(0.07, 0.42, frame_mask);
        out.ao_mul = 1.0 - 0.22 * smoothstep(0.84, 0.96, v_f) * pane_vis;
        out.mullion = frame_mask;

        let shop_tint = mix(
            vec3<f32>(1.08, 0.78, 0.42),
            mix(vec3<f32>(1.04, 0.92, 0.74), vec3<f32>(0.90, 0.96, 1.06), smoothstep(0.65, 0.95, shop_h2)),
            shop_h1,
        );
        var day_interior = shop_tint * mix(0.09, 0.17, shop_h1);
        var night_luma = mix(1.48, 1.92, shop_h1);
        if (parallax_fade > 0.005) {
            let pr = interior_room_parallax(
                vec2<f32>(u_f, clamp((v_f - 0.08) / 0.84, 0.0, 1.0)),
                vec3<f32>(bay_w, bay_h * 0.84, 4.6),
                world_pos,
                win_right,
                win_up,
                geom_n,
                0.0,
                false,
                true,
            );
            day_interior = mix(day_interior, pr.day_tint * shop_tint, parallax_fade * 0.85);
            night_luma = mix(night_luma, clamp(pr.night_luma * mix(1.32, 1.68, shop_h1), 1.45, 2.25), parallax_fade);
        }
        let frame_col = mix(base_color * 0.32, vec3<f32>(0.09, 0.095, 0.105), 0.72);
        out.albedo_mix = mix(day_interior, frame_col, frame_mask);
        out.albedo_mix_w = 1.0;
        out.dusk_lit = 1.0;
        out.room_warm = shop_h1;
        out.emissive = shop_tint * night_luma * (1.0 - frame_mask);
        return out;
    }

    let pane_vis = (1.0 - smoothstep(0.04, 0.24, max(du_m, dv_m))) * detail;

    // Sub-pane mullion grid (0.64 m horizontal x 0.80 m vertical; both divide 8192 m cleanly).
    let u_cell = win_u / 0.64;
    let v_cell = win_v / 0.80;
    let u_f = fract(u_cell);
    let v_f = fract(v_cell);
    let aa_u = max(du_m / 0.64, 0.018);
    let aa_v = max(dv_m / 0.80, 0.018);
    let mullion_u = 1.0 - smoothstep(0.042, 0.042 + aa_u, min(u_f, 1.0 - u_f));
    let mullion_v = 1.0 - smoothstep(0.038, 0.038 + aa_v, min(v_f, 1.0 - v_f));
    let mullion = clamp(max(mullion_u, mullion_v), 0.0, 1.0) * pane_vis;

    // Per-pane micro-bevel and subtle glass bow so reflections vary naturally across panes.
    let pane_id = floor(vec2<f32>(u_cell, v_cell));
    let pane_h1 = arch_hash2(pane_id);
    let pane_h2 = arch_hash2(pane_id + vec2<f32>(19.3, 47.7));
    let tilt_u = ((u_f - 0.5) * 0.065 + (pane_h1 - 0.5) * 0.055) * pane_vis * (1.0 - mullion);
    let tilt_v = ((v_f - 0.5) * 0.065 + (pane_h2 - 0.5) * 0.055) * pane_vis * (1.0 - mullion);

    // Recessed window opening (1.60 m course): top lintel overhang shadow & sunlit stone/timber sill.
    let v_course = fract(win_v / 1.60);
    let lintel_shadow = smoothstep(0.76, 0.98, v_course) * pane_vis;
    let reveal_shadow = (1.0 - smoothstep(0.0, 0.11, min(u_f, 1.0 - u_f))) * pane_vis;
    let sill_band = (1.0 - smoothstep(0.0, 0.075, v_course)) * pane_vis;
    let frame_mask = clamp(max(mullion, sill_band), 0.0, 1.0);

    // Tilted sill catches downward-angled sun; glass panes carry subtle pillow bevel.
    let normal_delta = win_right * tilt_u + win_up * (tilt_v + sill_band * 0.22);
    out.normal = normalize(geom_n + normal_delta);
    out.roughness = mix(0.08, 0.64, frame_mask);
    out.ao_mul = (1.0 - 0.40 * lintel_shadow) * (1.0 - 0.16 * reveal_shadow);
    out.mullion = frame_mask;

    // Discrete per-window/per-room hashes (1.92 m x 2.40 m rooms; exact multiples of pane grid).
    let room_u = win_u / 1.92;
    let room_v = win_v / 2.40;
    let room_id = floor(vec2<f32>(room_u, room_v));
    let room_h = arch_hash2(room_id);
    let room_warm = arch_hash2(room_id + vec2<f32>(31.7, 73.1));
    let room_occ = arch_hash2(room_id + vec2<f32>(89.3, 17.9));
    let room_blind = arch_hash2(room_id + vec2<f32>(53.1, 11.3));

    // Varied room color temperatures: warm tungsten amber, soft residential white, occasional cool TV/desk tint.
    let room_temp = mix(
        mix(vec3<f32>(1.06, 0.56, 0.18), vec3<f32>(1.02, 0.78, 0.42), smoothstep(0.10, 0.78, room_warm)),
        vec3<f32>(0.68, 0.84, 1.08),
        smoothstep(0.86, 0.98, room_warm),
    );
    let interior_tint = mix(vec3<f32>(0.80, 0.88, 1.00), vec3<f32>(1.08, 0.96, 0.82), room_warm);

    var day_room_col = vec3<f32>(mix(0.022, 0.072, room_h)) * interior_tint;
    var night_luma = mix(0.32, 0.68, room_h);
    if (parallax_fade > 0.005) {
        let blind_drop = smoothstep(0.42, 0.94, room_blind) * 0.58;
        let pr = interior_room_parallax(
            vec2<f32>(fract(room_u), fract(room_v)),
            vec3<f32>(1.92, 2.40, 3.6),
            world_pos,
            win_right,
            win_up,
            geom_n,
            blind_drop,
            false,
            false,
        );
        day_room_col = mix(day_room_col, pr.day_tint * 0.62 * interior_tint, parallax_fade * 0.82);
        night_luma = mix(night_luma, clamp(pr.night_luma * mix(0.42, 0.76, room_h), 0.16, 0.92), parallax_fade);
    }

    let interior_col = mix(base_color * 0.42, day_room_col, 0.76);
    let mullion_col = mix(
        base_color * 1.45 + vec3<f32>(0.055, 0.050, 0.044),
        vec3<f32>(0.24, 0.21, 0.18),
        0.48,
    );
    let sill_col = mullion_col * vec3<f32>(1.28, 1.24, 1.16);
    let frame_col = mix(mullion_col, sill_col, sill_band);
    out.albedo_mix = mix(interior_col, frame_col, frame_mask);
    out.albedo_mix_w = 1.0;
    out.dusk_lit = select(select(0.0, 1.0, room_occ < 0.42), 1.0, material_id == 18u);
    out.room_warm = room_warm;
    out.emissive = room_temp * night_luma * (1.0 - frame_mask);
    return out;
}

struct CityLightDetail {
    albedo_mul: vec3<f32>,
    emission: vec3<f32>,
    roughness: f32,
};

// Procedural signage & architectural light shows for CITY_LIGHT (94) variants 1..3.
// Variant 0 is intentionally handled directly in shade_surface to keep authored hue,
// steady zero-time output, and zero daytime emission bit-exact.
fn city_light_variant_detail(
    base_color: vec3<f32>,
    variant: u32,
    material_position: vec3<f32>,
    geom_n: vec3<f32>,
    up: vec3<f32>,
    footprint: f32,
    solar_alt: f32,
    lights_on: bool,
) -> CityLightDetail {
    let wall_up_ref = select(up, vec3<f32>(1.0, 0.0, 0.0), abs(dot(geom_n, up)) > 0.92);
    let wall_right = normalize(cross(wall_up_ref, geom_n));
    let wall_u = dot(material_position, wall_right);
    let wall_v = dot(material_position, up);
    let px_m = max(footprint, 0.01);
    let time_s = g.temporal.w;

    let night = 1.0 - smoothstep(-0.10, 0.07, solar_alt);
    let dusk = 1.0 - smoothstep(-0.04, 0.14, solar_alt);
    let night_glow = max(night, dusk * 0.78);

    // Smoothly derive vivid hero + complementary accent from authored color.
    let hero_max = max(max(base_color.r, base_color.g), max(base_color.b, 0.08));
    let hero = clamp(base_color / hero_max, vec3<f32>(0.04), vec3<f32>(1.0));
    let accent = clamp(
        vec3<f32>(1.0 - hero.r * 0.76, 0.30 + hero.b * 0.70, 1.0 - hero.g * 0.72),
        vec3<f32>(0.08),
        vec3<f32>(1.0),
    );
    let warm_white = mix(vec3<f32>(1.0, 0.96, 0.90), hero, 0.18);

    // Variant 1: Giant LED Media Billboard (Times Square, Shibuya, Dotonbori, Las Vegas, Piccadilly).
    if (variant == 1u) {
        let su = fract(wall_u / 8.0);
        let sv = fract(wall_v / 4.0);
        let scell = floor(vec2<f32>(wall_u / 8.0, wall_v / 4.0));
        let s_seed = arch_hash2(scell);
        let aa_u = max(px_m / 8.0, 0.008);
        let aa_v = max(px_m / 4.0, 0.010);

        let bezel_u = 1.0 - smoothstep(0.038, 0.038 + aa_u, min(su, 1.0 - su));
        let bezel_v = 1.0 - smoothstep(0.055, 0.055 + aa_v, min(sv, 1.0 - sv));
        let bezel = clamp(max(bezel_u, bezel_v), 0.0, 1.0) * (1.0 - smoothstep(0.45, 2.5, px_m));
        let screen_mask = 1.0 - bezel;

        let anim = time_s * 0.32 + s_seed * 6.2831853;
        let grad_wave = 0.5 + 0.5 * sin(su * 4.4 + sv * 2.4 - anim);
        var graphic = mix(hero, accent, smoothstep(0.18, 0.82, grad_wave * 0.65 + (1.0 - sv) * 0.35));

        // Left luminous geometric emblem / animated equalizer bars.
        let bar_zone = smoothstep(0.07, 0.09, su) * (1.0 - smoothstep(0.35, 0.37, su))
            * smoothstep(0.24, 0.27, sv) * (1.0 - smoothstep(0.86, 0.89, sv));
        let bar_idx = floor(su * 18.0);
        let bar_f = fract(su * 18.0);
        let bar_h = 0.28 + 0.56 * (0.5 + 0.5 * sin(anim * 1.6 + bar_idx * 1.17));
        let bar_lit = bar_zone * step(sv, bar_h) * (1.0 - smoothstep(0.30, 0.42, abs(bar_f - 0.5)));
        graphic = mix(graphic, mix(accent, warm_white, 0.55), bar_lit * 0.85);

        // Upper-right bold headline & sub-headline glyph blocks.
        let head_zone = smoothstep(0.40, 0.43, su) * (1.0 - smoothstep(0.92, 0.94, su));
        let line1 = head_zone * (1.0 - smoothstep(0.07, 0.07 + aa_v, abs(sv - 0.72)));
        let line2 = head_zone * (1.0 - smoothstep(0.05, 0.05 + aa_v, abs(sv - 0.52)));
        let word_cell = floor(su * 16.0);
        let word_f = fract(su * 16.0);
        let word_gap = smoothstep(0.10, 0.22, word_f) * (1.0 - smoothstep(0.78, 0.90, word_f));
        let word_on1 = step(0.22, arch_hash2(vec2<f32>(word_cell, scell.x * 7.0 + scell.y * 13.0)));
        let word_on2 = step(0.30, arch_hash2(vec2<f32>(word_cell + 19.0, scell.x * 11.0 + scell.y * 5.0)));
        let headline = clamp(line1 * word_on1 + line2 * word_on2 * 0.85, 0.0, 1.0) * word_gap;
        graphic = mix(graphic, warm_white * 1.18, headline * 0.92);

        // Bottom scrolling marquee ticker strip.
        let ticker_band = smoothstep(0.08, 0.10, sv) * (1.0 - smoothstep(0.20, 0.22, sv));
        let scroll_u = fract(wall_u * 0.42 - time_s * 0.48 + s_seed * 5.0);
        let tick_block = step(0.32, arch_hash2(vec2<f32>(floor((wall_u * 0.42 - time_s * 0.48) * 6.0), scell.y + 3.0)))
            * (1.0 - smoothstep(0.32, 0.44, abs(fract(scroll_u * 6.0) - 0.5)));
        graphic = mix(graphic, mix(hero * 0.25, warm_white, tick_block), ticker_band * 0.82);

        // Subtle close-range dark LED diode pixel grid (0.08 m pitch, distance-faded).
        let px_grid_vis = 1.0 - smoothstep(0.012, 0.048, px_m);
        let diode_u = abs(fract(wall_u / 0.08) - 0.5);
        let diode_v = abs(fract(wall_v / 0.08) - 0.5);
        let diode_mask = 1.0 - smoothstep(0.32, 0.46, max(diode_u, diode_v)) * 0.26 * px_grid_vis;

        let pulse = 0.95 + 0.05 * sin(anim * 1.25);
        // ACES-safe vivid chroma calibration: bright enough to bloom with colored
        // halation without clipping to washed-out pure white.
        let day_hdr = mix(0.48, 0.86, headline * 0.50 + bar_lit * 0.30 + grad_wave * 0.20);
        let night_hdr = mix(1.65, 2.75, headline * 0.50 + bar_lit * 0.30 + grad_wave * 0.20);
        let hdr_gain = mix(day_hdr, night_hdr, night_glow) * pulse * select(0.0, 1.0, lights_on);

        let housing = mix(vec3<f32>(0.05, 0.055, 0.065), vec3<f32>(0.14), screen_mask);
        return CityLightDetail(
            housing,
            graphic * diode_mask * screen_mask * hdr_gain,
            mix(0.20, 0.42, bezel),
        );
    }

    // Variant 2: East-Asian Vertical / Horizontal Neon Blade Sign (Shinjuku, Kowloon, Dotonbori).
    if (variant == 2u) {
        let nu = fract(wall_u / 1.6);
        let nv = fract(wall_v / 4.0);
        let ncell = floor(vec2<f32>(wall_u / 1.6, wall_v / 4.0));
        let n_seed = arch_hash2(ncell);
        let aa_u = max(px_m / 1.6, 0.018);
        let aa_v = max(px_m / 4.0, 0.012);
        let detail_fade = 1.0 - smoothstep(0.35, 2.2, px_m);

        // Blazing outer neon tube border.
        let d_bu = abs(min(nu, 1.0 - nu) - 0.075);
        let d_bv = abs(min(nv, 1.0 - nv) - 0.042);
        let d_border = min(
            select(1.0, d_bu, nv > 0.032 && nv < 0.968),
            select(1.0, d_bv * 2.5, nu > 0.060 && nu < 0.940),
        );
        let border_tube = 1.0 - smoothstep(0.016, 0.016 + aa_u, d_border);
        let border_halo = exp(-d_border * d_border * 260.0) * 0.55;

        // 5 stacked stylized geometric kanji/katakana neon stroke blocks down the sign face.
        let inner_u = (nu - 0.14) / 0.72;
        let inner_v = (nv - 0.07) / 0.86;
        var glyph_tube = 0.0;
        var glyph_halo = 0.0;
        var glyph_accent = 0.0;
        if (inner_u > 0.0 && inner_u < 1.0 && inner_v > 0.0 && inner_v < 1.0) {
            let slot = floor(inner_v * 5.0);
            let gu = inner_u;
            let gv = fract(inner_v * 5.0);
            let g_seed = vec2<f32>(ncell.x * 13.0 + ncell.y * 7.0, slot + n_seed * 19.0);
            let h_top = arch_hash2(g_seed);
            let h_mid = arch_hash2(g_seed + vec2<f32>(5.3, 17.1));
            let h_ver = arch_hash2(g_seed + vec2<f32>(29.7, 3.9));
            let h_dia = arch_hash2(g_seed + vec2<f32>(43.1, 61.7));
            let pad = smoothstep(0.06, 0.12, gu) * (1.0 - smoothstep(0.88, 0.94, gu))
                * smoothstep(0.08, 0.14, gv) * (1.0 - smoothstep(0.86, 0.92, gv));
            var d_g = 1.0;
            if (h_top > 0.25) { d_g = min(d_g, abs(gv - 0.78)); }
            if (h_mid > 0.30) { d_g = min(d_g, abs(gv - 0.48)); }
            if (h_top < 0.72) { d_g = min(d_g, abs(gv - 0.20)); }
            if (h_ver > 0.22) { d_g = min(d_g, abs(gu - 0.50)); }
            if (h_ver > 0.58) { d_g = min(d_g, min(abs(gu - 0.22), abs(gu - 0.78))); }
            if (h_dia > 0.55) { d_g = min(d_g, abs((gu - 0.5) * 0.85 + (gv - 0.5) * 0.65)); }
            let g_aa = max(aa_u * 1.4, 0.032);
            glyph_tube = (1.0 - smoothstep(0.048, 0.048 + g_aa, d_g)) * pad;
            glyph_halo = exp(-d_g * d_g * 120.0) * pad * 0.52;
            glyph_accent = step(0.62, arch_hash2(g_seed + vec2<f32>(71.3, 11.7)));
        }

        // Pure saturated gas-discharge neon color (low white mix preserves blazing
        // magenta/cyan/vermilion/gold under ACES without white-wash clipping).
        let tube_core = mix(0.55, clamp(max(border_tube, glyph_tube), 0.0, 1.0), detail_fade);
        let tube_glow = mix(0.65, clamp(max(border_halo, glyph_halo), 0.0, 1.0), detail_fade);
        let pure_hero = pow(clamp(hero, vec3<f32>(0.02), vec3<f32>(1.0)), vec3<f32>(1.35));
        let pure_accent = pow(clamp(accent, vec3<f32>(0.02), vec3<f32>(1.0)), vec3<f32>(1.35));
        let neon_col = mix(pure_hero, pure_accent, glyph_accent * clamp(glyph_tube + glyph_halo, 0.0, 1.0));
        let hot_tube = mix(neon_col, vec3<f32>(1.0, 0.97, 0.95), tube_core * 0.14);
        let hum = 0.95 + 0.05 * sin(time_s * 2.1 + n_seed * 6.2831853);
        let night_hdr = (tube_core * 2.65 + tube_glow * 1.15) * hum * night_glow * select(0.0, 1.0, lights_on);
        // Clean dark sign housing with vivid painted graphic in daylight.
        let day_paint = mix(vec3<f32>(0.05, 0.055, 0.065), neon_col * 0.78, clamp(tube_core * 0.85 + tube_glow * 0.25, 0.0, 1.0));
        let day_subtle_glow = neon_col * (tube_core * 0.30) * (1.0 - night_glow) * select(0.0, 1.0, lights_on);

        return CityLightDetail(
            day_paint / max(base_color, vec3<f32>(0.02)),
            hot_tube * night_hdr + day_subtle_glow,
            mix(0.48, 0.16, tube_core),
        );
    }

    // Variant 3: Architectural Skyscraper Crown & Facade LED Light Show
    // (Victoria Harbour, Shanghai Bund, Dubai, Tokyo, Midtown crowns).
    // Invisible dark anodized aluminum trim by day; smooth continuous architectural
    // LED light ribbons at blue hour and night (no dotted wireframe look).
    let pure_h = pow(clamp(hero, vec3<f32>(0.02), vec3<f32>(1.0)), vec3<f32>(1.28));
    let pure_a = pow(clamp(accent, vec3<f32>(0.02), vec3<f32>(1.0)), vec3<f32>(1.28));
    let wave = 0.5 + 0.5 * sin(wall_u * 0.045 + wall_v * 0.032 - time_s * 0.55);
    let crown_col = mix(pure_h, mix(pure_h, pure_a, 0.38), wave * 0.45);
    let crown_core = mix(crown_col, vec3<f32>(1.0, 0.98, 0.95), 0.12);
    let blue_hour = max(night, dusk * 0.72);
    let crown_hdr = mix(1.85, 2.75, wave) * blue_hour * select(0.0, 1.0, lights_on);
    let day_trim = vec3<f32>(0.055, 0.060, 0.070) / max(base_color, vec3<f32>(0.02));

    return CityLightDetail(
        day_trim,
        crown_core * crown_hdr,
        0.24,
    );
}

// Crafted architectural walls & sculpted tiled/shingled/flat roofs.
// All hashes and geometric frame axes derive from f32 world positions/derivatives so
// Ordinary, Compact, and Half world interfaces stay tightly matched.
// `in_construction_height` is only read on non-roof construction walls where
// `WORLD_SKIP_UNUSED_ROOF_HEIGHT` always computes it identically.
fn building_surface_detail(
    in_color: vec3<f32>,
    material_id: u32,
    variant: u32,
    is_roof_mat: bool,
    patterned_azulejo: bool,
    in_construction_height: f32,
    material_position: vec3<f32>,
    base_normal: vec3<f32>,
    geom_n: vec3<f32>,
    cur_normal: vec3<f32>,
    cur_roughness: f32,
    up: vec3<f32>,
    east: vec3<f32>,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    footprint: f32,
    vertex_ao: f32,
    detail: f32,
) -> ArchSurfaceMod {
    var out = default_arch_mod(cur_normal, cur_roughness);
    let wall_micro_vis = (1.0 - smoothstep(0.06, 0.34, footprint)) * detail;
    let wall_mid_vis = (1.0 - smoothstep(0.45, 3.2, footprint)) * detail;
    let north = cross(up, east);

    // Per-building deterministic hue & value diversity (16 m divides 8192 m cleanly).
    if (!patterned_azulejo) {
        let bldg_cell = floor(material_position / 16.0);
        let bh1 = arch_hash3(bldg_cell);
        let bh2 = arch_hash3(bldg_cell + vec3<f32>(17.3, 41.9, 23.1));
        let bldg_val = 0.90 + 0.19 * bh1;
        let bldg_hue = mix(vec3<f32>(0.94, 0.97, 1.04), vec3<f32>(1.07, 1.00, 0.91), bh2);
        out.albedo_mul *= bldg_val * bldg_hue;
    }

    // Broad 12 m masonry/plaster weathering drift (hardware-filtered via textureSampleGrad).
    let w_uv = (material_position.xy + vec2<f32>(material_position.z * 0.61, -material_position.z * 0.43)) / 12.0;
    let w_n = sample_noise_planar(
        w_uv,
        (world_dx.xy + vec2<f32>(world_dx.z * 0.61, -world_dx.z * 0.43)) / 12.0,
        (world_dy.xy + vec2<f32>(world_dy.z * 0.61, -world_dy.z * 0.43)) / 12.0,
    );
    out.albedo_mul *= 0.87 + 0.22 * w_n.r;

    if (!is_roof_mat) {
        let wall_mask = 1.0 - smoothstep(0.30, 0.65, abs(dot(base_normal, up)));
        let wall_up_ref = select(up, vec3<f32>(1.0, 0.0, 0.0), abs(dot(geom_n, up)) > 0.92);
        let wall_right = normalize(cross(wall_up_ref, geom_n));
        let wall_u = dot(material_position, wall_right);
        let has_con_h = (material_id >= 81u && material_id <= 93u) || material_id == 119u;
        let wall_h_m = select(dot(material_position, up), in_construction_height, has_con_h);
        let du_x = vec2<f32>(dot(world_dx, wall_right), dot(world_dx, up));
        let du_y = vec2<f32>(dot(world_dy, wall_right), dot(world_dy, up));
        let course_m = fract(wall_h_m / 3.2) * 3.2;

        // 1. Wall micro-relief & mid-scale readable materiality (40-140 m shimmer-free).
        var wall_grad = vec3<f32>(0.0);
        let is_timber = material_id == 84u || material_id == 89u;
        let is_brick = material_id == 81u;
        let is_panel = material_id == 87u;
        let is_stone = material_id == 82u || material_id == 119u || material_id == 11u || material_id == 120u;
        if (is_timber) {
            // Horizontal clapboard / timber-frame course shading (0.22 m boards) + warm wood grain.
            if (wall_mid_vis > 0.005 && wall_mask > 0.005) {
                let grain_uv = vec2<f32>(wall_u / 2.6, wall_h_m / 0.65);
                let grain = sample_noise_planar(
                    grain_uv,
                    vec2<f32>(du_x.x / 2.6, du_x.y / 0.65),
                    vec2<f32>(du_y.x / 2.6, du_y.y / 0.65),
                );
                out.albedo_mul *= mix(1.0, 0.89 + 0.19 * grain.g, wall_mid_vis * wall_mask);
            }
            if (wall_micro_vis > 0.005 && wall_mask > 0.005) {
                let board_f = fract(wall_h_m / 0.22);
                let lap_shadow = smoothstep(0.76, 0.98, board_f) * wall_micro_vis * wall_mask;
                out.albedo_mul *= 1.0 - 0.18 * lap_shadow;
                out.ao_mul *= 1.0 - 0.12 * lap_shadow;
                wall_grad += up * (0.18 * lap_shadow - 0.05 * (board_f - 0.5) * wall_micro_vis * wall_mask);
                if (material_id == 84u) {
                    let post_f = fract(wall_u / 1.80);
                    let post_mask = (1.0 - smoothstep(0.035, 0.068, min(post_f, 1.0 - post_f)))
                        * wall_micro_vis * wall_mask;
                    out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.68, 0.62), post_mask * 0.70);
                }
            }
        } else if (!patterned_azulejo) {
            // Mid-scale mineral grain & trowel/masonry normal undulation readable at 40-140 m.
            if (wall_mid_vis > 0.005 && wall_mask > 0.005) {
                let wall_base_lod = base_lod_1024(du_x, du_y);
                let surf_slope_fine = sample_slope_planar_lod(
                    vec2<f32>(wall_u, wall_h_m) / 2.4,
                    wall_base_lod, 1.263034,
                );
                let surf_slope_broad = sample_slope_planar_lod(
                    vec2<f32>(wall_u, wall_h_m) / 6.4,
                    wall_base_lod, 2.678072,
                );
                let sf = (surf_slope_fine.rg - vec2<f32>(0.5)) * 2.0;
                let sb = (surf_slope_broad.ba - vec2<f32>(0.5)) * 2.0;
                let mottle_n = sample_noise_planar_lod(
                    vec2<f32>(wall_u, wall_h_m) / 3.6,
                    wall_base_lod, 1.847997,
                );

                if (is_stone) {
                    // Dressed ashlar stone courses (0.48 m x 0.96 m) + pitted limestone stratification
                    // so tall retaining plinths (e.g. Mostar) and stone facades read crisply at 40-140 m.
                    let stone_strata = textureSampleLevel(
                        rock_struct_tex, smooth_samp,
                        vec2<f32>(wall_u / 4.4, wall_h_m / 3.4),
                        max(0.0, wall_base_lod - 1.952),
                    );
                    var joint = 0.0;
                    if (wall_micro_vis > 0.005) {
                        let s_row = floor(wall_h_m / 0.48);
                        let s_row_f = fract(wall_h_m / 0.48);
                        let s_col_coord = (wall_u + fract(s_row * 0.5) * 0.96) / 0.96;
                        let s_col = floor(s_col_coord);
                        let s_col_f = fract(s_col_coord);
                        let block_h1 = arch_hash2(vec2<f32>(s_col, s_row));
                        let block_h2 = arch_hash2(vec2<f32>(s_col + 17.7, s_row + 31.3));
                        let j_h = smoothstep(0.86, 0.99, s_row_f);
                        let j_v = 1.0 - smoothstep(0.0, 0.058, min(s_col_f, 1.0 - s_col_f));
                        joint = max(j_h, j_v) * wall_micro_vis * wall_mask;
                        let block_tint = mix(vec3<f32>(0.93, 0.95, 0.99), vec3<f32>(1.06, 1.01, 0.93), block_h2);
                        out.albedo_mul *= mix(vec3<f32>(1.0), block_tint * (0.86 + 0.28 * block_h1), wall_micro_vis * wall_mask);
                        out.albedo_mul *= 1.0 - 0.24 * joint;
                        out.ao_mul *= 1.0 - 0.22 * joint;
                        wall_grad += up * (0.22 * j_h * wall_micro_vis * wall_mask);
                    }
                    // Mid-scale weathered limestone pitting & bedding tone (visible beyond 100 m).
                    let stone_mid = (0.86 + 0.26 * stone_strata.r) * (0.92 + 0.16 * mottle_n.g);
                    out.albedo_mul *= mix(1.0, stone_mid, wall_mid_vis * wall_mask);
                    wall_grad += (wall_right * sf.x + up * sf.y) * (0.20 * wall_mid_vis * wall_mask)
                        + (wall_right * sb.x + up * sb.y) * (0.10 * wall_mid_vis * wall_mask);
                    out.roughness = mix(min(cur_roughness, 0.80), 0.96, clamp(joint + 0.35 * (1.0 - stone_strata.g), 0.0, 1.0));
                } else if (is_brick) {
                    // Running-bond brick courses (0.32 m x 0.64 m) + kiln-batch tonal variation
                    // transitioning seamlessly into mipmapped brick mottle at 60-180 m.
                    var b_joint = 0.0;
                    if (wall_micro_vis > 0.005) {
                        let b_row = floor(wall_h_m / 0.32);
                        let b_row_f = fract(wall_h_m / 0.32);
                        let b_col_coord = (wall_u + fract(b_row * 0.5) * 0.64) / 0.64;
                        let b_col = floor(b_col_coord);
                        let b_col_f = fract(b_col_coord);
                        let brick_h1 = arch_hash2(vec2<f32>(b_col, b_row));
                        let brick_h2 = arch_hash2(vec2<f32>(b_col + 23.1, b_row + 7.9));
                        let bj_h = smoothstep(0.84, 0.98, b_row_f);
                        let bj_v = 1.0 - smoothstep(0.0, 0.065, min(b_col_f, 1.0 - b_col_f));
                        b_joint = max(bj_h, bj_v) * wall_micro_vis * wall_mask;
                        let brick_tint = mix(vec3<f32>(0.86, 0.80, 0.76), vec3<f32>(1.14, 1.04, 0.92), brick_h1);
                        let course_shift = 0.94 + 0.12 * arch_hash2(vec2<f32>(b_row, 13.7));
                        out.albedo_mul *= mix(vec3<f32>(1.0), brick_tint * course_shift, wall_micro_vis * wall_mask);
                        out.albedo_mul *= 1.0 - 0.22 * b_joint;
                        out.ao_mul *= 1.0 - 0.18 * b_joint;
                        wall_grad += up * (0.18 * bj_h * wall_micro_vis * wall_mask)
                            + wall_right * ((brick_h2 - 0.5) * 0.07 * wall_micro_vis * wall_mask);
                    }
                    // Mid-scale kiln-fired mottle keeps brick walls textured from 40-140 m up.
                    let kiln_n = sample_noise_planar_lod(
                        vec2<f32>(wall_u / 1.9, wall_h_m / 1.4),
                        wall_base_lod, 0.705,
                    );
                    let kiln_mod = mix(vec3<f32>(0.88, 0.85, 0.82), vec3<f32>(1.10, 1.04, 0.96), kiln_n.r * 0.6 + mottle_n.g * 0.4);
                    out.albedo_mul *= mix(vec3<f32>(1.0), kiln_mod, wall_mid_vis * wall_mask * 0.85);
                    wall_grad += (wall_right * sf.x + up * sf.y) * (0.16 * wall_mid_vis * wall_mask);
                    out.roughness = mix(max(cur_roughness, 0.82), 0.96, b_joint);
                } else if (is_panel) {
                    // Modern architectural cladding (PANEL_WALL 87):
                    // variant 3 = horizontal mechanical louver slats;
                    // default/variants 0..2 = crisp 1.2 m x 2.4 m anodized Alucobond / ceramic panel grid.
                    if (variant == 3u) {
                        let slat_f = fract(wall_h_m / 0.18);
                        let slat_vis = wall_micro_vis * wall_mask;
                        let slat_gap = smoothstep(0.72, 0.96, slat_f) * slat_vis;
                        out.albedo_mul *= mix(1.0, 0.56, slat_gap) * mix(1.0, 0.74, wall_mid_vis * wall_mask * 0.55);
                        out.ao_mul *= 1.0 - 0.34 * slat_gap;
                        wall_grad += up * (0.28 * (slat_f - 0.5) * slat_vis);
                        out.roughness = mix(0.38, 0.54, slat_gap);
                    } else {
                        var p_joint = 0.0;
                        var panel_sheen = 0.5;
                        if (wall_micro_vis > 0.005) {
                            let p_col = floor(wall_u / 1.2);
                            let p_row = floor(wall_h_m / 2.4);
                            let p_uf = fract(wall_u / 1.2);
                            let p_vf = fract(wall_h_m / 2.4);
                            let ph1 = arch_hash2(vec2<f32>(p_col, p_row));
                            let ph2 = arch_hash2(vec2<f32>(p_col + 29.3, p_row + 13.7));
                            panel_sheen = ph2;
                            let pj_u = 1.0 - smoothstep(0.0, 0.032, min(p_uf, 1.0 - p_uf));
                            let pj_v = 1.0 - smoothstep(0.0, 0.022, min(p_vf, 1.0 - p_vf));
                            p_joint = max(pj_u, pj_v) * wall_micro_vis * wall_mask;
                            let panel_tint = mix(vec3<f32>(0.93, 0.95, 0.98), vec3<f32>(1.06, 1.04, 1.00), ph1)
                                * (0.94 + 0.12 * ph2);
                            out.albedo_mul *= mix(vec3<f32>(1.0), panel_tint, wall_micro_vis * wall_mask);
                            out.albedo_mul *= 1.0 - 0.24 * p_joint;
                            out.ao_mul *= 1.0 - 0.20 * p_joint;
                            wall_grad += (wall_right * ((ph1 - 0.5) * 0.035) + up * (0.14 * pj_v)) * wall_micro_vis * wall_mask;
                        }
                        let mid_panel = mix(vec3<f32>(0.94, 0.96, 0.99), vec3<f32>(1.05, 1.03, 0.99), mottle_n.r);
                        out.albedo_mul *= mix(vec3<f32>(1.0), mid_panel, wall_mid_vis * wall_mask * 0.65);
                        wall_grad += (wall_right * sf.x + up * sf.y) * (0.06 * wall_mid_vis * wall_mask);
                        let satin_rough = mix(0.38, 0.56, panel_sheen);
                        out.roughness = select(
                            mix(satin_rough, 0.84, p_joint),
                            max(cur_roughness, 0.88),
                            variant == 2u,
                        );
                    }
                } else {
                    // Plaster / render / earthen / panel walls: organic trowel-plaster normal grain,
                    // mottled limewash patina, and faint underlying masonry ghosting.
                    let plaster_tint = mix(vec3<f32>(0.93, 0.94, 0.96), vec3<f32>(1.06, 1.02, 0.95), mottle_n.r * 0.65 + w_n.g * 0.35);
                    out.albedo_mul *= mix(vec3<f32>(1.0), plaster_tint * (0.91 + 0.18 * mottle_n.g), wall_mid_vis * wall_mask);
                    wall_grad += (wall_right * sf.x + up * sf.y) * (0.16 * wall_mid_vis * wall_mask)
                        + (wall_right * sb.x + up * sb.y) * (0.09 * wall_mid_vis * wall_mask);

                    if (wall_micro_vis > 0.005) {
                        // Subtle dressed-course / stucco-block relief on close plaster facades.
                        let m_row = floor(wall_h_m / 0.44);
                        let m_row_f = fract(wall_h_m / 0.44);
                        let m_col_coord = (wall_u + fract(m_row * 0.5) * 0.88) / 0.88;
                        let m_col = floor(m_col_coord);
                        let m_col_f = fract(m_col_coord);
                        let block_h = arch_hash2(vec2<f32>(m_col, m_row));
                        let m_joint_h = smoothstep(0.88, 0.99, m_row_f);
                        let m_joint_v = 1.0 - smoothstep(0.0, 0.055, min(m_col_f, 1.0 - m_col_f));
                        let m_joint = max(m_joint_h, m_joint_v) * wall_micro_vis * wall_mask * 0.36;
                        out.albedo_mul *= 1.0 + (block_h - 0.5) * 0.09 * wall_micro_vis * wall_mask * 0.45;
                        out.albedo_mul *= 1.0 - 0.14 * m_joint;
                        wall_grad += up * (0.09 * m_joint_h * wall_micro_vis * wall_mask * 0.42);
                    }
                    out.roughness = mix(max(cur_roughness, 0.78), 0.94, mottle_n.b * 0.55);
                }

                // Subtle vertical rain-weathering / runoff streaking from eaves & window ledges.
                let streak_uv = vec2<f32>(wall_u / 2.0, wall_h_m / 9.5);
                let streak_n = sample_noise_planar_lod(streak_uv, wall_base_lod, 1.0);
                let ledge_drip = max(smoothstep(1.9, 3.16, course_m), 1.0 - smoothstep(0.0, 1.2, course_m));
                let rain_streak = smoothstep(0.46, 0.84, streak_n.b * 0.72 + mottle_n.a * 0.28)
                    * (0.35 + 0.65 * ledge_drip) * wall_mid_vis * wall_mask;
                out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.84, 0.83, 0.80), rain_streak * 0.68);
            } else if (is_stone) {
                out.roughness = mix(min(cur_roughness, 0.80), 0.96, 0.175);
            } else if (is_brick) {
                out.roughness = max(cur_roughness, 0.82);
            } else if (is_panel) {
                out.roughness = select(select(0.46, 0.42, variant == 3u), max(cur_roughness, 0.88), variant == 2u);
            } else {
                out.roughness = mix(max(cur_roughness, 0.78), 0.94, 0.275);
            }
        }

        // 2. Wall-base ground splash-zone (bottom 0..1.4 m -> ~0.76x AO) + dressed stone plinth.
        let ground_anchor = clamp((1.0 - vertex_ao) * 1.45 + 0.28, 0.0, 1.0);
        let plinth_band = (1.0 - smoothstep(0.85, 1.35, course_m)) * wall_mask * detail;
        let ashlar_f = fract(wall_h_m / 0.36);
        let ashlar_joint = smoothstep(0.85, 0.98, ashlar_f) * plinth_band * wall_micro_vis;
        let plinth_tint = mix(vec3<f32>(1.0), vec3<f32>(0.82, 0.82, 0.79), plinth_band * ground_anchor * 0.58);
        out.albedo_mul *= plinth_tint * (1.0 - 0.20 * ashlar_joint);
        wall_grad += up * (0.14 * ashlar_joint);

        let splash = (1.0 - smoothstep(0.0, 1.4, course_m)) * wall_mask * detail;
        let splash_anchor = splash * (0.42 + 0.58 * ground_anchor);
        out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.76, 0.77, 0.71), splash_anchor * 0.68);
        out.ao_mul *= mix(1.0, 0.76, splash_anchor);
        // Direct ground/corner vertex-AO anchoring independent of geodetic story phase.
        out.ao_mul *= mix(1.0, 0.86, clamp(1.0 - vertex_ao, 0.0, 1.0) * wall_mask * detail);

        // 3. Under-eave shadow band (~0.84x AO) + crisp cornice lip highlight.
        let eaves_band = smoothstep(2.42, 3.16, course_m) * wall_mask * detail;
        out.ao_mul *= mix(1.0, 0.84, eaves_band * (0.72 + 0.28 * ground_anchor));
        let cornice_lip = smoothstep(2.26, 2.40, course_m)
            * (1.0 - smoothstep(2.42, 2.54, course_m))
            * wall_mask * wall_micro_vis;
        out.albedo_mul *= 1.0 + 0.11 * cornice_lip;
        wall_grad -= up * (0.16 * cornice_lip);

        let t_wall = wall_grad - cur_normal * dot(cur_normal, wall_grad);
        out.normal = normalize(cur_normal - t_wall);
        return out;
    }

    // Sculpted pitched tiled/slate/shingle/metal roofs AND textured gravel/membrane flat roofs.
    let ridge_raw = cross(geom_n, up);
    let slope_mag = length(ridge_raw);
    let pitched_mask = select(smoothstep(0.06, 0.24, slope_mag), 0.0, material_id == 91u);
    let flat_mask = (1.0 - pitched_mask) * detail;

    // Smooth classification between terracotta/clay barrel tile vs slate/shingle/kawara vs metal roofs.
    let warm_clay_hue = smoothstep(1.10, 1.28, in_color.r / max(in_color.g, 0.005));
    var clay_w = select(
        warm_clay_hue,
        max(warm_clay_hue, select(0.85, 0.35, variant == 1u)),
        material_id == 85u,
    );
    if (material_id == 86u || material_id == 88u || material_id == 90u || material_id == 91u || material_id == 92u) {
        clay_w = 0.0;
    }
    let is_metal_roof = material_id == 88u;

    var pitched_mul = vec3<f32>(1.0);
    var pitched_grad = vec3<f32>(0.0);
    var pitched_ao_drop = 0.0;
    var s_lip = 0.0;
    var roof_weather_r = 0.5;
    if (pitched_mask > 0.005) {
        let roof_ridge = select(east, ridge_raw / max(slope_mag, 1e-5), slope_mag > 0.02);
        let roof_downhill = normalize(cross(roof_ridge, geom_n));

        let r_u = dot(material_position, roof_ridge);
        let r_v = dot(material_position, roof_downhill);
        let r_du = abs(dot(world_dx, roof_ridge)) + abs(dot(world_dy, roof_ridge));
        let r_dv = abs(dot(world_dx, roof_downhill)) + abs(dot(world_dy, roof_downhill));
        // Band-limit discrete tile ribs/courses strictly below Nyquist (~0.5 * pitch)
        // so sub-pixel TAA Halton jitter never jumps across random floor(...) cells.
        let rib_vis = (1.0 - smoothstep(0.04, 0.14, r_du)) * pitched_mask * detail;
        let course_vis = (1.0 - smoothstep(0.06, 0.19, r_dv)) * pitched_mask * detail;
        let tile_cell_vis = rib_vis * course_vis;
        let tile_macro_vis = (1.0 - smoothstep(0.45, 3.0, max(r_du, r_dv))) * pitched_mask * detail;

        // Shared mid-scale hardware-filtered roof weathering (moss/soot patches & tile-bed relief)
        // readable cleanly from 40-200 m with zero shimmer.
        var roof_mottle = vec4<f32>(0.5);
        var roof_weather = vec4<f32>(0.5);
        var rs_g = vec2<f32>(0.0);
        if (tile_macro_vis > 0.005) {
            let r_dx_uv = vec2<f32>(dot(world_dx, roof_ridge), dot(world_dx, roof_downhill));
            let r_dy_uv = vec2<f32>(dot(world_dy, roof_ridge), dot(world_dy, roof_downhill));
            let roof_base_lod = base_lod_1024(r_dx_uv, r_dy_uv);
            roof_mottle = sample_noise_planar_lod(vec2<f32>(r_u, r_v) / 3.4, roof_base_lod, 1.765535);
            roof_weather = sample_noise_planar_lod(vec2<f32>(r_u, r_v) / 8.5, roof_base_lod, 3.087463);
            let roof_slope_n = sample_slope_planar_lod(vec2<f32>(r_u, r_v) / 2.4, roof_base_lod, 1.263034);
            rs_g = (roof_slope_n.rg - vec2<f32>(0.5)) * 2.0;
            roof_weather_r = roof_weather.r;
        }

        // A. Terracotta / warm clay barrel tiles (0.26 m ribs x 0.42 m courses + sun-baked mottle + moss/soot).
        var clay_mul = vec3<f32>(1.0);
        var clay_grad = vec3<f32>(0.0);
        var c_lip = 0.0;
        if (clay_w > 0.005) {
            let rib_phase = (r_u / 0.26) * 6.28318530718;
            let c_col = floor(r_u / 0.26);
            let c_row = floor(r_v / 0.42);
            let c_row_f = fract(r_v / 0.42);
            let c_tile_h = arch_hash2(vec2<f32>(c_col, c_row));
            let c_tile_h2 = arch_hash2(vec2<f32>(c_col + 13.7, c_row + 41.3));
            c_lip = smoothstep(0.78, 0.96, c_row_f) * course_vis;
            let c_rib_occ = mix(1.0, 0.80 + 0.22 * (sin(rib_phase) * 0.5 + 0.5), rib_vis);
            let c_tile_tint = mix(vec3<f32>(0.80, 0.72, 0.64), vec3<f32>(1.18, 1.06, 0.86), c_tile_h)
                * mix(0.92, 1.08, c_tile_h2);
            let c_mid_mottle = mix(vec3<f32>(0.84, 0.79, 0.74), vec3<f32>(1.12, 1.04, 0.92), roof_mottle.r * 0.65 + roof_weather.g * 0.35);
            let lichen = smoothstep(0.60, 0.85, roof_weather.g * 0.7 + roof_mottle.b * 0.3) * tile_macro_vis * 0.28;
            let clay_soot = smoothstep(0.62, 0.88, roof_weather.r) * tile_macro_vis * 0.22;
            clay_mul = mix(vec3<f32>(1.0), c_tile_tint, tile_cell_vis * 0.85)
                * mix(vec3<f32>(1.0), c_mid_mottle, tile_macro_vis * 0.80)
                * c_rib_occ
                * (1.0 - 0.22 * c_lip)
                * mix(vec3<f32>(1.0), vec3<f32>(0.78, 0.86, 0.62), lichen)
                * (1.0 - 0.22 * clay_soot);
            clay_grad = roof_ridge * (cos(rib_phase) * 0.40 * rib_vis + rs_g.x * 0.09 * tile_macro_vis)
                - roof_downhill * (0.30 * c_lip - rs_g.y * 0.09 * tile_macro_vis);
        }

        // B/C. Slate / wood shingle / Alpine / Japanese kawara OR standing-seam metal roofs.
        var slate_mul = vec3<f32>(1.0);
        var slate_grad = vec3<f32>(0.0);
        if (clay_w < 0.995) {
            if (is_metal_roof) {
                let m_col = floor(r_u / 0.60);
                let m_f = fract(r_u / 0.60);
                let m_sheet_h = arch_hash2(vec2<f32>(m_col, floor(r_v / 4.8)));
                let metal_sheet_vis = (1.0 - smoothstep(0.08, 0.28, r_du)) * pitched_mask * detail;
                let seam_vis = (1.0 - smoothstep(0.02, 0.10, r_du)) * pitched_mask * detail;
                let seam_edge = (1.0 - smoothstep(0.0, 0.085, min(m_f, 1.0 - m_f))) * seam_vis;
                let seam_slope = (smoothstep(0.0, 0.07, m_f) - smoothstep(0.93, 1.0, m_f)) * 2.0 - 1.0;
                let sheet_var = mix(0.5, m_sheet_h, metal_sheet_vis);
                let metal_patina = mix(vec3<f32>(0.88, 0.91, 0.95), vec3<f32>(1.08, 1.04, 0.98), roof_weather.r * 0.6 + sheet_var * 0.4);
                slate_mul = mix(vec3<f32>(1.0), metal_patina, tile_macro_vis * 0.85) * (1.0 - 0.24 * seam_edge);
                slate_grad = roof_ridge * (seam_slope * 0.28 * seam_edge + rs_g.x * 0.05 * tile_macro_vis)
                    + roof_downhill * (rs_g.y * 0.05 * tile_macro_vis);
                let s_row_f = fract(r_v / 0.38);
                s_lip = smoothstep(0.80, 0.97, s_row_f) * course_vis;
            } else {
                let s_row = floor(r_v / 0.38);
                let s_row_f = fract(r_v / 0.38);
                let s_col_coord = (r_u + fract(s_row * 0.5) * 0.32) / 0.32;
                let s_col = floor(s_col_coord);
                let s_col_f = fract(s_col_coord);
                let s_tile_h = arch_hash2(vec2<f32>(s_col, s_row));
                let s_tile_h2 = arch_hash2(vec2<f32>(s_col + 29.1, s_row + 11.7));
                s_lip = smoothstep(0.80, 0.97, s_row_f) * course_vis;
                let s_gap_vis = (1.0 - smoothstep(0.015, 0.075, r_du)) * pitched_mask * detail;
                let s_gap = (1.0 - smoothstep(0.0, 0.068, min(s_col_f, 1.0 - s_col_f))) * s_gap_vis;
                let s_tint = mix(vec3<f32>(0.84, 0.88, 0.96), vec3<f32>(1.14, 1.08, 0.98), s_tile_h);
                let s_mid_mottle = mix(vec3<f32>(0.86, 0.88, 0.92), vec3<f32>(1.12, 1.09, 1.02), roof_mottle.g * 0.6 + roof_weather.r * 0.4);
                let slate_moss = smoothstep(0.64, 0.88, roof_weather.b * 0.65 + roof_mottle.a * 0.35) * tile_macro_vis * 0.24;
                slate_mul = mix(vec3<f32>(1.0), s_tint, tile_cell_vis * 0.80)
                    * mix(vec3<f32>(1.0), s_mid_mottle, tile_macro_vis * 0.85)
                    * (1.0 - 0.26 * s_lip)
                    * (1.0 - 0.16 * s_gap)
                    * mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.82, 0.64), slate_moss);
                slate_grad = -roof_downhill * (0.28 * s_lip + (s_tile_h2 - 0.5) * 0.08 * tile_cell_vis - rs_g.y * 0.08 * tile_macro_vis)
                    + roof_ridge * ((s_tile_h - 0.5) * 0.07 * tile_cell_vis + rs_g.x * 0.08 * tile_macro_vis);
            }
        }
        pitched_mul = mix(slate_mul, clay_mul, clay_w);
        pitched_grad = mix(slate_grad, clay_grad, clay_w);
        pitched_ao_drop = mix(0.20 * s_lip, 0.18 * c_lip, clay_w);
    }

    // D. Flat urban roofs (FLAT_ROOF 91 or low-slope slabs): ballast gravel micro-texture,
    // tar-membrane roll seams (1.28 m), rainwater/soot weathering patches, and parapet edge AO.
    var flat_mul = vec3<f32>(1.0);
    var flat_grad = vec3<f32>(0.0);
    var flat_ao_mul = 1.0;
    var flat_rough = 0.90;
    if (flat_mask > 0.005) {
        let f_xz = vec2<f32>(dot(material_position, east), dot(material_position, north));
        let f_dx = vec2<f32>(dot(world_dx, east), dot(world_dx, north));
        let f_dy = vec2<f32>(dot(world_dy, east), dot(world_dy, north));
        let flat_micro_vis = (1.0 - smoothstep(0.08, 0.48, footprint)) * flat_mask;
        let flat_seam_vis = (1.0 - smoothstep(0.03, 0.14, footprint)) * flat_mask;
        let flat_mid_vis = (1.0 - smoothstep(0.8, 7.5, footprint)) * flat_mask;
        var f_patch = vec4<f32>(0.5);
        var f_stain = vec4<f32>(0.5);
        var f_gravel = vec4<f32>(0.5);
        var fg = vec2<f32>(0.0);
        if (flat_mid_vis > 0.005 || flat_micro_vis > 0.005) {
            let flat_base_lod = base_lod_1024(f_dx, f_dy);
            if (flat_mid_vis > 0.005) {
                f_patch = sample_noise_planar_lod(f_xz / 5.4, flat_base_lod, 2.432959);
                f_stain = sample_noise_planar_lod(f_xz / 11.5, flat_base_lod, 3.523562);
            }
            if (flat_micro_vis > 0.005) {
                f_gravel = sample_noise_planar_lod(f_xz / 1.5, flat_base_lod, 0.584963);
                let f_slope = sample_slope_planar_lod(f_xz / 1.8, flat_base_lod, 0.847997);
                fg = (f_slope.rg - vec2<f32>(0.5)) * 2.0;
            }
        }
        let membrane_f = fract(f_xz.x / 1.28);
        let tar_seam = (1.0 - smoothstep(0.0, 0.055, min(membrane_f, 1.0 - membrane_f))) * flat_seam_vis;
        let damp_stain = smoothstep(0.56, 0.86, f_stain.r * 0.65 + f_patch.g * 0.35) * flat_mid_vis;
        let parapet_edge = clamp((1.0 - vertex_ao) * 1.5, 0.0, 1.0) * flat_mask;
        let flat_val = (0.86 + 0.24 * f_patch.r) * (0.91 + 0.18 * f_gravel.g);
        let flat_tint = mix(vec3<f32>(0.95, 0.94, 0.91), vec3<f32>(0.84, 0.85, 0.87), f_stain.g);
        flat_mul = mix(vec3<f32>(1.0), flat_tint * flat_val, flat_mid_vis)
            * (1.0 - 0.18 * tar_seam)
            * mix(vec3<f32>(1.0), vec3<f32>(0.76, 0.77, 0.78), damp_stain * 0.68)
            * mix(vec3<f32>(1.0), vec3<f32>(0.80, 0.82, 0.77), parapet_edge * 0.55);
        flat_grad = (east * fg.x + north * fg.y) * (0.14 * flat_micro_vis)
            + east * (0.14 * tar_seam * select(-1.0, 1.0, membrane_f < 0.5));
        flat_ao_mul = 1.0 - 0.14 * parapet_edge - 0.10 * tar_seam;
        flat_rough = mix(0.90, 0.48, clamp(damp_stain * 0.80 + tar_seam * 0.45, 0.0, 1.0));

        // FLAT_ROOF (91) variant 1 = Rooftop Helipad: large 52 m period prevents
        // repeating pad grids on a single roof, weathered aviation paint, and
        // 4 restrained warm-amber perimeter markers at night.
        if (material_id == 91u && variant == 1u) {
            let pad_vis = (1.0 - smoothstep(1.2, 4.5, footprint)) * flat_mask;
            let pad_p = (fract(f_xz / 52.0) - vec2<f32>(0.5)) * 52.0;
            let pad_r = length(pad_p);
            let pad_aa = max(footprint * 1.15, 0.045);

            // Dark landing pad deck disk (r = 5.0 m).
            let pad_disk = (1.0 - smoothstep(4.95 - pad_aa, 4.95 + pad_aa, pad_r)) * pad_vis;
            flat_mul = mix(flat_mul, vec3<f32>(0.48, 0.50, 0.52), pad_disk * 0.55);

            // Weathered painted aviation yellow outer ring (r = 4.3 m).
            let ring_mask = (1.0 - smoothstep(0.22, 0.22 + pad_aa, abs(pad_r - 4.3))) * pad_vis;
            let h_legs = (1.0 - smoothstep(0.26, 0.26 + pad_aa, abs(abs(pad_p.x) - 1.05)))
                * (1.0 - smoothstep(1.90, 1.90 + pad_aa, abs(pad_p.y)));
            let h_bar = (1.0 - smoothstep(0.26, 0.26 + pad_aa, abs(pad_p.y)))
                * (1.0 - smoothstep(1.15, 1.15 + pad_aa, abs(pad_p.x)));
            let h_mask = clamp(max(h_legs, h_bar), 0.0, 1.0) * pad_vis;

            let paint_mask = clamp(max(ring_mask, h_mask), 0.0, 1.0);
            let paint_col = mix(vec3<f32>(0.68, 0.50, 0.08), vec3<f32>(0.74, 0.75, 0.74), h_mask);
            out.albedo_mix = paint_col;
            out.albedo_mix_w = paint_mask * 0.78;
            flat_rough = mix(flat_rough, 0.68, paint_mask);

            // 4 subtle warm-amber cardinal perimeter lights around r = 4.75 m.
            let ap = abs(pad_p);
            let sp = vec2<f32>(max(ap.x, ap.y), min(ap.x, ap.y));
            let d_card = length(sp - vec2<f32>(4.75, 0.0));
            let light_rad = max(0.18, footprint * 0.55);
            let card_on = 1.0 - smoothstep(light_rad * 0.5, light_rad * 1.35, d_card);
            out.emissive = vec3<f32>(0.95, 0.58, 0.14) * (card_on * 0.55 * flat_mask);
        }
    }

    out.albedo_mul *= mix(flat_mul, pitched_mul, pitched_mask);
    out.ao_mul *= mix(flat_ao_mul, 1.0 - pitched_ao_drop, pitched_mask);
    let roof_grad = mix(flat_grad, pitched_grad, pitched_mask);
    let t_roof = roof_grad - cur_normal * dot(cur_normal, roof_grad);
    out.normal = normalize(cur_normal - t_roof);

    // Specular sheen on sunlit pitched slate / kawara / metal roofs; matte gravel vs tar sheen on flat roofs.
    let sheen_eligible = select(1.0 - clay_w, 0.0, material_id == 91u || material_id == 92u);
    out.slate_sheen = pitched_mask * sheen_eligible * (1.0 - s_lip * 0.65);
    let pitched_rough = mix(
        mix(cur_roughness, min(cur_roughness, 0.42), out.slate_sheen * 0.68),
        mix(0.36, 0.54, roof_weather_r),
        select(0.0, 0.85, is_metal_roof),
    );
    out.roughness = mix(flat_rough, pitched_rough, pitched_mask);
    return out;
}

// Roads, urban ground slabs, historic cobble/setts, and rural country gravel/dirt lanes.
fn road_surface_detail(
    material_id: u32,
    material_position: vec3<f32>,
    cur_normal: vec3<f32>,
    cur_roughness: f32,
    east: vec3<f32>,
    north: vec3<f32>,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    footprint: f32,
    vertex_ao: f32,
    detail: f32,
) -> ArchSurfaceMod {
    var out = default_arch_mod(cur_normal, cur_roughness);
    let macro_vis = (1.0 - smoothstep(7.0, 52.0, footprint)) * detail;
    let edge_mask = clamp((1.0 - vertex_ao) * 1.65, 0.0, 1.0) * detail;
    if (macro_vis <= 0.005) {
        if (material_id == 7u) {
            out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.71, 0.67), edge_mask * 0.68);
            out.ao_mul *= mix(1.0, 0.82, edge_mask * 0.65);
            out.roughness = max(cur_roughness, 0.90);
        } else if (material_id == 8u || material_id == 122u) {
            out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.785, 0.67), clamp(edge_mask * 0.79, 0.0, 0.85) * 0.62);
            out.ao_mul *= mix(1.0, 0.84, edge_mask * 0.55);
            out.roughness = max(cur_roughness, 0.90);
        } else if (material_id == 123u || material_id == 124u || material_id == 126u || material_id == 127u) {
            out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.79, 0.68), edge_mask * 0.58);
            out.roughness = max(cur_roughness, 0.86);
        } else {
            out.albedo_mul *= vec3<f32>(0.83, 0.785, 0.685);
            out.roughness = max(cur_roughness, 0.92);
        }
        return out;
    }
    let micro_vis = (1.0 - smoothstep(0.08, 0.48, footprint)) * detail;
    let mid_vis = (1.0 - smoothstep(0.9, 7.0, footprint)) * detail;

    let p_xz = vec2<f32>(dot(material_position, east), dot(material_position, north));
    let dx_xz = vec2<f32>(dot(world_dx, east), dot(world_dx, north));
    let dy_xz = vec2<f32>(dot(world_dy, east), dot(world_dy, north));
    let road_base_lod = base_lod_1024(dx_xz, dy_xz);

    let n16 = sample_noise_planar_lod(p_xz / 16.0, road_base_lod, 4.0);
    var n4 = vec4<f32>(0.5);
    if (mid_vis > 0.005) {
        n4 = sample_noise_planar_lod(
            p_xz / 4.2 + (n16.rg - vec2<f32>(0.5)) * 0.14,
            road_base_lod, 2.070389,
        );
    }

    if (material_id == 7u) {
        // Weathered asphalt pavement: multi-scale crushed stone aggregate grain,
        // wheel-track roughness polish, tar-patch drift, and darkened curb/shoulder grit.
        var n_agg = vec4<f32>(0.5);
        var gm = vec2<f32>(0.0);
        if (micro_vis > 0.005) {
            n_agg = sample_noise_planar_lod(p_xz / 0.95, road_base_lod, -0.074001);
            let s_micro = sample_slope_planar_lod(p_xz / 1.25, road_base_lod, 0.321928);
            gm = (s_micro.rg - vec2<f32>(0.5)) * 2.0;
        }
        var n_repair = vec4<f32>(0.5);
        var gd = vec2<f32>(0.0);
        if (mid_vis > 0.005) {
            n_repair = textureSampleLevel(rock_struct_tex, smooth_samp, p_xz / 7.5, max(0.0, road_base_lod - 2.906891));
            let s_mid = sample_slope_planar_lod(p_xz / 6.2, road_base_lod, 2.632268);
            gd = (s_mid.ba - vec2<f32>(0.5)) * 2.0;
        }
        let grad = (east * gm.x + north * gm.y) * (0.15 * micro_vis)
            + (east * gd.x + north * gd.y) * (0.06 * mid_vis);
        let t_grad = grad - cur_normal * dot(cur_normal, grad);
        out.normal = normalize(cur_normal - t_grad);

        let patch_drift = (n16.r - 0.5) * 0.22 * macro_vis + (n4.g - 0.5) * 0.14 * mid_vis
            + (n_repair.r - 0.5) * 0.10 * mid_vis;
        let grain = ((n_agg.r - 0.5) * 0.14 + (n4.a - 0.5) * 0.10) * micro_vis;
        // Worn wheel-track roughness polish contrasting with coarser mineral aggregate shoulders.
        let tire_polish = smoothstep(0.36, 0.70, n4.r * 0.62 + n16.g * 0.38) * (1.0 - edge_mask * 0.85);
        let asphalt_tone = mix(vec3<f32>(1.02, 1.00, 0.96), vec3<f32>(0.90, 0.93, 0.98), tire_polish * 0.62);
        out.albedo_mul *= (1.0 + patch_drift + grain) * asphalt_tone;
        // Darkened curb / gutter grit & accumulated shoulder dust along road margins.
        out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.71, 0.67), edge_mask * 0.68);
        out.ao_mul *= mix(1.0, 0.82, edge_mask * 0.65);
        out.roughness = mix(max(cur_roughness, 0.90), 0.42, tire_polish * mid_vis * 0.82);
        return out;
    }

    if (material_id == 8u || material_id == 122u) {
        // Urban ground slabs (PAVED / GroundKind::Urban) & concrete walkways:
        // multi-scale weathered stone/concrete paver grit, warm-cool courtyard/block tonal breakup,
        // and subtle muted mossy/leafy verge pockets so urban ground never reads like a flat tabletop.
        let n_macro = sample_noise_planar_lod(p_xz / 42.0, road_base_lod, 5.392317);
        var n_grit = vec4<f32>(0.5);
        var gp = vec2<f32>(0.0);
        if (micro_vis > 0.005) {
            n_grit = sample_noise_planar_lod(p_xz / 1.35, road_base_lod, 0.432959);
            let s_pave = sample_slope_planar_lod(p_xz / 1.85, road_base_lod, 0.887525);
            gp = (s_pave.rg - vec2<f32>(0.5)) * 2.0;
        }
        var gs = vec2<f32>(0.0);
        if (mid_vis > 0.005) {
            let s_slab = sample_slope_planar_lod(p_xz / 7.5, road_base_lod, 2.906891);
            gs = (s_slab.ba - vec2<f32>(0.5)) * 2.0;
        }

        // Band-limited weathered concrete/stone paver grid (1.60 m slabs + 0.533 m sub-pavers).
        var joint = 0.0;
        var slab_tint = vec3<f32>(1.0);
        if (mid_vis > 0.005) {
            let slab_cell = floor(p_xz / 1.60);
            let slab_h1 = arch_hash2(slab_cell);
            let slab_h2 = arch_hash2(slab_cell + vec2<f32>(37.1, 19.3));
            slab_tint = mix(vec3<f32>(0.92, 0.93, 0.95), vec3<f32>(1.08, 1.05, 0.99), slab_h2)
                * (0.91 + 0.18 * slab_h1);
            if (micro_vis > 0.005) {
                let slab_f = fract(p_xz / 1.60);
                let slab_edge = max(
                    1.0 - smoothstep(0.0, 0.042, min(slab_f.x, 1.0 - slab_f.x)),
                    1.0 - smoothstep(0.0, 0.042, min(slab_f.y, 1.0 - slab_f.y)),
                ) * micro_vis;
                let sub_f = fract(p_xz / 0.5333333);
                let sub_vis = (1.0 - smoothstep(0.05, 0.24, footprint)) * detail;
                let sub_edge = max(
                    1.0 - smoothstep(0.0, 0.055, min(sub_f.x, 1.0 - sub_f.x)),
                    1.0 - smoothstep(0.0, 0.055, min(sub_f.y, 1.0 - sub_f.y)),
                ) * sub_vis * 0.55;
                joint = clamp(max(slab_edge, sub_edge), 0.0, 1.0);
            }
        }

        let grad = (east * gp.x + north * gp.y) * (0.14 * micro_vis)
            + (east * gs.x + north * gs.y) * (0.07 * mid_vis);
        let t_grad = grad - cur_normal * dot(cur_normal, grad);
        out.normal = normalize(cur_normal - t_grad);

        // Multi-scale warm-cool stone/concrete tonal breakup readable from 40-250 m.
        let block_warm = mix(vec3<f32>(0.91, 0.93, 0.97), vec3<f32>(1.08, 1.03, 0.94), n_macro.r * 0.55 + n16.g * 0.45);
        let mid_var = 0.87 + 0.24 * (n16.r * 0.55 + n4.g * 0.45);
        let grit_var = 0.93 + 0.14 * n_grit.r;
        out.albedo_mul *= mix(vec3<f32>(1.0), block_warm * mid_var, macro_vis)
            * mix(vec3<f32>(1.0), slab_tint * grit_var, micro_vis * 0.80 + mid_vis * 0.20)
            * (1.0 - 0.18 * joint);
        out.ao_mul *= 1.0 - 0.14 * joint;

        // Faint muted courtyard/verge mossy & leafy patina near building edges & sheltered pockets.
        let verge_pocket = smoothstep(0.60, 0.88, n16.b * 0.62 + n4.b * 0.38) * mid_vis;
        let moss_w = clamp(edge_mask * (0.58 + 0.42 * n4.g) + verge_pocket * 0.34, 0.0, 0.85);
        let moss_tint = mix(vec3<f32>(0.76, 0.79, 0.71), vec3<f32>(0.72, 0.78, 0.63), n_macro.g);
        out.albedo_mul *= mix(vec3<f32>(1.0), moss_tint, moss_w * 0.62);
        out.ao_mul *= mix(1.0, 0.84, edge_mask * 0.55);

        let worn_path = smoothstep(0.42, 0.78, n16.g * 0.55 + n4.r * 0.45) * (1.0 - moss_w * 0.75);
        out.roughness = mix(max(cur_roughness, 0.90), 0.58, worn_path * mid_vis * 0.65);
        return out;
    }

    if (material_id == 123u || material_id == 124u || material_id == 126u || material_id == 127u) {
        // Historic cobble, brick paving, stone setts & flagstone slabs:
        // band-limited per-stone tonal breakup, recessed joint micro-AO, normal grit & worn crown polish.
        let is_small_sett = material_id == 123u || material_id == 126u;
        let pitch = select(0.84, 0.42, is_small_sett);
        let sett_vis = (1.0 - smoothstep(pitch * 0.14, pitch * 0.62, footprint)) * detail;
        var p_joint = 0.0;
        var sett_tint = vec3<f32>(1.0);
        if (sett_vis > 0.005) {
            let p_row = floor(p_xz.y / pitch);
            let p_row_f = fract(p_xz.y / pitch);
            let p_col_coord = (p_xz.x + fract(p_row * 0.5) * pitch) / pitch;
            let p_col = floor(p_col_coord);
            let p_col_f = fract(p_col_coord);
            let p_h1 = arch_hash2(vec2<f32>(p_col, p_row));
            let p_h2 = arch_hash2(vec2<f32>(p_col + 19.7, p_row + 43.1));
            let j_h = 1.0 - smoothstep(0.0, 0.08, min(p_row_f, 1.0 - p_row_f));
            let j_v = 1.0 - smoothstep(0.0, 0.08, min(p_col_f, 1.0 - p_col_f));
            p_joint = max(j_h, j_v) * sett_vis;
            sett_tint = mix(vec3<f32>(0.88, 0.90, 0.94), vec3<f32>(1.12, 1.07, 0.98), p_h2) * (0.88 + 0.24 * p_h1);
        }

        var gs1 = vec2<f32>(0.0);
        if (micro_vis > 0.005) {
            let s_stone = sample_slope_planar_lod(p_xz / 1.45, road_base_lod, 0.536053);
            gs1 = (s_stone.rg - vec2<f32>(0.5)) * 2.0;
        }
        var gs2 = vec2<f32>(0.0);
        if (mid_vis > 0.005) {
            let s_broad = sample_slope_planar_lod(p_xz / 5.8, road_base_lod, 2.536053);
            gs2 = (s_broad.ba - vec2<f32>(0.5)) * 2.0;
        }
        let grad = (east * gs1.x + north * gs1.y) * (0.16 * micro_vis)
            + (east * gs2.x + north * gs2.y) * (0.07 * mid_vis);
        let t_grad = grad - cur_normal * dot(cur_normal, grad);
        out.normal = normalize(cur_normal - t_grad);

        let wear = smoothstep(0.36, 0.74, n16.r * 0.55 + n4.r * 0.45) * macro_vis;
        let drift = (n16.g - 0.5) * 0.20 * macro_vis + (n4.g - 0.5) * 0.12 * mid_vis;
        out.albedo_mul *= (1.0 + drift) * mix(vec3<f32>(1.0), sett_tint, sett_vis * 0.85) * (1.0 - 0.22 * p_joint);
        out.ao_mul *= 1.0 - 0.18 * p_joint;
        out.albedo_mul *= mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.79, 0.68), edge_mask * 0.58);
        out.roughness = mix(max(cur_roughness, 0.86), 0.48, wear * mid_vis * 0.72 * (1.0 - p_joint));
        return out;
    }

    // Rural country lanes, dirt tracks & gravel paths (9, 10, 125):
    // warm earthy limestone-gravel / ochre-dirt micro-relief + grassy verge shoulder patina.
    var n_pebble = vec4<f32>(0.5);
    var gp = vec2<f32>(0.0);
    if (micro_vis > 0.005) {
        n_pebble = sample_noise_planar_lod(p_xz / 0.95, road_base_lod, -0.074001);
        let s_peb = sample_slope_planar_lod(p_xz / 1.25, road_base_lod, 0.321928);
        gp = (s_peb.rg - vec2<f32>(0.5)) * 2.0;
    }
    var gr = vec2<f32>(0.0);
    if (mid_vis > 0.005) {
        let s_rut = sample_slope_planar_lod(p_xz / 6.5, road_base_lod, 2.700440);
        gr = (s_rut.ba - vec2<f32>(0.5)) * 2.0;
    }
    let gravel_grad = (east * gp.x + north * gp.y) * (0.17 * micro_vis)
        + (east * gr.x + north * gr.y) * (0.09 * mid_vis);
    let t_gravel = gravel_grad - cur_normal * dot(cur_normal, gravel_grad);
    out.normal = normalize(cur_normal - t_gravel);

    let mottle = clamp(0.5 + (n16.g - 0.5) * 0.55 + (n4.r - 0.5) * 0.35 + (n_pebble.r - 0.5) * 0.30 * micro_vis, 0.0, 1.0);
    let gravel_col = mix(vec3<f32>(0.72, 0.67, 0.57), vec3<f32>(0.94, 0.90, 0.80), mottle);
    out.albedo_mul *= gravel_col;
    // Feathered grassy-verge / mossy earth patina along rural path margins.
    let verge = clamp(edge_mask * (0.65 + 0.55 * n4.g) + smoothstep(0.68, 0.92, n4.b) * 0.22 * mid_vis, 0.0, 1.0);
    out.albedo_mul = mix(out.albedo_mul, out.albedo_mul * vec3<f32>(0.68, 0.78, 0.54), verge * 0.55);
    out.roughness = max(cur_roughness, 0.92);
    return out;
}

// Fast 2-layer procedural expanding concentric raindrop ring gradient (~15 ALU, 0 textures)
// for wet puddles during active liquid rain within 45 m of the camera.
fn raindrop_ripple_grad(p_xz: vec2<f32>, time_s: f32, precip: f32) -> vec2<f32> {
    var grad = vec2<f32>(0.0);
    let rain_rate = clamp(precip, 0.0, 1.0);
    for (var i = 0u; i < 2u; i += 1u) {
        let scale = select(1.82, 2.70, i == 1u);
        let offset = select(vec2<f32>(0.0, 0.0), vec2<f32>(13.7, 29.3), i == 1u);
        let q = p_xz * scale + offset;
        let cell = floor(q);
        let f = fract(q);
        let h1 = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
        let h2 = fract(sin(dot(cell, vec2<f32>(269.5, 183.3))) * 43758.5453);
        let center = vec2<f32>(0.22 + 0.56 * h1, 0.22 + 0.56 * h2);
        let life = fract(time_s * select(1.35, 1.75, i == 1u) + h1 * 6.283 + h2 * 3.17);
        let delta = f - center;
        let dist = length(delta);
        let radius = life * 0.46;
        let ring_d = dist - radius;
        let env = exp(-ring_d * ring_d * 180.0) * (1.0 - life) * smoothstep(0.0, 0.08, life);
        let wave_slope = cos(ring_d * 38.0) * env;
        let dir = delta / max(dist, 0.015);
        grad += dir * (wave_slope * select(0.11, 0.08, i == 1u));
    }
    return grad * rain_rate;
}

fn shade_surface(
    in: VsOut,
    vehicle_uv_dx: vec2<f32>,
    vehicle_uv_dy: vec2<f32>,
    foliage_card: vec4<f32>,
) -> vec4<f32> {
    if (!TERRAIN_ONLY && in.height_emissive.y > 0.5) {
        return vec4<f32>(in.color * 1.4, 1.0);
    }
    let material_id = (in.face_mat >> 5u) & 255u;
    let is_highrise = !TERRAIN_ONLY && RARE_SURFACES && material_id >= 103u && material_id <= 118u;
    let blended_terrain = !ARCH_ONLY && dot(in.terrain_weights, vec4<f32>(1.0)) > 0.0;
    let natural_ground = !ARCH_ONLY && (TERRAIN_ONLY
        || blended_terrain
        || (material_id >= 2u && material_id <= 6u)
        || (material_id >= 66u && material_id <= 70u)
        || (material_id >= 72u && material_id <= 78u));
    var ground_weights = vec4<f32>(0.0);
    var ground_subweights = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    var gw_norm = vec4<f32>(0.0);
    var salt_w = 0.0;
    var wetland_w = 0.0;
    var glacier_w = 0.0;
    if (!ARCH_ONLY && natural_ground) {
        ground_weights = in.terrain_weights;
        ground_subweights = in.terrain_subweights;
        if (!blended_terrain) {
            if (material_id == 4u || material_id == 69u) {
                ground_weights = vec4<f32>(0.0, 0.0, 1.0, 0.0);
            } else if (material_id == 5u || material_id == 68u) {
                ground_weights = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            } else if (material_id == 2u || material_id == 6u || material_id == 66u || material_id == 67u || material_id == 77u || material_id == 78u) {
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
        gw_norm = max(ground_weights, vec4<f32>(0.0)) / max(dot(max(ground_weights, vec4<f32>(0.0)), vec4<f32>(1.0)), 1e-5);
        salt_w = gw_norm.x * ground_subweights.z;
        wetland_w = gw_norm.y * ground_subweights.y;
        glacier_w = gw_norm.w * ground_subweights.y;
    }
    let is_vehicle = !TERRAIN_ONLY && VEHICLE_SURFACES && material_id >= 96u && material_id <= 102u;
    let is_foliage = !TERRAIN_ONLY && material_id >= 22u && material_id < 66u;
    let is_foliage_card = is_foliage && ((in.face_mat & (1u << 13u)) != 0u);
    var layer = 0u;
    var patterned_azulejo = false;
    var matte_corrugated = false;
    var named_roof_finish = false;
    var tile_stamped_metal = false;
    var period_m = 16.0;
    if (!TERRAIN_ONLY) {
        layer = select(min(material_id, 22u), 14u, is_foliage);
        // Expanded persistent surface semantics reuse physical art rather than
        // consuming one atlas layer per authored colour family. Keep this mapping
        // in sync with atlas::material_traits.
        switch material_id {
            case 66u: { layer = 2u; } // soil -> sand/aggregate grain
            case 67u: { layer = 2u; } // salt/gypsum -> fine granular crust
            case 68u: { layer = 5u; } // ice -> snow/ice grain
            case 69u: { layer = 4u; } // volcanic -> rock grain
            case 70u: { layer = 3u; } // wetland/peat -> organic ground
            case 71u: { layer = 16u; } // aviation beacon -> painted metal
            case 72u: { layer = 3u; } // growing crop -> vegetated ground
            case 73u: { layer = 3u; } // flower field -> vegetated ground
            case 74u: { layer = 3u; } // orchard surface -> vegetated ground
            case 75u: { layer = 3u; } // vineyard surface -> vegetated ground
            case 76u: { layer = 3u; } // meadow surface -> vegetated ground
            case 77u: { layer = 2u; } // dormant field -> dry aggregate
            case 78u: { layer = 2u; } // harvested field -> soil/stubble
            case 79u: { layer = 16u; } // landmark lamp -> painted metal
            case 80u: { layer = 16u; } // landmark sparkle fixture -> painted metal
            case 81u: { layer = 23u; }
            case 82u: { layer = 24u; }
            case 83u: { layer = 25u; }
            case 84u: { layer = 26u; }
            case 85u: { layer = 27u; }
            case 86u: { layer = 28u; }
            case 87u: { layer = 29u; }
            case 88u: { layer = 30u; }
            case 89u: { layer = 31u; }
            case 90u: { layer = 32u; }
            case 91u: { layer = 33u; }
            case 92u: { layer = 34u; }
            case 93u: { layer = 35u; }
            case 94u, 95u: { layer = 16u; }
            case 119u: { layer = 36u; }
            case 120u: { layer = 37u; }
            case 121u: { layer = 38u; }
            case 122u: { layer = 39u; }
            case 123u: { layer = 40u; }
            case 124u: { layer = 41u; }
            case 125u: { layer = 42u; }
            case 126u: { layer = 43u; }
            case 127u: { layer = 44u; }
            default: {}
        }
        // Bits 13..14 are material-scoped; water and vehicle context is unchanged.
        if (((in.face_mat >> 13u) & 3u) == 1u) {
            switch material_id {
                case 87u, 88u: { layer = 45u; }
                case 85u: { layer = 46u; }
                case 82u: { layer = 47u; }
                case 84u: { layer = 48u; }
                case 90u: { layer = 49u; }
                case 93u: { layer = 53u; }
                default: {}
            }
        }
        patterned_azulejo = ((in.face_mat >> 13u) & 3u) == 2u && material_id == 93u;
        if patterned_azulejo { layer = 54u; }
        matte_corrugated = ((in.face_mat >> 13u) & 3u) == 2u
            && (material_id == 87u || material_id == 88u);
        if matte_corrugated { layer = 45u; }
        if ((in.face_mat >> 13u) & 3u) == 2u && material_id == 84u { layer = 50u; }
        named_roof_finish = material_id == 12u && ((in.face_mat >> 13u) & 3u) != 0u;
        if named_roof_finish {
            switch ((in.face_mat >> 13u) & 3u) {
                case 1u: { layer = 51u; }
                case 2u: { layer = 52u; }
                case 3u: { layer = 33u; }
                default: {}
            }
        }
        tile_stamped_metal = ((in.face_mat >> 13u) & 3u) == 3u && material_id == 88u;
        if tile_stamped_metal { layer = 27u; }
        switch layer {
            case 3u: { period_m = 32.0; }
            case 4u: { period_m = 64.0; }
            case 14u: { period_m = 8.0; }
            case 11u, 12u: { period_m = 4.0; }
            case 13u: { period_m = 2.0; }
            case 37u: { period_m = 8.0; }
            case 38u: { period_m = 4.0; }
            case 7u: { period_m = 8.0; }
            case 10u, 39u, 42u, 44u: { period_m = 4.0; }
            case 40u, 41u, 43u: { period_m = 2.0; }
            default: {}
        }
    }
    let material_detail = 1.0 - smoothstep(48.0, 512.0, in.sample_pitch_m);
    var base_normal = normalize(in.base_normal);
    if (!TERRAIN_ONLY && material_id == 1u) {
        let ellipsoid = in.world_pos - g.planet_center.xyz;
        base_normal = normalize(ellipsoid * vec3<f32>(1.0, 1.0, 1.0067395));
    }
    let material_position = in.world_pos + g.material_origin.xyz;
    let world_dx = dpdx(in.world_pos);
    let world_dy = dpdy(in.world_pos);
    let water_footprint = max(length(world_dx), length(world_dy));
    var tower = HighriseSample(0.0, in.color, 0.75, vec3<f32>(0.0));
    if is_highrise { tower = highrise_material(in, material_id); }
    var surface_material = MaterialSample(0.0, base_normal, 0.93);
    var water = WaterSurface(base_normal, 0.15, 0.5);
    let water_kind = (in.face_mat >> 13u) & 3u;
    let pc = g.planet_center.xyz;
    let up = normalize(in.world_pos - pc);
    // Curvature-corrected camera-relative height above mean sea level avoids
    // 0.5 m f32 quantization stairsteps near Earth's 6.37e6 m radius.
    let cam_r = length(pc);
    let cam_up = -pc / max(cam_r, 1.0);
    let rel_up_m = dot(in.world_pos, cam_up);
    let horiz_sq = max(dot(in.world_pos, in.world_pos) - rel_up_m * rel_up_m, 0.0);
    let elev_above_sea_m = (cam_r - g.planet_center.w) + rel_up_m
        + horiz_sq / (2.0 * max(g.planet_center.w, 1000.0));
    var terrain_surface = TerrainSurface(in.color, base_normal, 0.93, 1.0, 0.0, 0.0, 0.55);
    if (!TERRAIN_ONLY && material_id == 94u) {
        surface_material = MaterialSample(0.0, base_normal, 1.0);
    } else if (is_highrise) {
        surface_material = MaterialSample(0.0, base_normal, tower.roughness);
    } else if (!TERRAIN_ONLY && RARE_SURFACES && material_id == 95u) {
        surface_material = MaterialSample(0.0, base_normal, 0.28);
    } else if (is_vehicle) {
        surface_material = MaterialSample(0.0, base_normal, vehicle_material(material_id).roughness);
    } else if (!TERRAIN_ONLY && material_id == 1u) {
        // Minimal safe fallback for rare inline landmark fountains; all real
        // ocean/lake/river batches render in the dedicated `water_pass`.
        if (material_detail > 0.0) {
            let water_shelter = water_exposure(water_kind);
            water = water_surface(material_position, base_normal,
                (length(g.wind.xy) + g.wind.w * 0.25) * water_shelter.x,
                g.surface.y * water_shelter.y, g.weather2.x, water_footprint);
        }
        surface_material = MaterialSample(0.0, water.normal, water.roughness);
    } else if (!ARCH_ONLY && natural_ground) {
        if (material_id >= 72u && material_id <= 78u) {
            terrain_surface = farmland_surface_material(
                in.color, material_position, in.world_pos, base_normal, up,
                material_id, in.sample_pitch_m, world_dx, world_dy,
                g.wind.xy * g.temporal.w,
            );
        } else {
            // Strictly tropical/subtropical humid cloud forests (Hawaii, Moorea,
            // Amazon, Andes); temperate/alpine coasts & mountains keep full rock
            // cliffs, emergent outcrops, scree chutes, and scrub/moorland geology.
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
        surface_material = MaterialSample(0.0, terrain_surface.normal, terrain_surface.roughness);
    } else if (!TERRAIN_ONLY && ((material_id >= 81u && material_id <= 93u) || material_id == 119u || named_roof_finish)) {
        surface_material = construction_material(in.height_emissive.x, material_position, in.world_pos,
            base_normal, layer, material_id, world_dx, world_dy, material_detail);
        if matte_corrugated {
            surface_material.roughness = max(surface_material.roughness, 0.9);
        }
        if tile_stamped_metal {
            // A continuous coated sheet shares the crown profile, not ceramic firing.
            surface_material.tone *= 0.25;
            let sr2 = surface_material.roughness * surface_material.roughness;
            let filtered_variance = max(sr2 * sr2 - 0.20151121, 0.0);
            surface_material.roughness = sqrt(sqrt(0.06765201 + filtered_variance));
        }
    } else if (is_foliage) {
        // Near leaf cards keep their bent volumetric canopy normal cleanly;
        // distant chunk-baked trees get strong 3D multi-octave clump normal
        // perturbation ("broccoli" volume) and grazing-edge silhouette fraying.
        var canopy_n = base_normal;
        var canopy_tone = 0.0;
        if (!is_foliage_card && material_detail > 0.0) {
            let p_clump = material_position;
            let clump_base_lod = 0.5 * log2(max(max(dot(world_dx, world_dx), dot(world_dy, world_dy)), 1e-12)) + 10.0;
            let uv_a = (p_clump.xy + vec2<f32>(p_clump.z * 0.67, -p_clump.z * 0.41)) / 8.0;
            let clump_n = sample_noise_planar_lod(uv_a, clump_base_lod, 3.0);
            let uv_b = (p_clump.yz + vec2<f32>(p_clump.x * 0.53, p_clump.x * 0.79)) / 18.0;
            let clump_m = sample_noise_planar_lod(uv_b, clump_base_lod, 4.169925);
            let perturb = vec3<f32>(
                (clump_n.r - 0.5) * 1.15 + (clump_m.g - 0.5) * 0.65,
                (clump_n.g - 0.5) * 1.05 + (clump_m.r - 0.5) * 0.55,
                (clump_n.b - 0.5) * 1.15 + (clump_m.b - 0.5) * 0.65,
            ) * (0.75 * material_detail);
            let tangent_p = perturb - base_normal * dot(base_normal, perturb);
            canopy_n = normalize(base_normal + tangent_p);
            canopy_tone = ((clump_n.r - 0.5) * 0.48 + (clump_m.a - 0.5) * 0.36) * material_detail;
        }
        surface_material = MaterialSample(canopy_tone, canopy_n, 0.94);
    } else if (!TERRAIN_ONLY && ((material_id >= 7u && material_id <= 10u) || material_id == 125u)) {
        // Asphalt, generic urban paving, gravel & dirt paths are shaded by
        // `road_surface_detail` below; skip redundant atlas triplanar sampling.
        surface_material = MaterialSample(0.0, base_normal, 0.88);
    } else if (!TERRAIN_ONLY) {
        surface_material = sample_material_grad(material_position,
            base_normal, layer, period_m, material_detail, world_dx, world_dy);
    }
    let is_arch_window = !TERRAIN_ONLY && (material_id == 15u || material_id == 18u);
    let is_roof_mat = !TERRAIN_ONLY && (material_id == 12u || material_id == 85u || material_id == 86u
        || material_id == 88u || material_id == 90u || material_id == 91u
        || material_id == 92u || named_roof_finish);
    let is_building_arch = !TERRAIN_ONLY && ((material_id >= 81u && material_id <= 93u)
        || (material_id >= 119u && material_id <= 121u)
        || material_id == 11u || material_id == 12u || named_roof_finish);
    let is_road_surface = !TERRAIN_ONLY && ((material_id >= 7u && material_id <= 10u)
        || (material_id >= 122u && material_id <= 127u));
    var geom_n = base_normal;
    if (is_arch_window || is_building_arch || is_highrise || (!TERRAIN_ONLY && material_id == 94u)) {
        let plane = cross(world_dx, world_dy);
        let plane_len = length(plane);
        geom_n = select(
            base_normal,
            plane * (select(-1.0, 1.0, dot(plane, base_normal) >= 0.0) / plane_len),
            plane_len > 1e-8,
        );
    }
    var arch_east = vec3<f32>(1.0, 0.0, 0.0);
    var arch_north = vec3<f32>(0.0, 0.0, 1.0);
    if (is_building_arch || is_road_surface || (!TERRAIN_ONLY && material_id == 13u)) {
        let arch_pole_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
        arch_east = normalize(cross(arch_pole_ref, up));
        arch_north = cross(up, arch_east);
    }
    var hr_metal_mask = 0.0;
    var hr_ao_mul = 1.0;
    if (is_highrise) {
        let hr = highrise_curtain_wall_detail(
            tower, in.color, material_id, (in.face_mat >> 13u) & 3u,
            in.height_emissive.x, material_position, in.world_pos, geom_n, up,
            world_dx, world_dy, water_footprint, material_detail,
        );
        tower.color = hr.color;
        tower.glass = hr.glass;
        tower.roughness = hr.roughness;
        tower.emission = hr.emission;
        surface_material.normal = hr.normal;
        surface_material.roughness = hr.roughness;
        hr_metal_mask = hr.metal_mask;
        hr_ao_mul = hr.ao_mul;
    }
    var arch_mod = default_arch_mod(surface_material.normal, surface_material.roughness);
    if (is_arch_window) {
        arch_mod = window_glazing_detail(
            in.color, material_id, (in.face_mat >> 13u) & 3u,
            material_position, in.world_pos, geom_n, up, world_dx, world_dy, material_detail,
        );
        surface_material.normal = arch_mod.normal;
        surface_material.roughness = arch_mod.roughness;
    } else if (is_building_arch) {
        arch_mod = building_surface_detail(
            in.color, material_id, (in.face_mat >> 13u) & 3u, is_roof_mat, patterned_azulejo,
            in.height_emissive.x, material_position, base_normal, geom_n, surface_material.normal,
            surface_material.roughness, up, arch_east, world_dx, world_dy,
            water_footprint, in.ao, material_detail,
        );
        surface_material.normal = arch_mod.normal;
        surface_material.roughness = arch_mod.roughness;
    } else if (is_road_surface) {
        arch_mod = road_surface_detail(
            material_id, material_position, surface_material.normal, surface_material.roughness,
            arch_east, arch_north, world_dx, world_dy, water_footprint, in.ao, material_detail,
        );
        surface_material.normal = arch_mod.normal;
        surface_material.roughness = arch_mod.roughness;
    }
    // World-anchored vertical bark furrow normal & albedo micro-detail on close-up
    // 3D tree trunks/branches (`material_id == 13u`, material::TRUNK).
    var bark_albedo_mul = vec3<f32>(1.0);
    var bark_ao_mul = 1.0;
    if (!TERRAIN_ONLY && material_id == 13u && material_detail > 0.0) {
        let bark_vis = (1.0 - smoothstep(0.04, 0.25, water_footprint)) * material_detail;
        if (bark_vis > 0.005) {
            let b_p = vec3<f32>(
                dot(material_position, arch_east),
                dot(material_position, up),
                dot(material_position, arch_north),
            );
            let bn = vec3<f32>(
                dot(base_normal, arch_east),
                dot(base_normal, up),
                dot(base_normal, arch_north),
            );
            let bw2 = bn * bn;
            let bw_raw = (bw2 * bw2) / max(dot(bw2, bw2), 1e-5);
            let bw_trim = max(bw_raw - vec3<f32>(0.04), vec3<f32>(0.0));
            let bw = bw_trim / max(bw_trim.x + bw_trim.y + bw_trim.z, 1e-5);
            let bark_base_lod = 0.5 * log2(max(max(dot(world_dx, world_dx), dot(world_dy, world_dy)), 1e-12)) + 10.0;
            // Vertically elongated bark ridges (~0.12 m horizontal pitch, ~0.55 m tall plates).
            let inv_u = 1.0 / 1.45;
            let inv_v = 1.0 / 6.2;
            let inv_nu = 1.0 / 1.85;
            let inv_nv = 1.0 / 7.8;
            var bark_grad = vec3<f32>(0.0);
            var bark_n = vec4<f32>(0.0);
            if (bw.x > 0.0) {
                let s = sample_slope_planar_lod(
                    vec2<f32>(b_p.z * inv_u, b_p.y * inv_v),
                    bark_base_lod, 0.536053,
                );
                let d = (s.rg - vec2<f32>(0.5)) * 2.0;
                bark_grad += (arch_north * d.x + up * (d.y * 0.34)) * bw.x;
                bark_n += sample_noise_planar_lod(
                    vec2<f32>(b_p.z * inv_nu, b_p.y * inv_nv),
                    bark_base_lod, 0.887525,
                ) * bw.x;
            }
            if (bw.z > 0.0) {
                let s = sample_slope_planar_lod(
                    vec2<f32>(b_p.x * inv_u, b_p.y * inv_v) + vec2<f32>(0.37, 0.19),
                    bark_base_lod, 0.536053,
                );
                let d = (s.rg - vec2<f32>(0.5)) * 2.0;
                bark_grad += (arch_east * d.x + up * (d.y * 0.34)) * bw.z;
                bark_n += sample_noise_planar_lod(
                    vec2<f32>(b_p.x * inv_nu, b_p.y * inv_nv) + vec2<f32>(0.37, 0.19),
                    bark_base_lod, 0.887525,
                ) * bw.z;
            }
            if (bw.y > 0.0) {
                let s = sample_slope_planar_lod(
                    vec2<f32>(b_p.x * inv_u, b_p.z * inv_u) + vec2<f32>(0.13, 0.61),
                    bark_base_lod, 0.536053,
                );
                let d = (s.rg - vec2<f32>(0.5)) * 2.0;
                bark_grad += (arch_east * d.x + arch_north * d.y) * (0.65 * bw.y);
                bark_n += sample_noise_planar_lod(
                    vec2<f32>(b_p.x * inv_nu, b_p.z * inv_nu) + vec2<f32>(0.13, 0.61),
                    bark_base_lod, 0.887525,
                ) * bw.y;
            }
            let bark_tan = bark_grad - base_normal * dot(base_normal, bark_grad);
            surface_material.normal = normalize(surface_material.normal - bark_tan * (0.62 * bark_vis));
            surface_material.roughness = max(surface_material.roughness, 0.92);
            let fissure = smoothstep(0.24, 0.78, bark_n.g * 0.70 + bark_n.r * 0.30);
            let plate_val = mix(0.60, 1.18, fissure);
            let plate_tint = mix(vec3<f32>(0.90, 0.86, 0.82), vec3<f32>(1.08, 1.03, 0.96), bark_n.b);
            bark_albedo_mul = mix(vec3<f32>(1.0), plate_tint * plate_val, bark_vis);
            bark_ao_mul = mix(1.0, 0.76 + 0.24 * fissure, bark_vis);
        }
    }
    // The uniform weather sample describes the camera locality. Transient
    // wet/snow/wind effects must not recolor a continent when this fragment
    // belongs to terrain sampled at kilometre-scale orbital spacing.
    let local_weather_detail = 1.0 - smoothstep(48.0, 512.0, in.sample_pitch_m);
    var road_puddle = 0.0;
    let puddle_eligible = !TERRAIN_ONLY && (is_road_surface || material_id == 91u);
    if (puddle_eligible && g.weather1.x > 0.05 && local_weather_detail > 0.001) {
        let flat_road = smoothstep(0.86, 0.96, dot(base_normal, up));
        let rain_w = smoothstep(0.05, 0.55, g.weather1.x) * local_weather_detail * flat_road;
        if (rain_w > 0.001) {
            let p_xz = vec2<f32>(dot(material_position, arch_east), dot(material_position, arch_north));
            let dx_xz = vec2<f32>(dot(world_dx, arch_east), dot(world_dx, arch_north));
            let dy_xz = vec2<f32>(dot(world_dy, arch_east), dot(world_dy, arch_north));
            let puddle_base_lod = base_lod_1024(dx_xz, dy_xz);
            let puddle_broad = sample_noise_planar_lod(p_xz / 22.0, puddle_base_lod, 4.459432);
            let puddle_fine = sample_noise_planar_lod(
                p_xz / 5.5 + (puddle_broad.rg - vec2<f32>(0.5)) * 0.18,
                puddle_base_lod, 2.459432,
            );
            // Bias pooling into curbs, gutters, seams & parapet edges via (1.0 - arch_mod.ao_mul).
            let ao_pool_bias = clamp((1.0 - arch_mod.ao_mul) * 1.15, 0.0, 0.30);
            let puddle_field = puddle_broad.r * 0.56 + puddle_fine.r * 0.44 + ao_pool_bias;
            let puddle_thresh = mix(0.72, 0.44, rain_w);
            road_puddle = smoothstep(puddle_thresh, puddle_thresh + 0.12, puddle_field) * rain_w;
            if (road_puddle > 0.001) {
                surface_material.roughness = mix(surface_material.roughness, 0.06, road_puddle);
                var puddle_n = normalize(mix(surface_material.normal, up, road_puddle * 0.90));
                // Animated expanding raindrop ripples on puddles during liquid rain within 45 m.
                if (g.weather0.w > 0.1 && floor(g.weather2.z + 0.01) != 2.0) {
                    let puddle_dist = length(in.world_pos);
                    let ripple_fade = (1.0 - smoothstep(22.0, 45.0, puddle_dist))
                        * (1.0 - smoothstep(0.06, 0.22, water_footprint))
                        * smoothstep(0.1, 0.5, g.weather0.w);
                    if (ripple_fade > 0.005) {
                        let rg = raindrop_ripple_grad(p_xz, g.weather2.x, g.weather0.w);
                        let r_delta = (arch_east * rg.x + arch_north * rg.y) * (road_puddle * ripple_fade);
                        puddle_n = normalize(puddle_n - r_delta);
                    }
                }
                surface_material.normal = puddle_n;
            }
        }
    }
    let tone = surface_material.tone;
    let tonal_detail = vec3<f32>(1.0)
        + min(tone, 0.0) * vec3<f32>(0.68, 0.58, 0.42)
        + max(tone, 0.0) * vec3<f32>(0.55, 0.42, 0.20);
    var n = surface_material.normal;
    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let stable_ecef = in.world_pos - pc;

    // Local solar elevation is evaluated per fragment. From orbit this lets
    // noon, a warm terminator and night coexist on the same visible globe;
    // it also prevents east/west faces on the night side seeing the Sun.
    let solar_alt = dot(up, sun_dir);
    let horizon = smoothstep(-0.015, 0.025, solar_alt);
    let ndl = max(dot(n, sun_dir), 0.0) * horizon;
    let base_ndl = max(dot(base_normal, sun_dir), 0.0) * horizon;
    let lunar_alt = dot(up, moon_dir);
    let moon_horizon = smoothstep(-0.01, 0.025, lunar_alt);
    let moon_phase = g.moon_dir.w;
    let moon_visibility = moon_horizon * moon_phase;
    // Keep creases readable without turning already-shadowed cliffs black.
    var ao = mix(0.62, 1.0, in.ao);
    if (!ARCH_ONLY && natural_ground) {
        ao *= terrain_surface.occlusion;
    }
    if ((is_foliage || (!TERRAIN_ONLY && material_id == 14u)) && (in.face_mat & 0x80000000u) != 0u) {
        // Volumetric canopy occlusion matching tree_impostor.wgsl core shadows.
        ao = mix(0.28, 1.0, in.ao);
    }

    // Unified LookDev lighting for local camera views (smoothly handing off to
    // per-fragment orbital solar elevation on global space views).
    let sun_height = max(solar_alt, 0.0);
    let daylight = smoothstep(0.035, 0.32, sun_height);
    let orbital_sun = mix(vec3<f32>(2.15, 1.02, 0.42), vec3<f32>(2.26, 2.08, 1.72), daylight)
        * mix(0.68, 1.0, smoothstep(0.0, 0.20, sun_height));
    var direct_color = mix(orbital_sun, ld.sun_color_intensity.rgb, local_weather_detail);

    // Dramatic broken-cumulus shadow pools with cool sky-tinted attenuation;
    // keeps clear-sky sun (=1.0) exact, dense cumulus cores around 0.24-0.35,
    // and overcast floors luminous (0.35) seamlessly across the map boundary.
    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w) * local_weather_detail;
    let cloud_floor = mix(0.24, 0.35, local_overcast);
    let raw_cloud = cloud_sunlight(
        in.world_pos,
        local_weather_detail,
        1.0 - local_overcast,
    );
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
    direct_color *= cloud_transmission * cloud_cool_tint;

    let day_fill = smoothstep(-0.10, 0.16, solar_alt);
    let twilight = smoothstep(-0.22, -0.015, solar_alt)
        * (1.0 - smoothstep(0.06, 0.28, solar_alt));
    let orbital_ambient = mix(vec3<f32>(0.020, 0.028, 0.058), g.ambient.rgb, day_fill)
        + twilight * vec3<f32>(0.022, 0.012, 0.044);
    let sky_up = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
    let lookdev_hemi = mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, sky_up);
    var ambient = mix(orbital_ambient, lookdev_hemi, local_weather_detail);
    // The Moon remains a restrained cool key rather than a second Sun.
    ambient += vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;
    // A single shadowed key light gives terrain, structures and tree facets
    // the same form. Hemisphere fill keeps downward and side-facing surfaces
    // readable without flattening the crown's baked local occlusion.
    // Shadow maps contain the actual rasterized triangles, so compute
    // geometric normal-offset bias using `geom_n` (oriented with `base_normal`)
    // so sloped terrain facets and grazing facades never self-shadow in bands.
    let shadow_ndl = max(dot(geom_n, sun_dir), 0.0) * horizon;
    let key_visibility = sun_visibility(in.world_pos, geom_n, shadow_ndl, vec2<u32>(in.clip.xy));
    var base_sun: vec3<f32>;
    var terrain_ndl_val = 0.0;
    var terrain_stand_lift = 0.0;
    if (!ARCH_ONLY && natural_ground) {
        // Physical Lambert + SunlitGroundModel standing-cover lift at low sun,
        // with rock lip micro-terminator breaking and clean cast shadows.
        let terrain_ndl = max(dot(n, sun_dir), 0.0) * horizon
            * (1.0 - terrain_surface.terminator_break);
        terrain_ndl_val = terrain_ndl;
        let stand_lift = terrain_surface.standing_cover * 0.24
            * smoothstep(0.0, 0.45, dot(base_normal, up)) * horizon;
        terrain_stand_lift = stand_lift;
        let terrain_diffuse = terrain_ndl + max(stand_lift - terrain_ndl, 0.0) * 0.62;
        base_sun = direct_color * terrain_diffuse * key_visibility;
        // Warm landscape sun bounce (dry sand adds albedo-colored radiative bounce below).
        let bf = clamp(dot(n, -sun_dir) * 0.5 + 0.5, 0.0, 1.0);
        let bounce_facing = bf * bf;
        let warm_bounce = ld.bounce_color.rgb * (0.65 + 0.55 * bounce_facing)
            * (1.0 - sky_up * 0.45) * horizon
            * (1.0 - smoothstep(220.0, 1400.0, in.sample_pitch_m));
        ambient += warm_bounce;
    } else if (is_foliage) {
        // Volumetric canopy shading matching tree_impostor.wgsl: single sky hemisphere
        // + gentle warm ground bounce so 3D crowns keep deep rich core shadows.
        let canopy_ndl = max(dot(n, sun_dir), 0.0) * 0.85
            + clamp(dot(n, sun_dir) * 0.5 + 0.5, 0.0, 1.0) * 0.15;
        base_sun = direct_color * (canopy_ndl * horizon) * key_visibility;
        let warm_bounce = ld.bounce_color.rgb * 0.65 * (1.0 - sky_up * 0.5) * horizon * local_weather_detail;
        ambient += warm_bounce;
    } else {
        // True physical Lambert for grounded buildings, roads, and structures
        // (zero illustrative shadow leak), plus warm sunlit ground/facade bounce GI
        // into shadowed vertical architectural street canyons during daytime & golden hour.
        let phys_ndl = max(dot(n, sun_dir), 0.0) * horizon;
        base_sun = direct_color * phys_ndl * key_visibility;
        let arch_bounce = ld.bounce_color.rgb * 0.50 * (1.0 - sky_up * 0.5) * horizon * local_weather_detail;
        let arch_vertical = 1.0 - smoothstep(0.25, 0.72, abs(dot(base_normal, up)));
        let sun_shadowed = 1.0 - clamp(phys_ndl * key_visibility, 0.0, 1.0);
        let away_sun = clamp(dot(n, -sun_dir) * 0.5 + 0.5, 0.0, 1.0);
        let sun_elev_gi = smoothstep(0.02, 0.28, sun_height) * horizon;
        let canyon_gi_col = mix(
            ld.bounce_color.rgb * vec3<f32>(1.16, 0.96, 0.74),
            ld.sun_color_intensity.rgb * vec3<f32>(0.165, 0.115, 0.068),
            0.56,
        );
        let arch_canyon_gi = canyon_gi_col
            * (0.48 + 0.52 * away_sun)
            * (1.0 - sky_up * 0.32)
            * sun_shadowed
            * arch_vertical
            * sun_elev_gi
            * cloud_transmission
            * local_weather_detail
            * select(0.0, 1.0, is_building_arch || is_arch_window || is_highrise);
        // Subtle warm sodium/amber Black Marble city bounce on vertical urban facades at night.
        let night_urban = (1.0 - smoothstep(-0.10, 0.08, solar_alt))
            * clamp(g.sky.w, 0.0, 1.0) * local_weather_detail;
        let urban_night_bounce = vec3<f32>(0.055, 0.032, 0.014)
            * (0.55 + 0.45 * (1.0 - sky_up))
            * arch_vertical
            * night_urban
            * select(0.0, 1.0, is_building_arch || is_arch_window || is_highrise);
        ambient += arch_bounce + arch_canyon_gi + urban_night_bounce;
    }
    let base_moon = vec3<f32>(0.070, 0.100, 0.180)
        * max(dot(base_normal, moon_dir), 0.0) * moon_visibility;
    let normal_dx = dpdx(n);
    let normal_dy = dpdy(n);
    let normal_variance = min(0.25, max(dot(normal_dx, normal_dx), dot(normal_dy, normal_dy)));
    if (is_vehicle) {
        let vehicle_lit = vehicle_lighting(in, material_id, n, up, ambient, direct_color,
            key_visibility, horizon, moon_visibility, ao, normal_variance, vehicle_uv_dx, vehicle_uv_dy);
        return vec4<f32>(apply_aerial_perspective_lut(vehicle_lit, in.world_pos, in.clip.xy, in.sample_pitch_m), 1.0);
    }
    if (!TERRAIN_ONLY && RARE_SURFACES && material_id == 95u) {
        let metal_lit = sculpture_metal_lighting(in, n, up, ambient, direct_color,
            key_visibility, horizon, moon_visibility, ao, normal_variance);
        return vec4<f32>(apply_aerial_perspective_lut(metal_lit, in.world_pos, in.clip.xy, in.sample_pitch_m), 1.0);
    }
    var albedo = select(
        select(in.color * tonal_detail, terrain_surface.color, !ARCH_ONLY && natural_ground),
        tower.color,
        is_highrise,
    );
    // Global temperate autumn terrain shift: dry grass & deciduous woodland
    // understory warms from bright summer green to golden-ochre / fallen-leaf
    // russet during peak autumn (leaves tropics, rock, sand, snow untouched).
    if (!ARCH_ONLY && natural_ground) {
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
    }
    if (!TERRAIN_ONLY && patterned_azulejo) { albedo = azulejo_pattern_color(in.color, surface_material.tone); }
    if (!TERRAIN_ONLY && material_id == 1u) {
        albedo = water_bed_color(albedo, material_position, water_footprint, water_kind);
    }
    var motion_light = 1.0;
    var sakura_bloom = 0.0;
    if (is_foliage) {
        // Apply per-leaf luminance, warm sunlit tip tint, and woody twig mask for leaf cards.
        if (is_foliage_card) {
            let leaf_lum = 0.46 + 0.90 * foliage_card.r;
            let leaf_tint = mix(vec3<f32>(0.84, 0.94, 0.96), vec3<f32>(1.24, 1.12, 0.70), foliage_card.g);
            let twig_col = vec3<f32>(0.055, 0.042, 0.030) * (0.65 + 0.75 * foliage_card.r);
            albedo = mix(albedo * leaf_lum * leaf_tint, twig_col, foliage_card.b * 0.88);
        }
        // Gentle 240 m stand-level tonal drift matching tree_impostor.wgsl
        // (zero high-frequency per-fragment slicing across single crowns).
        let f_uv_stand = (material_position.xy + vec2<f32>(material_position.z * 0.71, -material_position.z * 0.59)) / 240.0;
        let f_stand_base_lod = 0.5 * log2(max(max(dot(world_dx, world_dx), dot(world_dy, world_dy)), 1e-12)) + 10.0;
        let f_stand = sample_noise_planar_lod(f_uv_stand, f_stand_base_lod, 7.906891);
        let stand_t = smoothstep(0.32, 0.68, f_stand.r);
        let stand_warm = smoothstep(0.34, 0.66, f_stand.g);
        let stand_val = 0.90 + 0.20 * stand_t;
        let stand_hue = mix(vec3<f32>(0.92, 0.99, 1.04), vec3<f32>(1.08, 1.02, 0.90), stand_warm);
        albedo *= stand_val * stand_hue;

        let semantic = material_id - 22u;
        let season = semantic / 4u;
        let motion = semantic % 4u;
        let phase = g.surface.x;
        let autumn = smoothstep(0.56, 0.69, phase)
            * (1.0 - smoothstep(0.84, 0.94, phase));
        let winter = smoothstep(0.80, 0.96, phase)
            * (1.0 - smoothstep(0.08, 0.20, phase));
        let spring = smoothstep(0.08, 0.18, phase)
            * (1.0 - smoothstep(0.28, 0.38, phase));
        // Cohesive full-canopy autumn turn across deciduous stands matched to
        // tree_impostor.wgsl filmic crimson, burnt-orange, and warm amber (never
        // neon-yellow or desaturated muddy olive-brown on near 3D leaf cards).
        let leaf_mod = select(1.0, 0.62 + 0.68 * foliage_card.r, is_foliage_card);
        let turn_weight = autumn * (0.82 + 0.18 * stand_warm);
        let autumn_ochre = vec3<f32>(0.275, 0.165, 0.018) * leaf_mod;
        let autumn_amber = vec3<f32>(0.275, 0.105, 0.014) * leaf_mod;
        let autumn_russet = vec3<f32>(0.245, 0.036, 0.010) * leaf_mod;
        let deep_green_holdout = vec3<f32>(0.048, 0.095, 0.038);
        switch season {
            case 0u: { // evergreen needle: deep rich spruce/pine green
                albedo *= mix(vec3<f32>(0.76, 0.88, 0.78), vec3<f32>(0.96, 0.99, 0.94), 1.0 - winter * 0.20);
            }
            case 1u: { // evergreen broadleaf
                albedo *= mix(vec3<f32>(0.82, 0.90, 0.78), vec3<f32>(0.98, 1.00, 0.94), g.weather1.x);
            }
            case 2u: {
                let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.12);
                let autumn_col = mix(autumn_ochre, autumn_amber, smoothstep(0.18, 0.80, stand_warm));
                albedo = mix(holdout, autumn_col, turn_weight * 0.93);
            }
            case 3u: {
                let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.10);
                let autumn_col = mix(autumn_amber, autumn_russet, smoothstep(0.16, 0.78, stand_warm));
                albedo = mix(holdout, autumn_col, turn_weight * 0.95);
            }
            case 4u: {
                let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.08);
                let autumn_col = mix(autumn_russet, autumn_amber, smoothstep(0.20, 0.80, stand_warm));
                albedo = mix(holdout, autumn_col, turn_weight * 0.96);
            }
            case 5u: {
                let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.12);
                let autumn_col = mix(autumn_ochre, autumn_amber, smoothstep(0.22, 0.82, stand_warm));
                albedo = mix(holdout, autumn_col, turn_weight * 0.93);
            }
            case 6u: { // drought-deciduous follows moisture, not latitude
                let dry = clamp((1.0 - g.weather0.y) * (1.0 - g.weather1.x), 0.0, 1.0);
                albedo = mix(albedo, vec3<f32>(0.28, 0.21, 0.085), dry * 0.72);
            }
            case 7u: {
                // Luminous cloud-like pale Sakura cherry-blossom pink/white.
                let sakura_white = vec3<f32>(0.94, 0.85, 0.88);
                let sakura_blush = vec3<f32>(0.90, 0.66, 0.74);
                let sakura_col = mix(sakura_blush, sakura_white, smoothstep(0.25, 0.78, stand_t));
                albedo = mix(albedo, sakura_col, spring * 0.90);
                sakura_bloom = spring;
            }
            case 8u: { albedo = mix(albedo, vec3<f32>(0.88, 0.64, 0.70), spring * 0.72); }
            case 9u: { albedo *= mix(vec3<f32>(0.78, 0.84, 0.65), vec3<f32>(1.02, 1.05, 0.96), g.weather1.x); }
            default: { albedo *= mix(vec3<f32>(0.88, 0.86, 0.70), vec3<f32>(1.0), g.weather0.y); }
        }
        // Stable shading shimmer: geometry, depth and collision never move.
        let wind_speed = length(g.wind.xy) + g.wind.w * 0.35;
        var amplitude = 0.018;
        switch motion {
            case 1u: { amplitude = 0.040; }
            case 2u: { amplitude = 0.060; }
            case 3u: { amplitude = 0.085; }
            default: {}
        }
        let distant_fade = 1.0 - smoothstep(18.0, 90.0, in.sample_pitch_m);
        let phase_motion = dot(stable_ecef * 0.0025, vec3<f32>(0.71, 0.37, 0.53))
            + g.weather2.x * (0.7 + wind_speed * 0.08);
        motion_light += sin(phase_motion) * amplitude
            * smoothstep(0.8, 12.0, wind_speed) * distant_fade;
    }
    var field_runtime_presence = 1.0;
    if (!ARCH_ONLY && material_id >= 72u && material_id <= 78u) { // semantic field surfaces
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
        let temperate_mature = smoothstep(0.46, 0.57, local_phase)
            * (1.0 - smoothstep(0.70, 0.80, local_phase));
        let temperate_senescent = smoothstep(0.62, 0.76, local_phase)
            * (1.0 - smoothstep(0.91, 0.98, local_phase));
        let temperate_stubble = smoothstep(0.74, 0.82, local_phase)
            * (1.0 - smoothstep(0.94, 0.995, local_phase));
        let tropical_growth = smoothstep(0.05, 0.18, tropical_cycle)
            * (1.0 - smoothstep(0.66, 0.82, tropical_cycle)) * moisture;
        let tropical_bloom = smoothstep(0.27, 0.38, tropical_cycle)
            * (1.0 - smoothstep(0.54, 0.64, tropical_cycle)) * moisture;
        let monsoon_growth = smoothstep(0.20, 0.58, moisture);
        let growth = mix(
            temperate_growth,
            mix(tropical_growth, monsoon_growth, monsoonal),
            max(tropical, monsoonal),
        );
        let bloom = mix(
            temperate_bloom,
            mix(tropical_bloom, monsoon_growth * 0.72, monsoonal),
            max(tropical, monsoonal),
        );
        let mature = mix(temperate_mature, 1.0 - growth, max(tropical, monsoonal));
        let senescent = max(
            temperate_senescent * (1.0 - max(tropical, monsoonal)),
            g.weather4.x * 0.76,
        );
        let stubble = temperate_stubble * (1.0 - max(tropical, monsoonal));
        let annual_structure = max(max(growth, mature), max(senescent, stubble));
        field_runtime_presence = annual_structure;
        // Seasonal material targets are linear albedo, matching decoded vertex colors.
        if (material_id == 72u) { // annual crop
            // The regional catalog owns soil color; field descriptors own the
            // crop calendar. An independent terrain clock would turn a green
            // rice/vegetable field into ripe cereal beneath its living canopy.
            field_runtime_presence = 0.0;
        } else if (material_id == 73u) { // commercial/formal flower surface
            // Exact flower calendar/palette state lives in FloraCell, not the
            // terrain vertex. Keep the observed/procedural substrate neutral;
            // close plants and distant aggregates provide all synthetic
            // seasonal flower colour without a mismatched terrain clock.
            albedo = mix(albedo, vec3<f32>(0.12596739, 0.08898153, 0.04696420), 0.08);
            field_runtime_presence = 0.0;
        } else if (material_id == 74u) { // orchard
            albedo = mix(albedo, vec3<f32>(0.76776876, 0.46236137, 0.50707851), temperate_bloom * 0.48);
            albedo = mix(albedo, vec3<f32>(0.38005634, 0.10048151, 0.04323364), senescent * 0.72);
            albedo = mix(vec3<f32>(0.12596739, 0.08898153, 0.04696420), albedo, 0.18 + growth * 0.82);
            field_runtime_presence = max(growth, max(temperate_bloom, senescent));
        } else if (material_id == 75u) { // vineyard
            // Alleys retain their substrate through the vine's leaf cycle.
            field_runtime_presence = 0.0;
        } else if (material_id == 76u) { // meadow
            albedo = mix(albedo, vec3<f32>(0.155, 0.232, 0.082), growth * 0.26);
            albedo = mix(albedo, vec3<f32>(0.245, 0.215, 0.095), senescent * 0.30);
            field_runtime_presence = max(growth, senescent);
        } else if (material_id == 77u) { // dormant rows
            albedo = mix(albedo, vec3<f32>(0.135, 0.205, 0.072), growth * 0.38);
            field_runtime_presence = growth;
        } else { // harvested/stubble
            albedo = mix(albedo, vec3<f32>(0.215, 0.150, 0.068), 0.22 + (1.0 - growth) * 0.36);
            field_runtime_presence = max(stubble, growth);
        }
    }
    if (!ARCH_ONLY && (blended_terrain || material_id == 3u || material_id == 70u
        || (material_id >= 72u && material_id <= 76u))) { // vegetated ground response
        let vegetation_weight = select(1.0, in.terrain_weights.y, blended_terrain);
        // Humid, drought-free vegetation stays green between rain events.
        // Fields still retain their lifecycle presence above.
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
        // Pigment response preserves source variation and dark grass detail.
        // Crop lifecycle colours retain their separate, restrained flush.
        if (blended_terrain || material_id == 3u || material_id == 70u) {
            let healthy_grass = smoothstep(0.08, 0.42, green_flush) * vegetation_weight;
            albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.86, 0.97, 0.78), healthy_grass);
        } else {
            albedo = mix(albedo, vec3<f32>(0.25, 0.34, 0.12), green_flush * 0.12 * vegetation_weight);
        }
        albedo = mix(albedo, vec3<f32>(0.40, 0.30, 0.14), dry * 0.26 * vegetation_weight);
    }
    // Grounded architectural materials, recessed glazing, sculpted roofs, and weathered roads.
    if (is_arch_window) {
        albedo = mix(albedo, arch_mod.albedo_mix, arch_mod.albedo_mix_w);
    } else if (is_building_arch) {
        let arch_max = max(albedo.r, max(albedo.g, albedo.b));
        if (arch_max > 0.52) {
            albedo *= (0.52 / arch_max) * vec3<f32>(0.96, 0.93, 0.87);
        } else {
            let white_trim = smoothstep(0.30, 0.52, arch_max);
            albedo = mix(albedo, albedo * vec3<f32>(0.96, 0.93, 0.87), white_trim * 0.78);
        }
        // Mineral/earth desaturation guard on architectural walls & roofs (never CITY_LIGHT,
        // AVIATION_BEACON, or calibration landmarks): softly pull extreme chroma (> 0.38)
        // toward luminance-matched warm mineral stone/terracotta/brick so garish plastic blocks
        // read as aged brick, weathered copper, or painted lime render.
        if (!patterned_azulejo) {
            let p_col = sqrt(max(albedo, vec3<f32>(0.0)));
            let p_chroma = max(p_col.r, max(p_col.g, p_col.b)) - min(p_col.r, min(p_col.g, p_col.b));
            let lin_chroma = max(albedo.r, max(albedo.g, albedo.b)) - min(albedo.r, min(albedo.g, albedo.b));
            let arch_luma = max(dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.005);
            let warm_hue = smoothstep(0.85, 1.35, albedo.r / max(max(albedo.g, albedo.b), 0.005));
            let mineral_anchor = arch_luma * mix(
                vec3<f32>(1.02, 0.99, 0.94),
                vec3<f32>(1.20, 0.93, 0.76),
                warm_hue,
            );
            let excess_p = smoothstep(0.34, 0.72, p_chroma);
            let excess_l = smoothstep(0.26, 0.56, lin_chroma);
            let cool_neon = (1.0 - warm_hue) * smoothstep(0.24, 0.56, p_chroma);
            let pull = clamp(max(max(excess_p * 0.64, excess_l * 0.58), cool_neon * 0.70), 0.0, 0.74);
            albedo = mix(albedo, mineral_anchor, pull);
        }
        albedo *= arch_mod.albedo_mul;
        if (arch_mod.albedo_mix_w > 0.0) {
            albedo = mix(albedo, arch_mod.albedo_mix, arch_mod.albedo_mix_w);
        }
    } else if (is_road_surface) {
        if (material_id == 8u || material_id == 122u) {
            // Softly tame oversaturated urban ground slabs toward weathered cool-neutral
            // granite/concrete plaza paving with crisp subtle 2.4 m expansion joints.
            let p_u = sqrt(max(albedo, vec3<f32>(0.0)));
            let u_chroma = max(p_u.r, max(p_u.g, p_u.b)) - min(p_u.r, min(p_u.g, p_u.b));
            let u_luma = max(dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.008);
            let dense_city = smoothstep(0.32, 0.68, g.sky.w);
            let u_stone = u_luma * mix(vec3<f32>(1.04, 1.00, 0.94), vec3<f32>(0.84, 0.86, 0.90), dense_city * 0.75);
            let u_pull = max(smoothstep(0.18, 0.48, u_chroma) * 0.62, dense_city * 0.42);
            albedo = mix(albedo, u_stone, u_pull);
            let p_vis = (1.0 - smoothstep(0.18, 1.1, water_footprint)) * dense_city;
            if (p_vis > 0.005) {
                let u_pole = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
                let u_east = normalize(cross(u_pole, up));
                let pe = dot(material_position, u_east);
                let pn = dot(material_position, cross(up, u_east));
                let ju = min(fract(pe / 2.4), 1.0 - fract(pe / 2.4));
                let jv = min(fract(pn / 2.4), 1.0 - fract(pn / 2.4));
                let joint = (1.0 - smoothstep(0.014, 0.032, min(ju, jv))) * p_vis;
                let tile_tone = 0.94 + 0.12 * arch_hash2(floor(vec2<f32>(pe / 2.4, pn / 2.4)));
                albedo *= mix(1.0, tile_tone, p_vis * 0.75) * (1.0 - 0.16 * joint);
            }
        } else if (material_id == 7u) {
            // Lift near-black tape-like asphalt gently into readable weathered mineral charcoal.
            let a_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            let lift = (1.0 - smoothstep(0.025, 0.065, a_luma)) * 0.018;
            albedo += vec3<f32>(lift * 1.02, lift, lift * 0.97);
        }
        albedo *= arch_mod.albedo_mul;
    }
    albedo *= bark_albedo_mul;
    ao *= arch_mod.ao_mul * bark_ao_mul * hr_ao_mul;

    let city_light_variant = (in.face_mat >> 13u) & 3u;
    var cl_detail = CityLightDetail(vec3<f32>(1.0), vec3<f32>(0.0), surface_material.roughness);
    if (!TERRAIN_ONLY && material_id == 94u && city_light_variant != 0u) {
        cl_detail = city_light_variant_detail(
            in.color, city_light_variant, material_position, geom_n, up,
            water_footprint, solar_alt, g.viewport.w > 0.5,
        );
        albedo = max(albedo * cl_detail.albedo_mul, vec3<f32>(0.0));
        surface_material.roughness = cl_detail.roughness;
    }

    // Runtime surface response never changes chunks or cache keys.
    let emissive_surface = !TERRAIN_ONLY && (material_id == 15u || (material_id >= 18u && material_id <= 21u)
        || material_id == 71u || material_id == 79u || material_id == 80u || material_id == 94u);
    let glass_surface = !TERRAIN_ONLY && (material_id == 15u || material_id == 18u || is_highrise);
    let submerged = !TERRAIN_ONLY && material_id == 1u;
    // Smooth terrain uses the same continuous frozen coverage for weather;
    // a flat owner id must not reintroduce a seam through rain or snow.
    let weather_coverage = clamp(1.0 - in.terrain_weights.w, 0.0, 1.0);
    let wettable_surface = blended_terrain || (material_id != 67u && material_id != 68u);
    let snow_eligible_surface = blended_terrain || material_id != 68u;
    let wet_coverage = select(1.0, weather_coverage, blended_terrain);

    // Multi-scale world-anchored drifted snow patches: light snow (`weather1.y`
    // in 0.05..0.45) collects in crisp white patches tucked into hollows while
    // leaving 75–85% of alpine meadows rich unbleached turf; deep winter snow
    // (0.75..1.0) smoothly expands into a full bright snow blanket.
    var runtime_snow = 0.0;
    var snow_n = n;
    if (!emissive_surface && !submerged && snow_eligible_surface
        && g.weather1.y > 0.001 && local_weather_detail > 0.001) {
        let snow_normal_up = select(
            select(
                dot(base_normal, up),
                dot(n, up),
                is_foliage,
            ),
            dot(n, up) * 0.62 + dot(base_normal, up) * 0.38,
            blended_terrain,
        );
        // Steep rocky mountain faces shed runtime weather snow cleanly so dark
        // fractured granite ribs cut crisply through drifted alpine snow ledges;
        // foliage crowns receive at most a restrained upward snow dusting (<= 0.30).
        let snow_slope = select(
            select(
                smoothstep(0.32, 0.76, snow_normal_up),
                smoothstep(0.62, 0.90, snow_normal_up) * 0.30,
                is_foliage,
            ),
            smoothstep(0.62, 0.86, snow_normal_up),
            blended_terrain,
        );
        if (snow_slope > 0.001) {
            let raw_budget = g.weather1.y * local_weather_detail * wet_coverage;
            if (is_foliage) {
                // Keep pine/broadleaf foliage free of stark white blotches during
                // light summer dusting; accumulate soft canopy snow in real winter.
                runtime_snow = smoothstep(0.18, 0.72, raw_budget) * snow_slope;
            } else {
                let drift_budget = raw_budget * snow_slope;
                if (drift_budget > 0.001) {
                    let snow_pole = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
                    let snow_east = normalize(cross(snow_pole, up));
                    let snow_north = cross(up, snow_east);
                    let snow_p = vec2<f32>(
                        dot(material_position, snow_east),
                        dot(material_position, snow_north),
                    );
                    let snow_dx = vec2<f32>(dot(world_dx, snow_east), dot(world_dx, snow_north));
                    let snow_dy = vec2<f32>(dot(world_dy, snow_east), dot(world_dy, snow_north));
                    let snow_rot = vec2<f32>(
                        snow_p.x * 0.8 + snow_p.y * 0.6,
                        -snow_p.x * 0.6 + snow_p.y * 0.8,
                    );
                    let snow_base_lod = base_lod_1024(snow_dx, snow_dy);
                    // Macro ~95 m + meso ~18 m + footprint-gated micro ~3.5 m snowdrift field.
                    let sn_macro = sample_noise_planar_lod(snow_p / 380.0, snow_base_lod, 8.569856);
                    let sn_meso = sample_noise_planar_lod(
                        snow_rot / 72.0 + (sn_macro.rg - vec2<f32>(0.5)) * 0.14,
                        snow_base_lod, 6.169925,
                    );
                    let sn_micro_vis = 1.0 - smoothstep(1.8, 10.0, water_footprint);
                    var sn_micro = vec4<f32>(0.5);
                    if (sn_micro_vis > 0.005) {
                        sn_micro = sample_noise_planar_lod(
                            snow_p / 14.0 + vec2<f32>(0.31, 0.67),
                            snow_base_lod, 3.807355,
                        );
                    }
                    let hollow_bias = select(0.0, (0.90 - terrain_surface.occlusion) * 0.25, !ARCH_ONLY && natural_ground);
                    let drift_field = clamp(
                        0.5
                            + (sn_macro.r - 0.5) * 1.45
                            + (sn_meso.r - 0.5) * 0.90
                            + ((sn_micro.r - 0.5) * 0.42 + (sn_micro.g - 0.5) * 0.18) * sn_micro_vis
                            + hollow_bias,
                        0.0,
                        1.0,
                    );
                    let drift_center = mix(0.98, -0.10, pow(clamp(drift_budget, 0.0, 1.0), 1.08));
                    let drift_half_w = mix(0.11, 0.16, drift_budget);
                    let drift_lo = drift_center - drift_half_w;
                    let drift_hi = drift_center + drift_half_w;
                    let drift_patch = smoothstep(drift_lo, drift_hi, drift_field);
                    let snow_presence = smoothstep(0.0, 0.10, drift_budget);
                    let drift_intensity = mix(0.84, 1.0, smoothstep(0.35, 0.85, drift_budget));
                    runtime_snow = clamp(drift_patch * drift_intensity * snow_presence, 0.0, 1.0);
                    // Sculpt runtime snowdrift normals along wind direction via `landscape_slope_tex`.
                    if (runtime_snow > 0.001) {
                        let sw_vis = 1.0 - smoothstep(4.0, 32.0, water_footprint);
                        if (sw_vis > 0.005) {
                            let w_len = length(g.wind.xy);
                            let w_dir2 = select(vec2<f32>(0.78, 0.62), g.wind.xy / w_len, w_len > 0.05);
                            let sw_axis = snow_east * w_dir2.x + snow_north * w_dir2.y;
                            let sc_axis = snow_east * (-w_dir2.y) + snow_north * w_dir2.x;
                            let p_sw = vec2<f32>(
                                dot(snow_p, w_dir2),
                                dot(snow_p, vec2<f32>(-w_dir2.y, w_dir2.x)),
                            );
                            let inv_sw = vec2<f32>(1.0 / 34.0, 1.0 / 11.0);
                            let s_drift = sample_slope_planar_lod(
                                p_sw * inv_sw + (sn_macro.rg - vec2<f32>(0.5)) * 0.16,
                                snow_base_lod, 3.858,
                            );
                            let d_sw = (s_drift.ba - vec2<f32>(0.5)) * 2.0;
                            let d_fl = (s_drift.rg - vec2<f32>(0.5)) * 2.0;
                            let drift_grad = (sw_axis * (d_sw.x * 0.16 + d_fl.x * 0.12)
                                + sc_axis * (d_sw.y * 0.34 + d_fl.y * 0.24)) * sw_vis;
                            let t_sd = drift_grad - base_normal * dot(base_normal, drift_grad);
                            snow_n = normalize(mix(n, normalize(base_normal - t_sd), runtime_snow * 0.80));
                        }
                    }
                }
            }
        }
    }

    // Physical intertidal & wave-swash zone along ocean coastlines, sandy beaches,
    // sea cliffs, rocky islands, salt rims, and tidal mudflats.
    // Strictly fades to 0.0 below sea level (`elev_above_sea_m < 0.0 m`) so
    // submerged shallow sand stays bright, clean, and free of fake sky glare.
    var tidal_wet = 0.0;
    if (!ARCH_ONLY && natural_ground && local_weather_detail > 0.001) {
        let frag_dist_m = length(in.world_pos);
        let tidal_dist_fade = 1.0 - smoothstep(450.0, 2600.0, frag_dist_m);
        let snow_cover = max(ground_weights.w, runtime_snow);
        if (tidal_dist_fade > 0.005 && snow_cover < 0.25) {
            if (elev_above_sea_m > -0.08 && elev_above_sea_m < 3.45) {
                let tide_pole = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
                let tide_east = normalize(cross(tide_pole, up));
                let tide_north = cross(up, tide_east);
                let tide_p = vec2<f32>(
                    dot(material_position, tide_east),
                    dot(material_position, tide_north),
                );
                let tide_dx = vec2<f32>(dot(world_dx, tide_east), dot(world_dx, tide_north));
                let tide_dy = vec2<f32>(dot(world_dy, tide_east), dot(world_dy, tide_north));
                let tide_base_lod = base_lod_1024(tide_dx, tide_dy);
                let sp_a = sample_noise_planar_lod(tide_p / 28.0, tide_base_lod, 4.807355);
                let sp_b = sample_noise_planar_lod(
                    tide_p / 7.5 + vec2<f32>(0.41, 0.23), tide_base_lod, 2.906891,
                );
                let above_water_gate = smoothstep(-0.08, 0.0, elev_above_sea_m);
                let snow_dry_gate = 1.0 - smoothstep(0.12, 0.25, snow_cover);
                let base_gate = above_water_gate * tidal_dist_fade * snow_dry_gate * local_weather_detail;
                let sand_w = gw_norm.x * (1.0 - salt_w);
                let non_sand_w = 1.0 - sand_w;

                // 1. Sandy beach wave-swash zone: clean wet swash film (`0.0..0.55 m`)
                //    fading smoothly through a damp capillary band (`0.55..1.05 m`) into
                //    matte dry sand — richer/warmer saturated wet sand + silky water-film sheen.
                var sand_refl_w = 0.0;
                if (sand_w > 0.005 && elev_above_sea_m < 1.25) {
                    let swash_warp_m = clamp(
                        (sp_a.r - 0.5) * 0.22 + (sp_b.g - 0.5) * 0.14,
                        -0.14,
                        0.14,
                    );
                    let swash_film = 1.0 - smoothstep(0.16, max(0.55 + swash_warp_m, 0.24), elev_above_sea_m);
                    let swash_damp = 1.0 - smoothstep(0.45, max(1.05 + swash_warp_m, 0.55), elev_above_sea_m);
                    let sand_wet = clamp(swash_film * base_gate, 0.0, 1.0);
                    let sand_damp = clamp(max(swash_film, swash_damp * 0.45) * base_gate, 0.0, 1.0);
                    if (sand_damp > 0.001) {
                        let a_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                        let sand_darken = mix(
                            mix(0.58, 0.64, smoothstep(0.06, 0.18, a_luma)),
                            0.72,
                            smoothstep(0.32, 0.55, a_luma),
                        );
                        let sat_sand = max(
                            mix(vec3<f32>(a_luma), albedo, 1.0 + 0.18 * sand_damp),
                            vec3<f32>(0.0),
                        );
                        let wet_sand_albedo = sat_sand * mix(1.0, sand_darken, sand_damp);
                        albedo = mix(albedo, wet_sand_albedo, sand_w);
                        let target_sand_rough = mix(surface_material.roughness, 0.14, sand_wet);
                        surface_material.roughness = mix(
                            surface_material.roughness,
                            mix(surface_material.roughness, target_sand_rough, max(sand_wet, sand_damp * 0.35)),
                            sand_w,
                        );
                        terrain_surface.gloss_scale = mix(
                            terrain_surface.gloss_scale,
                            mix(terrain_surface.gloss_scale, 0.62, sand_wet),
                            sand_w,
                        );
                        n = normalize(mix(n, base_normal, 0.78 * sand_wet * sand_w));
                        sand_refl_w = sand_wet * 0.85;
                    }
                }

                // 2. Rocky sea cliffs, headlands, salt rims, and non-sand tidal flats.
                var rock_refl_w = 0.0;
                if (non_sand_w > 0.005) {
                    let splash_warp_m = clamp(
                        ((sp_a.r - 0.5) * 1.15 + (sp_b.g - 0.5) * 0.70) * 1.05,
                        -0.65,
                        0.65,
                    );
                    let coastal_slope = 1.0 - clamp(dot(base_normal, up), 0.0, 1.0);
                    let splash_top_m = mix(2.05, 2.60, smoothstep(0.08, 0.45, coastal_slope)) + splash_warp_m;
                    let band_hi = 1.0 - smoothstep(0.15, max(splash_top_m, 0.35), elev_above_sea_m);
                    // Low-lying marsh prairies (0..2 m) manage their own hydrology in `wetland_surface_material`.
                    let rock_wet = clamp(base_gate * band_hi * (1.0 - wetland_w), 0.0, 1.0);
                    if (rock_wet > 0.001) {
                        let rw = rock_wet * non_sand_w;
                        let tide_darken = mix(0.48, 0.88, salt_w);
                        let tide_rough = mix(0.20, 0.12, salt_w);
                        let tide_gloss = mix(0.65, 0.82, salt_w);
                        albedo *= mix(1.0, tide_darken, rw);
                        surface_material.roughness = mix(
                            surface_material.roughness,
                            tide_rough,
                            rw * mix(0.85, 0.95, salt_w),
                        );
                        terrain_surface.gloss_scale = mix(terrain_surface.gloss_scale, tide_gloss, rw);
                        rock_refl_w = rock_wet;

                        // Dendritic tidal mudflat drainage runnels strictly on non-sand muddy flats
                        // (NEVER applied to `SAND` beaches `gw_norm.x`).
                        let mudflat_flat = (1.0 - smoothstep(0.03, 0.08, coastal_slope))
                            * above_water_gate
                            * (1.0 - smoothstep(1.5, 2.25, elev_above_sea_m))
                            * (1.0 - gw_norm.x)
                            * (1.0 - salt_w);
                        if (mudflat_flat > 0.005) {
                            let runnel_net = (1.0 - abs(sp_a.g * 2.0 - 1.0)) * 0.58
                                + (1.0 - abs(sp_b.r * 2.0 - 1.0)) * 0.42;
                            let mud_runnel = smoothstep(0.70, 0.90, runnel_net) * mudflat_flat * rock_wet;
                            if (mud_runnel > 0.005) {
                                albedo *= mix(1.0, 0.72, mud_runnel);
                                surface_material.roughness = mix(surface_material.roughness, 0.08, mud_runnel);
                                terrain_surface.gloss_scale = mix(terrain_surface.gloss_scale, 0.86, mud_runnel);
                                n = normalize(mix(n, up, mud_runnel * 0.75));
                            }
                        }
                    }
                }
                tidal_wet = mix(rock_refl_w, sand_refl_w, sand_w);
            }
        }
    }

    // Pre-lighting porous wetness: darkens & saturates porous diffuse albedo
    // (asphalt/soil/stone/wood/roofs high; metal/glass low) and smooths roughness.
    let wet_amount = select(
        0.0,
        g.weather1.x * local_weather_detail * wet_coverage * (1.0 - salt_w * 0.75),
        !emissive_surface && !submerged && wettable_surface,
    );
    if (wet_amount > 0.001) {
        var porosity = 0.86;
        if (glass_surface) {
            porosity = 0.08;
        } else if (!TERRAIN_ONLY && (material_id == 16u || material_id == 87u || material_id == 88u || material_id == 95u)) {
            porosity = 0.12;
        } else if (is_foliage || (!TERRAIN_ONLY && material_id == 14u)) {
            porosity = 0.48;
        } else if (!TERRAIN_ONLY && (patterned_azulejo || material_id == 86u || material_id == 90u)) {
            porosity = 0.50;
        }
        let wet_darken = mix(1.0, 1.0 - 0.44 * porosity, wet_amount);
        let wet_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let sat_albedo = mix(vec3<f32>(wet_luma), albedo, 1.0 + 0.22 * porosity * wet_amount);
        albedo = max(sat_albedo, vec3<f32>(0.0)) * wet_darken;
        let wet_up_film = smoothstep(0.15, 0.75, dot(base_normal, up));
        let target_rough = mix(0.42, 0.18, wet_up_film);
        let rough_blend = wet_amount * mix(0.40, 0.78, porosity) * select(1.0, 0.35, is_foliage);
        surface_material.roughness = mix(
            surface_material.roughness,
            min(surface_material.roughness, target_rough),
            rough_blend,
        );
        if (!ARCH_ONLY && natural_ground) {
            terrain_surface.gloss_scale = mix(
                terrain_surface.gloss_scale,
                max(terrain_surface.gloss_scale, mix(0.24, 0.48, wet_up_film)),
                wet_amount * 0.75,
            );
        }
    }

    let view = -normalize(in.world_pos);
    let sand_dist_fade = 1.0 - smoothstep(220.0, 1400.0, in.sample_pitch_m);
    let dry_sand_w = select(
        0.0,
        gw_norm.x * (1.0 - salt_w) * (1.0 - tidal_wet) * (1.0 - wet_amount * 0.7) * (1.0 - runtime_snow),
        !ARCH_ONLY && natural_ground && !(material_id >= 72u && material_id <= 78u),
    );
    let base_lighting = (ambient + base_sun + base_moon) * ao;
    var lit = albedo * motion_light * base_lighting;
    if (!ARCH_ONLY && natural_ground) {
        var terrain_ambient = ambient;
        var terrain_sun = base_sun;
        if (dry_sand_w > 0.001) {
            // Qualitative Oren-Nayar granular powder diffuse (sigma = 0.50) softens
            // plastic Lambert falloff across curved dune backs.
            let ndl_on = clamp(dot(n, sun_dir), 0.0, 1.0);
            let ndv_on = clamp(dot(n, view), 0.0, 1.0);
            let on_s2 = 0.25;
            let on_a = 1.0 - 0.5 * on_s2 / (on_s2 + 0.33);
            let on_b = 0.45 * on_s2 / (on_s2 + 0.09);
            let on_gamma = max(dot(view, sun_dir) - ndl_on * ndv_on, 0.0);
            let on_ndl = clamp(
                ndl_on * (on_a + on_b * (on_gamma / max(max(ndl_on, ndv_on), 0.05))),
                0.0,
                1.15,
            ) * horizon * (1.0 - terrain_surface.terminator_break);
            let sand_ndl = mix(terrain_ndl_val, on_ndl, dry_sand_w * sand_dist_fade * 0.80);
            let sand_diffuse = sand_ndl + max(terrain_stand_lift - sand_ndl, 0.0) * 0.62;
            terrain_sun = direct_color * sand_diffuse * key_visibility;

            // Sand-to-sand warm radiative bounce onto shadowed leeward slip faces,
            // plus shadow-trough blue sky attenuation to prevent grey-brown cancellation.
            let shadow_side = 1.0 - clamp(sand_ndl * key_visibility, 0.0, 1.0);
            let sun_day = smoothstep(0.01, 0.20, sun_height) * horizon * local_weather_detail;
            let cool_atten = dry_sand_w * shadow_side * sun_day;
            terrain_ambient.b *= mix(1.0, 0.72, cool_atten);
            terrain_ambient.g *= mix(1.0, 0.92, cool_atten);
            let sand_bounce_albedo = clamp(
                albedo * vec3<f32>(1.48, 1.06, 0.58),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            let sand_bounce_facing = 0.55 + 0.45 * pow(clamp(dot(n, -sun_dir) * 0.5 + 0.5, 0.0, 1.0), 1.6);
            // Lift warm terracotta/amber bounce on shadowed slip faces at sunrise/golden hour (~+25%)
            // while keeping midday sunlit and shadowed dunes balanced and non-blown-out.
            let sand_low_sun = smoothstep(0.015, 0.08, sun_height)
                * (1.0 - smoothstep(0.28, 0.58, sun_height));
            let sand_shadow_boost = mix(0.26, 1.05 + 0.22 * sand_low_sun, shadow_side);
            let sand_sun_gate = mix(horizon, horizon * clamp(ld.sun_color_intensity.w, 0.0, 1.0), local_weather_detail)
                * smoothstep(0.30, 0.85, cloud_transmission);
            terrain_ambient += direct_color * sand_bounce_albedo
                * (0.16 * sand_bounce_facing * sand_shadow_boost * (1.0 - sky_up * 0.35)
                    * dry_sand_w * sand_sun_gate * sand_dist_fade);
        }
        // Jimenez multi-bounce colored AO for ambient fill + gentle direct-sun AO
        // so dune troughs and terrain crevices preserve warm chromaticity.
        let ao_colored = min(
            vec3<f32>(ao) / max(vec3<f32>(1.0) - (1.0 - ao) * albedo * 0.85, vec3<f32>(0.25)),
            vec3<f32>(1.0),
        );
        let direct_ao = mix(1.0, ao, 0.25);
        lit = albedo * motion_light * (terrain_ambient * ao_colored + (terrain_sun + base_moon) * direct_ao);
    }

    let half_direction = normalize(view + sun_dir);
    let min_roughness = mix(0.08, 0.06, road_puddle);
    let roughness = clamp(surface_material.roughness, min_roughness, 1.0);
    // Unresolved normal variation broadens the lobe instead of producing
    // isolated hot pixels that spatial edge smoothing cannot reconstruct.
    let r2 = roughness * roughness;
    let specular_power = clamp(2.0 / (r2 * r2 + normal_variance) - 2.0, 2.0, select(192.0, 2048.0, submerged));
    let f1 = 1.0 - max(dot(view, half_direction), 0.0);
    let f2 = f1 * f1;
    let fresnel = select(0.035 + 0.965 * (f2 * f2 * f1),
        water_fresnel(dot(view, half_direction)), submerged);
    let specular = pow(max(dot(n, half_direction), 0.0), specular_power)
        * ((specular_power + 2.0) * 0.125) * fresnel
        * ndl * key_visibility * material_detail;
    // Rough stone and plaster have a broad, weak response; metal and water
    // preserve a tighter highlight. Natural ground suppresses grazing plastic sheen
    // on default matte terrain while giving wetland pools, salt brine, and glacier ice true optics.
    if (!(is_foliage || (!TERRAIN_ONLY && material_id == 14u)) && !submerged) {
        var reflectance = select(vec3<f32>(0.55), albedo * 3.0, !TERRAIN_ONLY && material_id == 16u);
        if (!ARCH_ONLY && natural_ground) {
            reflectance = vec3<f32>(terrain_surface.gloss_scale);
            // Subtle sunlit backlit glow across standing grass/meadow/heath/sawgrass cover at low sun.
            let mb = max(dot(-view, sun_dir), 0.0);
            let mb2 = mb * mb;
            let meadow_back = (mb2 * mb2 * sqrt(mb)) * horizon;
            let back_tint = mix(vec3<f32>(1.0), vec3<f32>(1.16, 1.06, 0.72), wetland_w);
            let back_gain = mix(0.12, 0.18, wetland_w);
            lit += albedo * back_tint * direct_color * (meadow_back * terrain_surface.standing_cover * back_gain)
                * key_visibility * ao;
            // Backlit translucent cyan-turquoise glacier ice SSS on serac walls & crevasses.
            if (glacier_w > 0.005) {
                let ice_back = (mb2 * mb) * 0.55
                    + clamp(-0.50 * dot(n, sun_dir) + 0.50, 0.0, 1.0) * 0.24;
                lit += direct_color * vec3<f32>(0.16, 0.68, 0.96)
                    * (ice_back * glacier_w * 0.22 * horizon * key_visibility * mix(0.55, 1.0, ao));
            }
            // Velvety backlit / grazing dune-crest rim sheen on sunlit dry sand.
            if (dry_sand_w > 0.005) {
                let back_scatter = pow(mb, 3.2);
                let rim = pow(1.0 - clamp(dot(n, view), 0.0, 1.0), 2.3);
                let crest_sun_gate = smoothstep(-0.08, 0.22, dot(n, sun_dir)) * horizon * key_visibility;
                lit += albedo * vec3<f32>(1.28, 1.08, 0.76) * direct_color
                    * ((back_scatter * 0.16 + 0.04) * rim * dry_sand_w * crest_sun_gate * sand_dist_fade * mix(0.45, 1.0, ao));
            }
        } else if (is_arch_window) {
            reflectance = vec3<f32>(mix(0.85, 0.12, arch_mod.mullion));
        }
        lit += direct_color * reflectance * specular;
        // Sky/sunset Fresnel reflection on intertidal wet coasts, mudflat runnels,
        // marsh standing water pools, salt-flat brine pans, and specular glacier blue ice.
        let nat_mirror = select(0.0, smoothstep(0.32, 0.76, terrain_surface.gloss_scale), !ARCH_ONLY && natural_ground);
        let nat_env_w = max(tidal_wet, nat_mirror);
        if (!ARCH_ONLY && nat_env_w > 0.005 && material_detail > 0.0) {
            let r_tide = reflect(-view, n);
            let env_tide_raw = sample_reflected_environment(r_tide);
            let env_tide_luma = dot(env_tide_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
            let env_tide = env_tide_raw * min(1.0, 0.88 / (0.24 + env_tide_luma));
            let ft1 = 1.0 - max(dot(n, view), 0.0);
            let ft2 = ft1 * ft1;
            let f_tide = 0.03 + 0.97 * (ft2 * ft2 * ft1);
            let tide_sky_w = smoothstep(-0.15, 0.22, dot(r_tide, up));
            let smooth_refl = clamp(1.15 - roughness * 0.90, 0.25, 1.0);
            // Soften sky-env Fresnel on wetland sloughs and tint warmly with olive-tea
            // absorption so marsh channels read as shallow tea water nestled in reeds,
            // never metallic blue-grey concrete.
            let wetland_refl_tint = mix(vec3<f32>(1.0), vec3<f32>(0.84, 0.90, 0.74), wetland_w);
            let wetland_refl_scale = mix(1.0, 0.55, wetland_w);
            lit += env_tide * wetland_refl_tint * (clamp(0.05 + 0.62 * f_tide, 0.0, 0.68)
                * nat_env_w * wetland_refl_scale * smooth_refl * tide_sky_w * material_detail * ao);
        }
        // Subtle cool sky glint on pitched slate, shingle, kawara, and metal roofs.
        if (!TERRAIN_ONLY && arch_mod.slate_sheen > 0.005 && material_detail > 0.0) {
            let r_roof = reflect(-view, n);
            let sky_roof = sample_reflected_environment(r_roof);
            let sky_roof_luma = dot(sky_roof, vec3<f32>(0.2126, 0.7152, 0.0722));
            let roof_env = sky_roof * min(1.0, 0.65 / (0.25 + sky_roof_luma)) * vec3<f32>(0.84, 0.90, 1.0);
            let rf1 = 1.0 - max(dot(n, view), 0.0);
            let roof_fresnel = 0.06 + 0.06 * (rf1 * rf1 * rf1);
            let roof_sky_w = smoothstep(-0.08, 0.25, dot(r_roof, up));
            lit += roof_env * (roof_fresnel * arch_mod.slate_sheen * roof_sky_w * material_detail * ao);
        }
    }
    if (is_foliage || (!TERRAIN_ONLY && material_id == 14u)) {
        // Backlit foliage subsurface scattering (SSS) with stronger thin-leaf
        // translucency on 3D foliage cards (mat_id 22..65) and soft rose glow on Sakura.
        let v_back = max(dot(-view, sun_dir), 0.0);
        let through = pow(v_back, 2.6) * 0.88 + pow(v_back, 1.35) * 0.28;
        let back_wrap = clamp(-0.65 * dot(n, sun_dir) + 0.35, 0.0, 1.0);
        let autumn_hue = smoothstep(0.85, 1.35, albedo.r / max(albedo.g, 0.005));
        var sss_tint = mix(
            vec3<f32>(1.38, 1.52, 0.38),
            vec3<f32>(1.78, 1.08, 0.24),
            autumn_hue,
        );
        sss_tint = mix(sss_tint, vec3<f32>(1.65, 1.18, 1.32), sakura_bloom);
        let leaf_thinness = select(
            0.72,
            (1.0 - foliage_card.b * 0.90) * (0.68 + 0.62 * foliage_card.g),
            is_foliage_card,
        );
        let crown_rim = 0.24 + 0.76 * in.ao;
        let sss_gain = select(0.40, 0.66, is_foliage_card) * mix(1.0, 1.28, sakura_bloom);
        let transmit = albedo * sss_tint * leaf_thinness * crown_rim * sss_gain;
        lit += direct_color * transmit * (through + back_wrap * 0.28) * horizon * key_visibility;
    }

    // Physical wet environment reflection (replaces unlit night-glowing blue lobe)
    // + mirror puddles with animated raindrop ripples on roads & flat roofs.
    if (wet_amount > 0.001 && material_detail > 0.0) {
        let r_wet = reflect(-view, n);
        let env_wet_raw = sample_reflected_environment(r_wet);
        let env_wet_luma = dot(env_wet_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
        let env_wet = env_wet_raw * min(1.0, 0.85 / (0.24 + env_wet_luma));
        let fw1 = 1.0 - max(dot(n, view), 0.0);
        let fw2 = fw1 * fw1;
        let fw5 = fw2 * fw2 * fw1;
        let f_wet = 0.025 + 0.975 * fw5;
        let wet_sky_w = smoothstep(-0.14, 0.20, dot(r_wet, up));
        let smooth_factor = clamp((1.0 - roughness) * (1.0 - roughness), 0.05, 1.0);
        let wet_refl_strength = clamp(f_wet * smooth_factor * 0.72, 0.0, 0.65)
            * wet_amount * wet_sky_w * material_detail * ao * (1.0 - road_puddle * 0.85);
        lit += env_wet * wet_refl_strength;

        if (!TERRAIN_ONLY && road_puddle > 0.001) {
            // Standing rain puddles reflect the sky environment via Schlick Fresnel
            // using the ripple-perturbed normal `n`, plus shimmering warm/neon urban
            // city reflections at night.
            let f_puddle = 0.02 + 0.98 * fw5;
            var env_puddle = env_wet_raw * min(1.0, 0.90 / (0.22 + env_wet_luma));
            let night_city_puddle = (1.0 - smoothstep(-0.10, 0.08, solar_alt))
                * clamp(g.sky.w, 0.0, 1.0) * local_weather_detail;
            if (night_city_puddle > 0.005) {
                let p_shimmer = arch_hash2(floor(vec2<f32>(
                    dot(material_position, arch_east),
                    dot(material_position, arch_north),
                ) * 0.35));
                let puddle_city_tint = mix(
                    vec3<f32>(0.24, 0.13, 0.045),
                    mix(vec3<f32>(0.22, 0.06, 0.14), vec3<f32>(0.05, 0.16, 0.24), fract(p_shimmer * 7.3)),
                    smoothstep(0.62, 0.92, p_shimmer) * 0.55,
                );
                env_puddle += puddle_city_tint * (0.45 + 0.55 * f_puddle) * night_city_puddle;
            }
            let puddle_refl = clamp(0.16 + 0.80 * f_puddle, 0.0, 0.92) * road_puddle * material_detail;
            lit = mix(lit * mix(1.0, 0.78, road_puddle), env_puddle, puddle_refl);
        }
    }

    // Sculpted subsurface runtime snow: warm sunlit powder + luminous sapphire-blue
    // sky/SSS shadows + close-range (< 55 m) TAA-safe crystalline powder micro-sparkle.
    if (runtime_snow > 0.001) {
        let snow_ndl = max(dot(snow_n, sun_dir), 0.0) * horizon;
        let snow_wrap = clamp((dot(snow_n, sun_dir) + 0.35) / 1.35, 0.0, 1.0) * horizon;
        let snow_sun = direct_color * (snow_ndl * key_visibility);
        let snow_sss_warm = direct_color * vec3<f32>(0.98, 0.90, 0.84)
            * (max(snow_wrap - snow_ndl * 0.65, 0.0) * 0.18 * key_visibility);
        let snow_sky_shadow = ambient * vec3<f32>(0.68, 0.81, 0.98)
            + ld.hemi_sky.rgb * vec3<f32>(0.08, 0.14, 0.24)
                * (1.0 - clamp(snow_ndl * key_visibility, 0.0, 1.0)) * horizon * local_weather_detail;
        var snow_lit = (vec3<f32>(0.92, 0.91, 0.89) * snow_sun + snow_sss_warm
            + vec3<f32>(0.84, 0.89, 0.96) * snow_sky_shadow + vec3<f32>(0.78, 0.83, 0.89) * base_moon)
            * mix(0.76, 1.0, ao);
        // Subtle icy grazing sheen + close-range sunlit crystalline powder micro-sparkle (<= 0.45 HDR).
        let snow_dist = length(in.world_pos);
        let sparkle_dist = (1.0 - smoothstep(18.0, 55.0, snow_dist))
            * (1.0 - smoothstep(0.05, 0.22, water_footprint))
            * smoothstep(0.08, 0.35, snow_ndl * key_visibility);
        if (sparkle_dist > 0.005) {
            let sp_cell = floor(material_position * 16.0);
            let h1 = arch_hash3(sp_cell);
            let h2 = arch_hash3(sp_cell + vec3<f32>(31.7, 17.3, 53.1));
            let h3 = arch_hash3(sp_cell + vec3<f32>(71.1, 43.9, 11.3));
            let facet_n = normalize(snow_n + (vec3<f32>(h1, h2, h3) - vec3<f32>(0.5)) * 0.85);
            let g1 = max(dot(facet_n, half_direction), 0.0);
            let g2 = g1 * g1;
            let g4 = g2 * g2;
            let g8 = g4 * g4;
            let glint = (g8 * g4 * g2) * smoothstep(0.65, 0.96, h3);
            snow_lit += min(direct_color * (glint * sparkle_dist * 0.65), vec3<f32>(0.45));
        }
        lit = mix(lit, snow_lit, runtime_snow);
    }
    // Close-range (< 30 m) TAA-safe dry quartz sand micro-sparkle (<= 0.28 HDR).
    if (!ARCH_ONLY && dry_sand_w > 0.005 && material_detail > 0.0) {
        let sand_dist = length(in.world_pos);
        let quartz_gate = dry_sand_w
            * (1.0 - smoothstep(10.0, 30.0, sand_dist))
            * (1.0 - smoothstep(0.025, 0.085, water_footprint))
            * smoothstep(0.12, 0.42, ndl * key_visibility)
            * material_detail;
        if (quartz_gate > 0.005) {
            let q_cell = floor(material_position * 26.0);
            let qh1 = arch_hash3(q_cell);
            let qh2 = arch_hash3(q_cell + vec3<f32>(29.3, 19.7, 47.1));
            let qh3 = arch_hash3(q_cell + vec3<f32>(67.9, 41.3, 13.7));
            let q_facet_n = normalize(n + (vec3<f32>(qh1, qh2, qh3) - vec3<f32>(0.5)) * 0.92);
            let q1 = max(dot(q_facet_n, half_direction), 0.0);
            let q2 = q1 * q1;
            let q4 = q2 * q2;
            let q8 = q4 * q4;
            let q16 = q8 * q8;
            let q_glint = (q16 * q8 * q4) * smoothstep(0.72, 0.97, qh3);
            lit += min(
                direct_color * vec3<f32>(1.06, 0.98, 0.86) * (q_glint * quartz_gate * 0.55),
                vec3<f32>(0.28),
            );
        }
    }

    // Cold-morning grazing hoarfrost / rime (temp in [-5, 2]°C, humidity > 0.72, snow < 0.25).
    if (!emissive_surface && !submerged && snow_eligible_surface && local_weather_detail > 0.001
        && g.weather0.x > -5.5 && g.weather0.x < 2.5 && g.weather0.y > 0.70 && g.weather1.y < 0.26) {
        let frost_temp = smoothstep(-5.5, -3.5, g.weather0.x) * (1.0 - smoothstep(0.5, 2.5, g.weather0.x));
        let frost_humid = smoothstep(0.70, 0.86, g.weather0.y);
        let frost_snow_gate = 1.0 - smoothstep(0.14, 0.26, max(g.weather1.y, runtime_snow));
        let frost_up = smoothstep(0.35, 0.82, dot(base_normal, up));
        let fg1 = 1.0 - max(dot(n, view), 0.0);
        let frost_grazing = 0.28 + 0.72 * (fg1 * fg1 * sqrt(fg1));
        let frost_w = clamp(
            frost_temp * frost_humid * frost_snow_gate * frost_up * frost_grazing * local_weather_detail * 0.42,
            0.0,
            0.42,
        );
        if (frost_w > 0.001) {
            let rime_col = vec3<f32>(0.78, 0.86, 0.95) * (ambient + base_sun * 0.90) * mix(0.80, 1.0, ao);
            lit = mix(lit, rime_col, frost_w);
        }
    }
    if (submerged && material_detail > 0.0) {
        // Minimal safe inline-fountain Fresnel reflection fallback (all real
        // water batches are shaded by the dedicated `water_pass`).
        let reflected_sky = sample_reflected_environment(reflect(-view, n));
        let reflection = water_fresnel(max(dot(n, view), 0.0));
        lit = mix(lit, reflected_sky, clamp(reflection, 0.0, 0.92) * material_detail);
        lit += direct_color * (specular * 0.35);
    }
    if (glass_surface && material_detail > 0.0) {
        let r_win = reflect(-view, n);
        let environment = sample_reflected_environment(r_win);
        if (is_highrise) {
            let hr_sys = (material_id - 103u) % 8u;
            let ndv = max(dot(n, view), 0.0);
            let r_up = dot(r_win, up);
            let r_sun = max(dot(r_win, sun_dir), 0.0);
            let night_w = 1.0 - smoothstep(-0.10, 0.08, solar_alt);
            let day_w = smoothstep(-0.02, 0.12, solar_alt);

            // Crisp architectural mirror sky + clouds + horizon gradient + reflected neighboring skyline!
            let ld_horizon = mix(ld.sky_horizon_away.rgb, ld.sky_horizon_sun.rgb, r_sun * r_sun);
            let ld_sky = mix(ld_horizon, ld.sky_zenith.rgb, smoothstep(0.0, 0.72, max(r_up, 0.0)));
            let sky_combined = mix(environment, ld_sky, 0.42);
            let sky_luma = dot(sky_combined, vec3<f32>(0.2126, 0.7152, 0.0722));
            let rs2 = r_sun * r_sun;
            let rs4 = rs2 * rs2;
            let rs8 = rs4 * rs4;
            let rs16 = rs8 * rs8;
            let rs32 = rs16 * rs16;
            let glint_aa = 1.0 / (1.0 + normal_variance * 24.0);
            let sky_refl = sky_combined * min(1.0, 1.15 / (0.20 + sky_luma))
                + direct_color * ((rs32 * rs8 * rs2) * 0.95 * day_w * key_visibility * glint_aa);

            // Procedural reflected neighboring urban skyline silhouettes below the horizon line.
            let cw_pole = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
            let cw_east = normalize(cross(cw_pole, up));
            let refl_az = atan2(dot(r_win, cross(up, cw_east)), dot(r_win, cw_east));
            let sky_col_id = floor(refl_az * 14.0);
            let sky_col_h = arch_hash2(vec2<f32>(sky_col_id, 7.3));
            let bldg_refl_top = -0.14 + sky_col_h * 0.24;
            let in_neighbor = 1.0 - smoothstep(bldg_refl_top - 0.025, bldg_refl_top + 0.025, r_up);
            let neighbor_day = mix(
                ld.hemi_ground.rgb * (ld.hemi_ground.w * 0.45),
                ld_horizon * 0.36 + direct_color * 0.08 * sky_col_h,
                smoothstep(-0.28, 0.06, r_up),
            );
            let neighbor_night = vec3<f32>(0.012, 0.018, 0.032)
                + vec3<f32>(0.14, 0.085, 0.035) * clamp(g.sky.w, 0.0, 1.0)
                    * step(0.62, arch_hash2(vec2<f32>(sky_col_id * 3.0, floor(r_up * 26.0))));
            let urban_refl = mix(neighbor_day, neighbor_night, night_w);
            let cw_env = mix(sky_refl, urban_refl, in_neighbor * (1.0 - smoothstep(0.08, 0.24, r_up)));

            // Coated architectural curtain-wall metallic-oxide glass reflectance (F0 = 0.14..0.36)
            // + authentic system-tinted mirror hues (silver-blue, crisp cyan-ice, champagne-bronze).
            var coat_f0 = 0.28;
            var coat_tint = vec3<f32>(0.82, 0.91, 0.99);
            if (hr_sys == 1u) {
                coat_f0 = 0.36;
                coat_tint = vec3<f32>(0.88, 0.94, 1.00);
            } else if (hr_sys == 2u) {
                coat_f0 = 0.32;
                coat_tint = vec3<f32>(0.96, 0.86, 0.72);
            } else if (hr_sys == 3u) {
                coat_f0 = 0.20;
                coat_tint = vec3<f32>(0.84, 0.89, 0.94);
            } else if (hr_sys >= 5u) {
                coat_f0 = 0.16;
                coat_tint = vec3<f32>(0.80, 0.88, 0.95);
            }
            let gf1 = 1.0 - ndv;
            let glass_fresnel = coat_f0 + (0.95 - coat_f0) * (gf1 * gf1 * gf1);
            let glass_refl_w = clamp(glass_fresnel * tower.glass, 0.0, 0.94) * material_detail;
            lit = mix(lit, cw_env * coat_tint, glass_refl_w);
            if (hr_metal_mask > 0.01) {
                let metal_fresnel = 0.18 + 0.62 * (gf1 * gf1 * gf1 * sqrt(gf1));
                lit = mix(lit, cw_env * mix(vec3<f32>(0.86, 0.90, 0.94), tower.color * 1.4, 0.35), metal_fresnel * hr_metal_mask * material_detail * 0.62);
            }
        } else {
            // Physical architectural glazing reflection: blend cached sky environment
            // with LookDev horizon/mid-dome gradient tinted subtle blue-slate glass.
            let r_up = dot(r_win, up);
            let r_sun = max(dot(r_win, sun_dir), 0.0);
            let ld_horizon = mix(ld.sky_horizon_away.rgb, ld.sky_horizon_sun.rgb, r_sun * r_sun);
            let ld_sky = mix(ld_horizon, ld.sky_mid.rgb, smoothstep(0.0, 0.55, max(r_up, 0.0)));
            let ground_refl = ld.hemi_ground.rgb * ld.hemi_ground.w * 0.55;
            let sky_mix = mix(environment, ld_sky, 0.45 * local_weather_detail);
            let env_raw = mix(ground_refl, sky_mix, smoothstep(-0.20, 0.08, r_up));
            let env_luma = dot(env_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
            let win_refl = env_raw * min(1.0, 0.85 / (0.28 + env_luma)) * vec3<f32>(0.72, 0.82, 0.88);
            let wn1 = 1.0 - max(dot(n, view), 0.0);
            let wn2 = wn1 * wn1;
            let f_win = (0.08 + 0.72 * (wn2 * wn2))
                * (1.0 - arch_mod.mullion);
            lit = mix(lit, win_refl, f_win * material_detail);
        }
    }

    if is_highrise && g.viewport.w > 0.5 {
        let night = 1.0 - smoothstep(-0.10, 0.07, solar_alt);
        let dusk = 1.0 - smoothstep(-0.04, 0.14, solar_alt);
        lit += tower.emission * max(night, dusk * 0.78);
    }

    // Treat the discharge as a localized cloud-height source instead of a
    // global color lift. Nearby faces turn toward it, range falls off through
    // the storm, and the existing fog below attenuates the result.
    if g.weather2.w > 0.002 {
        let strike_latitude = g.weather4.z;
        let strike_longitude = g.weather4.w;
        let strike_cos_latitude = cos(strike_latitude);
        let strike_direction = vec3<f32>(
            strike_cos_latitude * cos(strike_longitude),
            strike_cos_latitude * sin(strike_longitude),
            sin(strike_latitude),
        );
        let strike_ground = g.planet_center.xyz
            + strike_direction * g.planet_center.w;
        let electrical_source = strike_ground + strike_direction
            * mix(g.weather3.x, g.weather3.y, 0.42);
        let toward_source = electrical_source - in.world_pos;
        let source_distance = length(toward_source);
        let facing = max(dot(n, toward_source / max(source_distance, 1.0)), 0.0);
        let range_falloff = exp(-source_distance / 24000.0);
        let electrical_light = (0.10 + facing * 0.52) * range_falloff * g.weather2.w;
        lit += albedo * vec3<f32>(0.46, 0.57, 0.88) * electrical_light;
    }
    // Lit panes already have source-fitted opening geometry. Emission fills
    // that opening without a second grid inside it. Legacy facade proxies
    // retain their area coverage; horizontal surfaces never emit.
    if (!TERRAIN_ONLY) {
        var window_coverage = 0.0;
        switch layer {
            case 18u: { window_coverage = 1.0; }
            case 19u: { window_coverage = 0.1008; }
            case 20u: { window_coverage = 0.20; }
            case 21u: { window_coverage = 0.3456; }
            default: {}
        }
        if (g.viewport.w > 0.5) {
            let vertical_face = 1.0 - smoothstep(0.30, 0.72, abs(dot(n, up)));
            let night = 1.0 - smoothstep(-0.10, 0.07, solar_alt);
            let dusk = 1.0 - smoothstep(-0.04, 0.14, solar_alt);
            let city_glow_w = clamp(g.sky.w, 0.0, 1.0) * max(night, dusk * 0.65);

            // Illuminated night streets & sidewalks: warm golden streetlamp pools +
            // subtle urban traffic glints eliminate pitch-black street canyon voids!
            if (is_road_surface && city_glow_w > 0.04 && material_detail > 0.0) {
                let st_pole = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
                let st_east = normalize(cross(st_pole, up));
                let r_e = dot(material_position, st_east);
                let r_n = dot(material_position, cross(up, st_east));
                let lamp_cell = floor(vec2<f32>(r_e / 20.0, r_n / 20.0));
                let lh1 = arch_hash2(lamp_cell);
                let lh2 = arch_hash2(lamp_cell + vec2<f32>(17.3, 41.9));
                let local_p = (fract(vec2<f32>(r_e / 20.0, r_n / 20.0)) - vec2<f32>(0.5)) * 20.0
                    - (vec2<f32>(lh1, lh2) - vec2<f32>(0.5)) * 6.0;
                let lamp_r2 = dot(local_p, local_p);
                let lamp_pool = exp(-lamp_r2 / 72.0) * (0.60 + 0.45 * lh1);
                let lamp_col = mix(vec3<f32>(1.05, 0.62, 0.22), vec3<f32>(1.02, 0.82, 0.54), lh2);
                let street_albedo = max(albedo, vec3<f32>(0.055, 0.052, 0.048));
                lit += street_albedo * lamp_col * (lamp_pool * 0.44 + 0.075) * city_glow_w * material_detail;
                // Subtle warm headlight & ruby-red taillight glints along dense city avenues.
                if (material_id == 7u && g.sky.w > 0.35) {
                    let car_cell = floor(vec2<f32>(r_e / 14.0, r_n / 14.0));
                    let ch = arch_hash2(car_cell + vec2<f32>(73.1, 19.7));
                    if (ch > 0.68) {
                        let cp = (fract(vec2<f32>(r_e / 14.0, r_n / 14.0)) - vec2<f32>(0.5)) * 14.0;
                        let car_spot = exp(-dot(cp, cp) / 1.8);
                        let is_tail = ch > 0.84;
                        let car_col = select(vec3<f32>(1.35, 1.15, 0.78), vec3<f32>(1.45, 0.14, 0.08), is_tail);
                        lit += car_col * (car_spot * 0.52 * smoothstep(0.35, 0.75, g.sky.w) * night * material_detail);
                    }
                }
            }

            // Warm street-canyon & storefront uplight wash on lower urban building walls
            // so Manhattan & Tokyo avenues glow softly from street level instead of black void.
            if ((is_building_arch || is_highrise) && vertical_face > 0.2 && city_glow_w > 0.08) {
                let low_canyon = mix(0.28, 1.0, clamp((1.0 - in.ao) * 1.6, 0.0, 1.0));
                let canyon_tint = mix(vec3<f32>(0.96, 0.58, 0.24), vec3<f32>(0.78, 0.54, 0.86), smoothstep(0.70, 0.96, g.sky.w) * 0.22);
                lit += max(albedo, vec3<f32>(0.045)) * canyon_tint * (0.14 * low_canyon * city_glow_w * vertical_face);
            }

            if (is_arch_window) {
                if (material_id == 18u) {
                    let glow = max(night, dusk * 0.85);
                    lit += arch_mod.emissive * glow * vertical_face;
                } else if (material_id == 15u) {
                    // Warm dusk/night occupancy across residential & urban windows
                    // everywhere (including towns and mountain villages).
                    let occ_gain = mix(0.85, 1.05, smoothstep(0.15, 0.55, g.sky.w));
                    lit += arch_mod.emissive * (occ_gain * max(night, dusk * 0.78) * vertical_face * arch_mod.dusk_lit);
                }
            } else if (window_coverage > 0.0) {
                // Match the warm residential highrise light's color and radiance.
                lit += vec3<f32>(0.86, 0.58, 0.29) * 0.16 * window_coverage * night * vertical_face;
            }
            if (material_id == 91u && ((in.face_mat >> 13u) & 3u) == 1u) {
                lit += arch_mod.emissive * max(night, dusk * 0.75);
            }
        }

        // Observation-tower obstruction lamp: staggered per-tower slow red aviation pulse
        // (0.45..4.2 HDR) with crisp crimson bloom halo; daylight retains painted red cap.
        if (g.viewport.w > 0.5 && material_id == 71u) {
            let night = 1.0 - smoothstep(-0.10, 0.07, solar_alt);
            let b_phase = arch_hash3(floor(material_position / 16.0)) * 6.2831853;
            let pulse_wave = 0.5 + 0.5 * sin(g.temporal.w * 2.6 + b_phase);
            let pulse = mix(0.45, 4.2, pow(pulse_wave, 2.2));
            lit += vec3<f32>(1.0, 0.028, 0.012) * pulse * night;
        }

        // Curated-landmark fixtures retain their authored surface colors by day and
        // become emissive only at night. Eiffel sparkle fixtures join the warm
        // architectural wash between shows, then switch to a sparse on/off
        // multi-colour duty cycle for five minutes from every simulation-clock
        // hour mark. Each fixture has a stable phase but re-rolls several times
        // per second, producing glitter rather than a synchronized tower pulse.
        if (RARE_SURFACES && g.viewport.w > 0.5 && (material_id == 79u || material_id == 80u)) {
            let night = 1.0 - smoothstep(-0.10, 0.07, solar_alt);
            let hourly_show = material_id == 80u && g.temporal.w < 300.0;
            if (!hourly_show) {
                let steady_strength = select(0.92, 0.54, material_id == 80u);
                lit += vec3<f32>(1.24, 0.43, 0.055) * night * steady_strength;
            } else {
                let fixture_phase = dot(
                    floor(abs(in.local_pos) * 0.5),
                    vec3<f32>(12.9898, 78.233, 37.719),
                );
                let flash_tick = floor(g.weather2.x * 8.0);
                let flash_hash = fract(sin(fixture_phase + flash_tick * 17.17) * 43758.5453);
                let colour_hash = fract(sin(fixture_phase * 1.71 + flash_tick * 3.11) * 24634.6345);
                var sparkle_colour = vec3<f32>(1.30, 0.18, 0.62);
                if (colour_hash < 0.25) {
                    sparkle_colour = vec3<f32>(0.12, 0.82, 1.42);
                } else if (colour_hash < 0.50) {
                    sparkle_colour = vec3<f32>(0.24, 1.24, 0.38);
                } else if (colour_hash < 0.75) {
                    sparkle_colour = vec3<f32>(1.48, 0.72, 0.08);
                }
                // A fixture below the threshold contributes no emission at all.
                // Roughly one third are lit on any tick; the independently
                // hashed next tick turns some off while lighting others.
                let flash = smoothstep(0.67, 0.78, flash_hash)
                    * (1.35 + smoothstep(0.78, 0.98, flash_hash) * 1.25);
                lit += sparkle_colour * night * flash;
            }
        }

        // Catalog fixtures (variant 0) retain the artist's color and remain perfectly steady.
        // Variants 1..3 add procedural LED billboards, neon blade signs, and crown light shows.
        // All emission is attenuated by the same atmosphere as their housing.
        if (material_id == 94u) {
            if (city_light_variant == 0u) {
                if (g.viewport.w > 0.5) {
                    let night = 1.0 - smoothstep(-0.10, 0.07, solar_alt);
                    let dusk = 1.0 - smoothstep(-0.04, 0.14, solar_alt);
                    lit += in.color * (2.4 * max(night, dusk * 0.72));
                }
            } else {
                lit += cl_detail.emission;
            }
        }
    }
    // Exact 35 m clear-air foreground dead-zone fast exit: skips atmospheric
    // column integration when optical depth is identically zero.
    let aerial_vis = clamp(g.weather0.z, 120.0, 250000.0);
    let aerial_dead_zone = 35.0 * smoothstep(3000.0, 18000.0, aerial_vis);
    if (dot(in.world_pos, in.world_pos) <= aerial_dead_zone * aerial_dead_zone) {
        return vec4<f32>(lit, 1.0);
    }
    return vec4<f32>(apply_aerial_perspective_lut(lit, in.world_pos, in.clip.xy, in.sample_pitch_m), 1.0);
}

// Dedicated lightweight fragment shader for 3D near-tree instances (`vs_tree`).
// Carries zero terrain, building, road, water, or window shading paths so 3D
// forest rendering achieves high GPU occupancy with identical foliage/bark look.
@fragment
fn fs_tree(in: TreeVsOut) -> @location(0) vec4<f32> {
    let card_uv_dx = dpdx(in.card_uv);
    let card_uv_dy = dpdy(in.card_uv);
    let world_dx = dpdx(in.world_pos);
    let world_dy = dpdy(in.world_pos);

    let pixel = vec2<u32>(floor(in.clip.xy));
    let pixel_noise = pixel_hash(pixel);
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
            let lod_noise = pixel_hash(pixel + vec2<u32>(173u, 941u));
            let alpha = in.tree_lod_alpha;
            let keep_lod = select(lod_noise >= 1.0 + alpha, lod_noise < alpha, 0.0 <= alpha);
            if (!keep_lod) {
                discard;
            }
        }
    }

    let is_foliage_card = is_foliage && ((in.face_mat & (1u << 13u)) != 0u);
    var foliage_card = vec4<f32>(0.72, 0.5, 0.0, 1.0);
    if (is_foliage_card) {
        foliage_card = textureSampleGrad(
            foliage_atlas_tex, atlas_samp, in.card_uv, card_uv_dx, card_uv_dy,
        );
        if (foliage_card.a < 0.44) {
            discard;
        }
    }

    let base_normal = normalize(in.base_normal);
    var n = base_normal;
    let material_detail = 1.0 - smoothstep(48.0, 512.0, in.sample_pitch_m);
    let material_position = in.world_pos + g.material_origin.xyz;
    let pc = g.planet_center.xyz;
    let up = normalize(in.world_pos - pc);
    let stable_ecef = in.world_pos - pc;

    var albedo = in.color;
    var ao = mix(0.62, 1.0, in.ao);
    var motion_light = 1.0;
    var sakura_bloom = 0.0;

    let tree_base_lod = 0.5 * log2(max(max(dot(world_dx, world_dx), dot(world_dy, world_dy)), 1e-12)) + 10.0;
    if (is_foliage || material_id == 14u) {
        if ((in.face_mat & 0x80000000u) != 0u) {
            ao = mix(0.28, 1.0, in.ao);
        }
        if (is_foliage_card) {
            let leaf_lum = 0.46 + 0.90 * foliage_card.r;
            let leaf_tint = mix(vec3<f32>(0.84, 0.94, 0.96), vec3<f32>(1.24, 1.12, 0.70), foliage_card.g);
            let twig_col = vec3<f32>(0.055, 0.042, 0.030) * (0.65 + 0.75 * foliage_card.r);
            albedo = mix(albedo * leaf_lum * leaf_tint, twig_col, foliage_card.b * 0.88);
        } else if (is_foliage && material_detail > 0.0) {
            let uv_a = (material_position.xy + vec2<f32>(material_position.z * 0.67, -material_position.z * 0.41)) / 8.0;
            let clump_n = sample_noise_planar_lod(uv_a, tree_base_lod, 3.0);
            let uv_b = (material_position.yz + vec2<f32>(material_position.x * 0.53, material_position.x * 0.79)) / 18.0;
            let clump_m = sample_noise_planar_lod(uv_b, tree_base_lod, 4.169925);
            let perturb = vec3<f32>(
                (clump_n.r - 0.5) * 1.15 + (clump_m.g - 0.5) * 0.65,
                (clump_n.g - 0.5) * 1.05 + (clump_m.r - 0.5) * 0.55,
                (clump_n.b - 0.5) * 1.15 + (clump_m.b - 0.5) * 0.65,
            ) * (0.75 * material_detail);
            n = normalize(base_normal + (perturb - base_normal * dot(base_normal, perturb)));
            let tone = ((clump_n.r - 0.5) * 0.48 + (clump_m.a - 0.5) * 0.36) * material_detail;
            albedo *= vec3<f32>(1.0)
                + min(tone, 0.0) * vec3<f32>(0.68, 0.58, 0.42)
                + max(tone, 0.0) * vec3<f32>(0.55, 0.42, 0.20);
        }
        if (is_foliage) {
            // 1-tap smooth 240 m stand tonal drift matching tree_impostor.wgsl.
            let f_uv_stand = (material_position.xy + vec2<f32>(material_position.z * 0.71, -material_position.z * 0.59)) / 240.0;
            let f_stand = sample_noise_planar_lod(f_uv_stand, tree_base_lod, 7.906891);
            let stand_t = smoothstep(0.32, 0.68, f_stand.r);
            let stand_warm = smoothstep(0.34, 0.66, f_stand.g);
            let stand_val = 0.90 + 0.20 * stand_t;
            let stand_hue = mix(vec3<f32>(0.92, 0.99, 1.04), vec3<f32>(1.08, 1.02, 0.90), stand_warm);
            albedo *= stand_val * stand_hue;

            let semantic = material_id - 22u;
            let season = semantic / 4u;
            let motion = semantic % 4u;
            let phase = g.surface.x;
            let autumn = smoothstep(0.56, 0.69, phase) * (1.0 - smoothstep(0.84, 0.94, phase));
            let winter = smoothstep(0.80, 0.96, phase) * (1.0 - smoothstep(0.08, 0.20, phase));
            let spring = smoothstep(0.08, 0.18, phase) * (1.0 - smoothstep(0.28, 0.38, phase));
            let turn_weight = autumn * (0.42 + 0.28 * stand_warm);
            let autumn_ochre = vec3<f32>(0.29, 0.19, 0.052);
            let autumn_amber = vec3<f32>(0.27, 0.115, 0.038);
            let autumn_russet = vec3<f32>(0.185, 0.055, 0.030);
            let deep_green_holdout = vec3<f32>(0.048, 0.095, 0.038);
            switch season {
                case 0u: { albedo *= mix(vec3<f32>(0.76, 0.88, 0.78), vec3<f32>(0.96, 0.99, 0.94), 1.0 - winter * 0.20); }
                case 1u: { albedo *= mix(vec3<f32>(0.82, 0.90, 0.78), vec3<f32>(0.98, 1.00, 0.94), g.weather1.x); }
                case 2u: {
                    let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.24);
                    albedo = mix(holdout, mix(autumn_ochre, autumn_amber, smoothstep(0.25, 0.82, stand_warm)), turn_weight * 0.72);
                }
                case 3u: {
                    let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.22);
                    albedo = mix(holdout, mix(autumn_amber, autumn_russet, smoothstep(0.22, 0.78, stand_warm)), turn_weight * 0.74);
                }
                case 4u: {
                    let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.20);
                    albedo = mix(holdout, mix(autumn_russet, autumn_amber, smoothstep(0.25, 0.82, stand_warm)), turn_weight * 0.76);
                }
                case 5u: {
                    let holdout = mix(albedo, deep_green_holdout, autumn * (1.0 - turn_weight) * 0.24);
                    albedo = mix(holdout, mix(autumn_ochre, autumn_amber, smoothstep(0.30, 0.85, stand_warm)), turn_weight * 0.74);
                }
                case 6u: {
                    let dry = clamp((1.0 - g.weather0.y) * (1.0 - g.weather1.x), 0.0, 1.0);
                    albedo = mix(albedo, vec3<f32>(0.28, 0.21, 0.085), dry * 0.72);
                }
                case 7u: {
                // Luminous cloud-like pale Sakura cherry-blossom pink/white.
                let sakura_white = vec3<f32>(0.94, 0.85, 0.88);
                let sakura_blush = vec3<f32>(0.90, 0.66, 0.74);
                let sakura_col = mix(sakura_blush, sakura_white, smoothstep(0.25, 0.78, stand_t));
                albedo = mix(albedo, sakura_col, spring * 0.90);
                sakura_bloom = spring;
            }
                case 8u: { albedo = mix(albedo, vec3<f32>(0.88, 0.64, 0.70), spring * 0.72); }
                case 9u: { albedo *= mix(vec3<f32>(0.78, 0.84, 0.65), vec3<f32>(1.02, 1.05, 0.96), g.weather1.x); }
                default: { albedo *= mix(vec3<f32>(0.88, 0.86, 0.70), vec3<f32>(1.0), g.weather0.y); }
            }
            let wind_speed = length(g.wind.xy) + g.wind.w * 0.35;
            var amplitude = 0.018;
            switch motion {
                case 1u: { amplitude = 0.040; }
                case 2u: { amplitude = 0.060; }
                case 3u: { amplitude = 0.085; }
                default: {}
            }
            let distant_fade = 1.0 - smoothstep(18.0, 90.0, in.sample_pitch_m);
            let phase_motion = dot(stable_ecef * 0.0025, vec3<f32>(0.71, 0.37, 0.53))
                + g.weather2.x * (0.7 + wind_speed * 0.08);
            motion_light += sin(phase_motion) * amplitude
                * smoothstep(0.8, 12.0, wind_speed) * distant_fade;
        }
    } else if (material_id == 13u && material_detail > 0.0) {
        // Close-range vertical bark furrows with `smooth_samp` (skipped beyond 45 m).
        let cam_dist = length(in.world_pos);
        if (cam_dist < 45.0) {
            let footprint = max(length(world_dx), length(world_dy));
            let bark_vis = (1.0 - smoothstep(0.04, 0.25, footprint))
                * (1.0 - smoothstep(32.0, 45.0, cam_dist))
                * material_detail;
            if (bark_vis > 0.005) {
                let pole_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.z) > 0.92);
                let east = normalize(cross(pole_ref, up));
                let north = cross(up, east);
                let b_p = vec3<f32>(dot(material_position, east), dot(material_position, up), dot(material_position, north));
                let bn = vec3<f32>(dot(base_normal, east), dot(base_normal, up), dot(base_normal, north));
                let bw2 = bn * bn;
                let bw_raw = (bw2 * bw2) / max(dot(bw2, bw2), 1e-5);
                let bw_trim = max(bw_raw - vec3<f32>(0.04), vec3<f32>(0.0));
                let bw = bw_trim / max(bw_trim.x + bw_trim.y + bw_trim.z, 1e-5);
                let inv_u = 1.0 / 1.45;
                let inv_v = 1.0 / 6.2;
                let inv_nu = 1.0 / 1.85;
                let inv_nv = 1.0 / 7.8;
                var bark_grad = vec3<f32>(0.0);
                var bark_n = vec4<f32>(0.0);
                if (bw.x > 0.0) {
                    let s = sample_slope_planar_lod(
                        vec2<f32>(b_p.z * inv_u, b_p.y * inv_v),
                        tree_base_lod, 0.536053);
                    let d = (s.rg - vec2<f32>(0.5)) * 2.0;
                    bark_grad += (north * d.x + up * (d.y * 0.34)) * bw.x;
                    bark_n += sample_noise_planar_lod(
                        vec2<f32>(b_p.z * inv_nu, b_p.y * inv_nv),
                        tree_base_lod, 0.887525) * bw.x;
                }
                if (bw.z > 0.0) {
                    let s = sample_slope_planar_lod(
                        vec2<f32>(b_p.x * inv_u, b_p.y * inv_v) + vec2<f32>(0.37, 0.19),
                        tree_base_lod, 0.536053);
                    let d = (s.rg - vec2<f32>(0.5)) * 2.0;
                    bark_grad += (east * d.x + up * (d.y * 0.34)) * bw.z;
                    bark_n += sample_noise_planar_lod(
                        vec2<f32>(b_p.x * inv_nu, b_p.y * inv_nv) + vec2<f32>(0.37, 0.19),
                        tree_base_lod, 0.887525) * bw.z;
                }
                if (bw.y > 0.0) {
                    let s = sample_slope_planar_lod(
                        vec2<f32>(b_p.x * inv_u, b_p.z * inv_u) + vec2<f32>(0.13, 0.61),
                        tree_base_lod, 0.536053);
                    let d = (s.rg - vec2<f32>(0.5)) * 2.0;
                    bark_grad += (east * d.x + north * d.y) * (0.65 * bw.y);
                    bark_n += sample_noise_planar_lod(
                        vec2<f32>(b_p.x * inv_nu, b_p.z * inv_nu) + vec2<f32>(0.13, 0.61),
                        tree_base_lod, 0.887525) * bw.y;
                }
                let bark_tan = bark_grad - base_normal * dot(base_normal, bark_grad);
                n = normalize(n - bark_tan * (0.62 * bark_vis));
                let fissure = smoothstep(0.24, 0.78, bark_n.g * 0.70 + bark_n.r * 0.30);
                let plate_val = mix(0.60, 1.18, fissure);
                let plate_tint = mix(vec3<f32>(0.90, 0.86, 0.82), vec3<f32>(1.08, 1.03, 0.96), bark_n.b);
                albedo *= mix(vec3<f32>(1.0), plate_tint * plate_val, bark_vis);
                ao *= mix(1.0, 0.76 + 0.24 * fissure, bark_vis);
            }
        }
    }

    // Unified LookDev lighting, cloud shadows, sun PCF, canopy SSS & winter snow.
    let sun_dir = normalize(g.sun_dir.xyz);
    let moon_dir = normalize(g.moon_dir.xyz);
    let solar_alt = dot(up, sun_dir);
    let horizon = smoothstep(-0.015, 0.025, solar_alt);
    let base_ndl = max(dot(base_normal, sun_dir), 0.0) * horizon;
    let moon_visibility = smoothstep(-0.01, 0.025, dot(up, moon_dir)) * g.moon_dir.w;

    let sun_height = max(solar_alt, 0.0);
    let daylight = smoothstep(0.035, 0.32, sun_height);
    let orbital_sun = mix(vec3<f32>(2.15, 1.02, 0.42), vec3<f32>(2.26, 2.08, 1.72), daylight)
        * mix(0.68, 1.0, smoothstep(0.0, 0.20, sun_height));
    var direct_color = mix(orbital_sun, ld.sun_color_intensity.rgb, material_detail);

    let local_overcast = smoothstep(2.4, 8.5, g.weather5.w) * material_detail;
    let cloud_floor = mix(0.24, 0.35, local_overcast);
    let raw_cloud = cloud_sunlight(in.world_pos, material_detail, 1.0 - local_overcast);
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
    direct_color *= cloud_transmission * cloud_cool_tint;

    let day_fill = smoothstep(-0.10, 0.16, solar_alt);
    let twilight = smoothstep(-0.22, -0.015, solar_alt) * (1.0 - smoothstep(0.06, 0.28, solar_alt));
    let orbital_ambient = mix(vec3<f32>(0.020, 0.028, 0.058), g.ambient.rgb, day_fill)
        + twilight * vec3<f32>(0.022, 0.012, 0.044);
    let sky_up = clamp(dot(n, up) * 0.5 + 0.5, 0.0, 1.0);
    var ambient = mix(
        orbital_ambient,
        mix(ld.hemi_ground.rgb * ld.hemi_ground.w, ld.hemi_sky.rgb, sky_up),
        material_detail,
    ) + vec3<f32>(0.020, 0.032, 0.070) * moon_visibility;

    let key_visibility = sun_visibility(in.world_pos, base_normal, base_ndl, vec2<u32>(in.clip.xy));
    var base_sun: vec3<f32>;
    if (is_foliage || material_id == 14u) {
        let canopy_ndl = max(dot(n, sun_dir), 0.0) * 0.85
            + clamp(dot(n, sun_dir) * 0.5 + 0.5, 0.0, 1.0) * 0.15;
        base_sun = direct_color * (canopy_ndl * horizon) * key_visibility;
        ambient += ld.bounce_color.rgb * 0.65 * (1.0 - sky_up * 0.5) * horizon * material_detail;
    } else {
        base_sun = direct_color * (max(dot(n, sun_dir), 0.0) * horizon) * key_visibility;
        ambient += ld.bounce_color.rgb * 0.50 * (1.0 - sky_up * 0.5) * horizon * material_detail;
    }
    let base_moon = vec3<f32>(0.070, 0.100, 0.180)
        * max(dot(base_normal, moon_dir), 0.0) * moon_visibility;
    // Pre-lighting porous wetness on bark (high porosity) & foliage (moderate porosity).
    let wet = g.weather1.x * material_detail;
    if (wet > 0.001) {
        let tree_porosity = select(0.48, 0.85, material_id == 13u);
        let wet_darken = mix(1.0, 1.0 - 0.40 * tree_porosity, wet);
        let wet_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        albedo = max(mix(vec3<f32>(wet_luma), albedo, 1.0 + 0.20 * tree_porosity * wet), vec3<f32>(0.0)) * wet_darken;
    }
    var lit = albedo * motion_light * ((ambient + base_sun + base_moon) * ao);

    let view = -normalize(in.world_pos);
    if (is_foliage || material_id == 14u) {
        let v_back = max(dot(-view, sun_dir), 0.0);
        let through = pow(v_back, 2.6) * 0.88 + pow(v_back, 1.35) * 0.28;
        let back_wrap = clamp(-0.65 * dot(n, sun_dir) + 0.35, 0.0, 1.0);
        let autumn_hue = smoothstep(0.85, 1.35, albedo.r / max(albedo.g, 0.005));
        var sss_tint = mix(vec3<f32>(1.38, 1.52, 0.38), vec3<f32>(1.78, 1.08, 0.24), autumn_hue);
        sss_tint = mix(sss_tint, vec3<f32>(1.65, 1.18, 1.32), sakura_bloom);
        let leaf_thinness = select(
            0.72,
            (1.0 - foliage_card.b * 0.90) * (0.68 + 0.62 * foliage_card.g),
            is_foliage_card,
        );
        let crown_rim = 0.24 + 0.76 * in.ao;
        let sss_gain = select(0.40, 0.66, is_foliage_card) * mix(1.0, 1.28, sakura_bloom);
        lit += direct_color * (albedo * sss_tint * leaf_thinness * crown_rim * sss_gain)
            * (through + back_wrap * 0.28) * horizon * key_visibility;
    }

    if (wet > 0.001) {
        // Real sky-environment wet sheen via Schlick Fresnel (zero unlit night glow).
        let r_wet = reflect(-view, n);
        let env_wet_raw = sample_reflected_environment(r_wet);
        let env_wet_luma = dot(env_wet_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
        let env_wet = env_wet_raw * min(1.0, 0.80 / (0.24 + env_wet_luma));
        let fw1 = 1.0 - max(dot(n, view), 0.0);
        let fw2 = fw1 * fw1;
        let f_wet = 0.025 + 0.975 * (fw2 * fw2 * fw1);
        let wet_sky_w = smoothstep(-0.14, 0.20, dot(r_wet, up));
        lit += env_wet * (clamp(f_wet * 0.34, 0.0, 0.32) * wet * wet_sky_w * ao);
    }

    if (g.weather1.y > 0.001 && material_detail > 0.001) {
        let snow_up = select(dot(base_normal, up), dot(n, up), is_foliage);
        let snow_slope = select(
            smoothstep(0.32, 0.76, snow_up) * 0.45,
            smoothstep(0.62, 0.90, snow_up) * 0.30,
            is_foliage,
        );
        let raw_budget = g.weather1.y * material_detail;
        let runtime_snow = smoothstep(0.18, 0.72, raw_budget) * snow_slope;
        if (runtime_snow > 0.001) {
            let snow_lit = (vec3<f32>(0.92, 0.91, 0.89) * (base_sun * 0.88)
                + vec3<f32>(0.76, 0.84, 0.96) * ambient
                + vec3<f32>(0.78, 0.83, 0.89) * base_moon) * mix(0.76, 1.0, ao);
            lit = mix(lit, snow_lit, runtime_snow);
        }
    }

    if (g.weather2.w > 0.002) {
        let strike_lat = g.weather4.z;
        let strike_lon = g.weather4.w;
        let strike_cos = cos(strike_lat);
        let strike_dir = vec3<f32>(strike_cos * cos(strike_lon), strike_cos * sin(strike_lon), sin(strike_lat));
        let strike_src = g.planet_center.xyz + strike_dir * (g.planet_center.w + mix(g.weather3.x, g.weather3.y, 0.42));
        let to_src = strike_src - in.world_pos;
        let src_dist = length(to_src);
        let facing = max(dot(n, to_src / max(src_dist, 1.0)), 0.0);
        lit += albedo * vec3<f32>(0.46, 0.57, 0.88) * ((0.10 + facing * 0.52) * exp(-src_dist / 24000.0) * g.weather2.w);
    }

    return vec4<f32>(lit * in.aerial_trans + in.aerial_inscatter, 1.0);
}

// Camera-local ENU frame and 128x64 warped-elevation hemisphere mapping shared
// by sky environment generation and water/glass reflection sampling.
fn sky_environment_frame() -> mat3x3<f32> {
    let up = normalize(-g.planet_center.xyz);
    var east = vec3<f32>(-up.y, up.x, 0.0);
    if dot(east, east) < 0.000000000001 {
        east = vec3<f32>(0.0, 1.0, 0.0);
    }
    east = normalize(east);
    return mat3x3<f32>(east, cross(up, east), up);
}

// Maps an upper-hemisphere ENU unit direction into 128x64 UV space.
// U wraps cleanly around 360 deg azimuth; V uses sqrt(z) to allocate 4x denser
// texels near the grazing horizon where Fresnel reflection rays concentrate.
fn sky_environment_encode(direction: vec3<f32>) -> vec2<f32> {
    let z = clamp(direction.z, 0.0, 1.0);
    let u = fract(atan2(direction.y, direction.x) * 0.15915494309 + 0.5);
    let v = (sqrt(z) * 63.0 + 0.5) * (1.0 / 64.0);
    return vec2<f32>(u, v);
}

// Inverse of `sky_environment_encode` for texel coordinates in 0..128 x 0..64.
fn sky_environment_decode(texel: vec2<u32>) -> vec3<f32> {
    let u = (f32(texel.x) + 0.5) * (1.0 / 128.0);
    let v = clamp(f32(texel.y) * (1.0 / 63.0), 0.0, 1.0);
    let az = (u - 0.5) * 6.28318530718;
    let z = v * v;
    let h = sqrt(max(1.0 - z * z, 0.0));
    return vec3<f32>(cos(az) * h, sin(az) * h, z);
}

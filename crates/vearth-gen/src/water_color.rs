use crate::{lerp3, palette, smoothstep01};

pub(crate) fn variation(lat: f64, lon: f64, sample_pitch_m: f32) -> [f32; 2] {
    // Suppress unresolved fields before mesh sampling, including orbital LODs.
    let detail = 1.0 - smoothstep01((sample_pitch_m - 48.0) / 464.0);
    if detail == 0.0 {
        return [0.0; 2];
    }
    crate::art_direction::landscape_variation(lat.to_degrees(), lon.to_degrees())
        .map(|value| value * detail)
}

fn linear(rgb: palette::Rgb) -> palette::Rgb {
    rgb.map(|channel| {
        let value = channel / 255.0;
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    })
}

fn srgb(rgb: palette::Rgb) -> [u8; 3] {
    rgb.map(|value| {
        let value = if value <= 0.003_130_8 {
            value * 12.92
        } else {
            1.055 * value.powf(1.0 / 2.4) - 0.055
        };
        (value.clamp(0.0, 1.0) * 255.0).round() as u8
    })
}

pub(crate) fn blend_tints(a: [u8; 3], b: [u8; 3], weight: f32) -> [u8; 3] {
    if weight >= 1.0 {
        b
    } else {
        srgb(lerp3(
            linear(a.map(f32::from)),
            linear(b.map(f32::from)),
            weight,
        ))
    }
}

/// Log-encodes optical water depth in metres into `0..=254`.
/// Value `255` is reserved for legacy cached chunks (decoded as `40.0 m`).
pub fn encode_optical_depth_u8(depth_m: f32) -> u8 {
    let normalized = ((1.0 + depth_m.max(0.0) * 10.0).ln() / 5001.0_f32.ln()).clamp(0.0, 1.0);
    (normalized * 254.0).round() as u8
}

#[cfg(test)]
fn decode_optical_depth_m(encoded: u8) -> f32 {
    if encoded == u8::MAX {
        return 40.0;
    }
    let t = f32::from(encoded) / 254.0;
    ((t * 5001.0_f32.ln()).exp() - 1.0) * 0.1
}

/// Pure optically thick subsurface water-body scattering colour for catalogued
/// inland lakes. Per-pixel Beer-Lambert transmission and refracted seabed
/// blending run in the dedicated GPU water pass rather than being baked into
/// opaque vertex tints.
pub(crate) fn inland_column_color(
    _depth_m: f32,
    _bottom: palette::Rgb,
    body: palette::Rgb,
    _extinction: palette::Rgb,
) -> [u8; 3] {
    srgb(linear(body))
}

/// Pure optically thick subsurface water-body scattering colour (`body_srgb`).
/// Tropical clear coral shelves glow turquoise-cyan in shallows, transitioning
/// smoothly through tropical azure (~18 m) to deep sapphire offshore and abyssal
/// `DEEP`; temperate waters retain restrained coastal backscatter before deepening.
pub(crate) fn column_color(
    depth_m: f32,
    _bottom: palette::Rgb,
    body: palette::Rgb,
    extinction: palette::Rgb,
    _variation: [f32; 2],
    clear: f32,
) -> [u8; 3] {
    let depth = depth_m.max(0.0);
    let tropical_clear =
        smoothstep01((0.065 - extinction[2]) / 0.020) * smoothstep01((clear - 0.55) / 0.35);
    let coastal_scatter = 1.0 + 0.45 * (-depth / 8.0).exp();
    let temperate_coastal = linear(body).map(|channel| (channel * coastal_scatter).min(1.0));
    let coastal = if tropical_clear > 0.001 {
        let shallow_turquoise = linear([24.0, 192.0, 206.0]);
        let tropical_azure = linear([14.0, 118.0, 178.0]);
        let offshore_sapphire = linear([8.0, 42.0, 92.0]);
        let to_azure = smoothstep01((depth - 2.0) / 16.0);
        let to_sapphire = smoothstep01((depth - 16.0) / 34.0);
        let lagoon = lerp3(
            lerp3(shallow_turquoise, tropical_azure, to_azure),
            offshore_sapphire,
            to_sapphire,
        );
        lerp3(temperate_coastal, lagoon, tropical_clear)
    } else {
        temperate_coastal
    };
    let shelf = smoothstep01((depth - 45.0) / 180.0);
    let abyss = smoothstep01((depth - 225.0) / 3_775.0);
    srgb(lerp3(
        coastal,
        linear(palette::water::DEEP),
        0.65 * shelf + 0.35 * abyss,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear_water(depth: f32, field: [f32; 2]) -> [u8; 3] {
        column_color(
            depth,
            palette::water::LAGOON,
            palette::water::TROPICAL_MID,
            [0.36, 0.075, 0.043],
            field,
            1.0,
        )
    }

    #[test]
    fn body_color_has_no_dark_shore_ring_and_deepens_to_abyss() {
        let bed = [208.0, 226.0, 204.0];
        let body = palette::water::MID;
        let shallow = column_color(0.0, bed, body, [0.40, 0.12, 0.075], [0.0; 2], 1.0);
        let mid = column_color(16.0, bed, body, [0.40, 0.12, 0.075], [0.0; 2], 1.0);
        // Pure subsurface body tint: shallow water is never darkened by an
        // opaque shore-contact ring, nor replaced by baked pale seabed sand.
        assert!(
            shallow[2] >= body[2] as u8 && shallow[2] < 100,
            "{shallow:?}"
        );
        assert!(shallow[2] > mid[2], "{shallow:?} vs {mid:?}");
        for depth in [4_000.0, 11_000.0] {
            for field in [[-1.0; 2], [0.0; 2], [1.0; 2]] {
                assert_eq!(
                    clear_water(depth, field),
                    palette::water::DEEP.map(|v| v as u8)
                );
            }
        }
        assert_eq!(clear_water(-1.0, [-1.0; 2]), clear_water(0.0, [-1.0; 2]));
    }

    #[test]
    fn tropical_coral_lagoon_transitions_turquoise_azure_sapphire_deep() {
        let shallow = clear_water(2.0, [0.0; 2]);
        let azure = clear_water(18.0, [0.0; 2]);
        let sapphire = clear_water(50.0, [0.0; 2]);
        let abyss = clear_water(4_000.0, [0.0; 2]);
        assert_eq!(shallow, [24, 192, 206]);
        assert!(
            azure[1] >= 108 && azure[1] <= 128 && azure[2] >= 166 && azure[2] <= 186,
            "18 m tropical azure: {azure:?}"
        );
        assert!(
            sapphire[2] > sapphire[1] && sapphire[2] >= 75 && sapphire[2] <= 100,
            "50 m offshore sapphire: {sapphire:?}"
        );
        assert_eq!(abyss, palette::water::DEEP.map(|v| v as u8));
    }

    #[test]
    fn inland_body_color_returns_pure_body_without_contact_ring() {
        let body = [192.0, 71.0, 104.0];
        let bed = [235.0, 172.0, 166.0];
        let at_shore = inland_column_color(0.0, bed, body, [0.28, 0.42, 0.32]);
        let at_depth = inland_column_color(40.0, bed, body, [0.28, 0.42, 0.32]);
        assert_eq!(at_shore, [192, 71, 104]);
        assert_eq!(at_depth, [192, 71, 104]);
    }

    #[test]
    fn optical_depth_log_encoding_preserves_shore_precision_and_legacy_sentinel() {
        assert_eq!(encode_optical_depth_u8(-2.0), 0);
        assert_eq!(encode_optical_depth_u8(0.0), 0);
        assert_eq!(encode_optical_depth_u8(500.0), 254);
        assert_eq!(encode_optical_depth_u8(4_000.0), 254);
        assert!((decode_optical_depth_m(255) - 40.0).abs() < 1e-6);
        let mut prev = 0_u8;
        for depth in [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 10.0, 40.0, 150.0, 500.0] {
            let enc = encode_optical_depth_u8(depth);
            assert!(enc >= prev && enc <= 254);
            prev = enc;
            let dec = decode_optical_depth_m(enc);
            assert!(
                (dec - depth).abs() <= depth * 0.06 + 0.015,
                "depth={depth} enc={enc} dec={dec}"
            );
        }
    }

    #[test]
    fn geographic_fields_are_continuous_at_the_dateline_and_filter_at_orbit() {
        for lat in [-1.4, 0.0, 1.4] {
            let a = variation(lat, std::f64::consts::PI, 1.0);
            let b = variation(lat, -std::f64::consts::PI, 1.0);
            for channel in 0..2 {
                assert!((a[channel] - b[channel]).abs() < 1e-5);
            }
            assert_eq!(variation(lat, 0.2, 512.0), [0.0; 2]);
            assert_eq!(variation(lat, 0.2, 10_000.0), [0.0; 2]);
            let near = variation(lat, 0.2, 1.0);
            let neighbor = variation(lat + 1e-8, 0.2, 1.0);
            for channel in 0..2 {
                assert!((near[channel] - neighbor[channel]).abs() < 0.002);
            }
            assert_eq!(near, variation(lat, 0.2, 48.0));
        }
    }
}

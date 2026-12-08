//! Self-gating dominant flat water-plane selection and exact WGS84 Householder
//! mirrored virtual camera math for planar water reflections.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Mat4};

/// Planar reflection pass is gated off above this observer altitude (metres),
/// where curved horizons and aerial haze make Hi-Z SSR + sky environment exact.
pub const PLANAR_MAX_OBSERVER_ALT_M: f64 = 4000.0;
/// Minimum estimated screen-space coverage before spending a planar pass.
pub const PLANAR_MIN_SCREEN_COVERAGE: f32 = 0.015;
/// GPU visible-water screen fraction required to turn planar reflections ON.
pub const PLANAR_FEEDBACK_ENABLE_FRACTION: f32 = 0.012;
/// GPU visible-water screen fraction required to keep planar reflections ON
/// once active (hysteresis band prevents single-frame flicker).
pub const PLANAR_FEEDBACK_KEEP_FRACTION: f32 = 0.006;
/// Floor on `|dot(view_dir, water_normal)|` when foreshortening water chunk
/// screen coverage at grazing angles.
pub const FORESHORTEN_MIN_COS: f64 = 0.08;
/// Vertical clustering tolerance (metres) when merging water chunks on the
/// same flat lake/fjord/ocean datum.
const PLANE_CLUSTER_TOLERANCE_M: f64 = 2.0;

/// 128-byte uniform payload consumed by `water_surface.wgsl` at `@group(2) @binding(0)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct WaterFrameUniform {
    /// Mirrored virtual camera view-projection matrix transforming
    /// main-camera-relative ECEF coordinates into `planar_refl_tex` clip space.
    pub planar_view_proj: [[f32; 4]; 4],
    /// `xyz` = camera-relative point `P_w` on the reflected water plane,
    /// `w` = `1.0` if planar reflection is enabled, `0.0` otherwise.
    pub plane_origin_enabled: [f32; 4],
    /// `xyz` = unit outward plane normal `U_w`,
    /// `w` = planar valley base offset in metres.
    pub plane_normal_pad: [f32; 4],
    /// `[full_w, full_h, inv_full_w, inv_full_h]`
    pub screen_params: [f32; 4],
    /// `[hiz_w, hiz_h, hiz_mip_count, proj_scale_y]`
    pub hiz_params: [f32; 4],
}

impl WaterFrameUniform {
    pub fn disabled(
        full_w: u32,
        full_h: u32,
        hiz_w: u32,
        hiz_h: u32,
        hiz_mip_count: u32,
        proj_scale_y: f32,
    ) -> Self {
        let fw = full_w.max(1) as f32;
        let fh = full_h.max(1) as f32;
        Self {
            planar_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            plane_origin_enabled: [0.0; 4],
            plane_normal_pad: [0.0, 0.0, 1.0, 0.0],
            screen_params: [fw, fh, 1.0 / fw, 1.0 / fh],
            hiz_params: [
                hiz_w.max(1) as f32,
                hiz_h.max(1) as f32,
                hiz_mip_count.max(1) as f32,
                proj_scale_y,
            ],
        }
    }
}

/// Candidate flat water surface observed in the current view frustum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarWaterCandidate {
    pub origin_ecef: DVec3,
    pub normal_ecef: DVec3,
    pub altitude_m: f64,
    pub weight: f64,
}

/// Self-gates the planar reflection pass by observer altitude and estimated
/// visible water screen coverage.
pub fn should_enable_planar(observer_alt_m: f64, screen_coverage_est: f32) -> bool {
    observer_alt_m.is_finite()
        && observer_alt_m < PLANAR_MAX_OBSERVER_ALT_M
        && screen_coverage_est.is_finite()
        && screen_coverage_est >= PLANAR_MIN_SCREEN_COVERAGE
}

/// Estimates foreshortened screen-space coverage of a flat water chunk using
/// `|dot(view_dir, normal)|` clamped to `[FORESHORTEN_MIN_COS, 1.0]` so grazing
/// distant rivers do not trigger false planar passes before GPU feedback arrives.
pub fn foreshortened_water_coverage(
    water_area_m2: f32,
    dist_m: f64,
    view_dir_dot_normal: f64,
    screen_area_denom: f64,
) -> f32 {
    if !water_area_m2.is_finite()
        || water_area_m2 <= 0.0
        || !dist_m.is_finite()
        || !view_dir_dot_normal.is_finite()
        || !screen_area_denom.is_finite()
        || screen_area_denom <= 0.0
    {
        return 0.0;
    }
    let d = dist_m.max(1.0);
    let cos_theta = view_dir_dot_normal.abs().clamp(FORESHORTEN_MIN_COS, 1.0);
    ((f64::from(water_area_m2) * cos_theta) / (d * d * screen_area_denom)).clamp(0.0, 1.0) as f32
}

/// Self-gates planar reflections using post-occlusion GPU visible-water
/// feedback when available, with hysteresis between
/// [`PLANAR_FEEDBACK_ENABLE_FRACTION`] (`0.035`) and
/// [`PLANAR_FEEDBACK_KEEP_FRACTION`] (`0.020`).
///
/// Falls back to [`should_enable_planar`] before the first GPU readback arrives
/// (`observed_water_fraction == None`).
pub fn should_enable_planar_with_hysteresis(
    camera_altitude_m: f64,
    water_screen_coverage_est: f32,
    observed_water_fraction: Option<f32>,
    previously_enabled: bool,
) -> bool {
    if !camera_altitude_m.is_finite() || camera_altitude_m >= PLANAR_MAX_OBSERVER_ALT_M {
        return false;
    }
    match observed_water_fraction {
        Some(frac) => {
            if !frac.is_finite() {
                return false;
            }
            let threshold = if previously_enabled {
                PLANAR_FEEDBACK_KEEP_FRACTION
            } else {
                PLANAR_FEEDBACK_ENABLE_FRACTION
            };
            frac >= threshold
        }
        None => should_enable_planar(camera_altitude_m, water_screen_coverage_est),
    }
}

/// Self-gates planar reflections using post-occlusion GPU visible-water
/// feedback when available (`>= 0.035`), falling back to
/// [`should_enable_planar`] before GPU feedback arrives.
///
/// For stateful hysteresis across frames (`0.035` enable / `0.020` keep), use
/// [`PlanarFeedbackGate`] or [`should_enable_planar_with_hysteresis`].
pub fn should_enable_planar_with_feedback(
    camera_altitude_m: f64,
    water_screen_coverage_est: f32,
    observed_water_fraction: Option<f32>,
) -> bool {
    should_enable_planar_with_hysteresis(
        camera_altitude_m,
        water_screen_coverage_est,
        observed_water_fraction,
        false,
    )
}

/// Stateful hysteresis gate for planar water reflections driven by GPU
/// post-occlusion visible-water feedback (`enable >= 0.035`, `keep >= 0.020`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanarFeedbackGate {
    active: bool,
}

impl PlanarFeedbackGate {
    pub const fn new() -> Self {
        Self { active: false }
    }

    pub const fn is_active(&self) -> bool {
        self.active
    }

    pub fn reset(&mut self) {
        self.active = false;
    }

    pub fn evaluate(
        &mut self,
        camera_altitude_m: f64,
        water_screen_coverage_est: f32,
        observed_water_fraction: Option<f32>,
    ) -> bool {
        self.active = should_enable_planar_with_hysteresis(
            camera_altitude_m,
            water_screen_coverage_est,
            observed_water_fraction,
            self.active,
        );
        self.active
    }
}

/// Exact Householder reflection of camera position, forward, and up across the
/// local water tangent plane `(plane_origin_ecef, plane_normal_ecef)`.
///
/// Reflecting both `cam_forward` and `cam_up` produces an orthonormal right-
/// handed camera basis (`det(view) = +1`, preserving standard triangle winding)
/// whose projection maps every point on the reflected ray from `cam_ecef`
/// through a plane point `W` to the exact same clip pixel as `W`.
pub fn compute_planar_reflection_camera(
    cam_ecef: DVec3,
    cam_forward: DVec3,
    cam_up: DVec3,
    plane_origin_ecef: DVec3,
    plane_normal_ecef: DVec3,
) -> (DVec3, DVec3, DVec3) {
    let n = plane_normal_ecef.normalize_or_zero();
    if n.length_squared() < 0.5 {
        return (cam_ecef, cam_forward.normalize(), cam_up.normalize());
    }
    let signed_dist = (cam_ecef - plane_origin_ecef).dot(n);
    let refl_pos = cam_ecef - 2.0 * signed_dist * n;
    let refl_forward = (cam_forward - 2.0 * cam_forward.dot(n) * n).normalize();
    let refl_up = (cam_up - 2.0 * cam_up.dot(n) * n).normalize();
    (refl_pos, refl_forward, refl_up)
}

/// Builds the main-camera-relative `planar_view_proj` matrix from a mirrored
/// virtual camera pose and the renderer's exact projection matrix `proj`.
pub fn compute_planar_view_proj(
    cam_ecef: DVec3,
    refl_pos_ecef: DVec3,
    refl_forward: DVec3,
    refl_up: DVec3,
    proj: DMat4,
) -> [[f32; 4]; 4] {
    let refl_eye_rel = refl_pos_ecef - cam_ecef;
    let view = glam::dcamera::rh::view::look_to_mat4(refl_eye_rel, refl_forward, refl_up);
    (proj * view).as_mat4().to_cols_array_2d()
}

/// Selects the highest-weight flat water plane strictly below the observer,
/// merging coplanar chunks within `PLANE_CLUSTER_TOLERANCE_M` vertically
/// using O(M) 2-metre altitude bucketing.
pub fn select_dominant_water_plane(
    candidates: &[PlanarWaterCandidate],
    cam_ecef: DVec3,
) -> Option<PlanarWaterCandidate> {
    #[derive(Clone, Copy)]
    struct AltitudeBucket {
        weight: f64,
        origin_sum: DVec3,
        normal_sum: DVec3,
        alt_sum: f64,
    }

    let mut buckets: HashMap<i64, AltitudeBucket> =
        HashMap::with_capacity(candidates.len().min(64));
    for &c in candidates {
        if !c.weight.is_finite()
            || c.weight <= 0.0
            || !c.altitude_m.is_finite()
            || c.altitude_m.abs() > 1.0e9
            || !c.origin_ecef.is_finite()
            || !c.normal_ecef.is_finite()
        {
            continue;
        }
        let n = c.normal_ecef.normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        // Camera must be strictly above the water plane.
        if (cam_ecef - c.origin_ecef).dot(n) <= 0.25 {
            continue;
        }
        let bin = (c.altitude_m / PLANE_CLUSTER_TOLERANCE_M).floor() as i64;
        buckets
            .entry(bin)
            .and_modify(|b| {
                b.weight += c.weight;
                b.origin_sum += c.origin_ecef * c.weight;
                b.normal_sum += n * c.weight;
                b.alt_sum += c.altitude_m * c.weight;
            })
            .or_insert(AltitudeBucket {
                weight: c.weight,
                origin_sum: c.origin_ecef * c.weight,
                normal_sum: n * c.weight,
                alt_sum: c.altitude_m * c.weight,
            });
    }
    if buckets.is_empty() {
        return None;
    }

    let mut best: Option<(i64, AltitudeBucket)> = None;
    for (&bin, &anchor) in &buckets {
        let anchor_alt = anchor.alt_sum / anchor.weight;
        let anchor_normal = anchor.normal_sum.normalize_or_zero();
        if anchor_normal.length_squared() < 0.5 {
            continue;
        }
        let mut combined = anchor;
        for neighbor_bin in [bin - 1, bin + 1] {
            if let Some(&other) = buckets.get(&neighbor_bin) {
                let other_alt = other.alt_sum / other.weight;
                let other_normal = other.normal_sum.normalize_or_zero();
                if (other_alt - anchor_alt).abs() <= PLANE_CLUSTER_TOLERANCE_M
                    && other_normal.dot(anchor_normal) > 0.995
                {
                    combined.weight += other.weight;
                    combined.origin_sum += other.origin_sum;
                    combined.normal_sum += other.normal_sum;
                    combined.alt_sum += other.alt_sum;
                }
            }
        }
        let is_better = match best {
            None => true,
            Some((best_bin, best_bucket)) => {
                combined.weight > best_bucket.weight
                    || (combined.weight == best_bucket.weight && bin < best_bin)
            }
        };
        if is_better {
            best = Some((bin, combined));
        }
    }

    let (_, winner) = best?;
    let raw_origin = winner.origin_sum / winner.weight;
    let avg_alt = winner.alt_sum / winner.weight;
    // Re-project ECEF chord midpoints back onto the WGS84 ellipsoid at
    // `avg_alt` so Earth curvature never sags the reflection plane below
    // the water datum and exposes submerged terrain chunk skirts.
    let (origin_ecef, normal_ecef) = if raw_origin.length_squared() > 1.0e12 {
        let n = vearth_core::ellipsoid::geodetic_normal(raw_origin);
        let surface_pt = vearth_core::ellipsoid::surface_point_along(raw_origin);
        (surface_pt + n * avg_alt, n)
    } else {
        (raw_origin, winner.normal_sum.normalize())
    };
    Some(PlanarWaterCandidate {
        origin_ecef,
        normal_ecef,
        altitude_m: avg_alt,
        weight: winner.weight,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_frame_uniform_is_128_byte_aligned() {
        assert_eq!(std::mem::size_of::<WaterFrameUniform>(), 128);
        let disabled = WaterFrameUniform::disabled(1920, 1080, 960, 540, 7, 1.732);
        assert_eq!(disabled.plane_origin_enabled[3], 0.0);
        assert!((disabled.screen_params[2] - 1.0 / 1920.0).abs() < 1e-7);
    }

    #[test]
    fn householder_planar_reflection_is_exact_involution_and_collinear() {
        // Arbitrary tilted tangent plane on the WGS84 ellipsoid.
        let plane_normal = DVec3::new(0.32, -0.61, 0.72).normalize();
        let plane_origin = plane_normal * 6_371_000.0;
        let east = plane_normal.cross(DVec3::Z).normalize();
        let north = plane_normal.cross(east).normalize();

        let cam_pos = plane_origin + plane_normal * 85.0 + east * 12.0;
        let cam_fwd = (north * 0.9 - plane_normal * 0.435_889_894).normalize();
        let cam_right = cam_fwd.cross(plane_normal).normalize();
        let cam_up = cam_right.cross(cam_fwd).normalize();

        let (r_pos, r_fwd, r_up) =
            compute_planar_reflection_camera(cam_pos, cam_fwd, cam_up, plane_origin, plane_normal);

        // Signed distance to the water plane flips exact sign; midpoint lies on the plane.
        let d_orig = (cam_pos - plane_origin).dot(plane_normal);
        let d_refl = (r_pos - plane_origin).dot(plane_normal);
        assert!((d_orig + d_refl).abs() < 1e-9);
        assert!(((0.5 * (cam_pos + r_pos) - plane_origin).dot(plane_normal)).abs() < 1e-9);

        // Reflected camera basis stays unit-length and mutually orthogonal.
        assert!((r_fwd.length() - 1.0).abs() < 1e-12);
        assert!((r_up.length() - 1.0).abs() < 1e-12);
        assert!(r_fwd.dot(r_up).abs() < 1e-12);

        // Applying reflection twice recovers the original camera identically.
        let (pos2, fwd2, up2) =
            compute_planar_reflection_camera(r_pos, r_fwd, r_up, plane_origin, plane_normal);
        assert!((pos2 - cam_pos).length() < 1e-9);
        assert!((fwd2 - cam_fwd).length() < 1e-12);
        assert!((up2 - cam_up).length() < 1e-12);

        // Any point Q on the reflected ray from cam_pos through a water point W
        // is strictly collinear with (W - r_pos), so planar_view_proj maps W
        // and Q to the exact same NDC pixel.
        let w_point = plane_origin + north * 240.0 + east * 45.0;
        let incident = (w_point - cam_pos).normalize();
        let reflected = incident - 2.0 * incident.dot(plane_normal) * plane_normal;
        let q_mountain = w_point + reflected * 600.0;
        let dir_w = (w_point - r_pos).normalize();
        let dir_q = (q_mountain - r_pos).normalize();
        assert!(dir_w.cross(dir_q).length() < 1e-12);
    }

    #[test]
    fn planar_gating_respects_altitude_and_coverage_bounds() {
        assert!(should_enable_planar(0.0, 0.25));
        assert!(should_enable_planar(500.0, 0.02));
        assert!(should_enable_planar(3999.9, 0.015));
        assert!(should_enable_planar(-400.0, 0.20)); // Dead Sea below ellipsoid
        assert!(!should_enable_planar(4000.0, 0.50));
        assert!(!should_enable_planar(12_000.0, 0.80));
        assert!(!should_enable_planar(100.0, 0.014));
        assert!(!should_enable_planar(100.0, 0.005));
        assert!(!should_enable_planar(f64::NAN, 0.5));
        assert!(!should_enable_planar(100.0, f32::NAN));
    }

    #[test]
    fn dominant_water_plane_merges_coplanar_chunks_and_rejects_above_camera() {
        let up = DVec3::Z;
        let cam = up * 100.0;
        let candidates = [
            PlanarWaterCandidate {
                origin_ecef: up * 0.0,
                normal_ecef: up,
                altitude_m: 0.0,
                weight: 40.0,
            },
            PlanarWaterCandidate {
                origin_ecef: up * 0.5,
                normal_ecef: up,
                altitude_m: 0.5,
                weight: 35.0,
            },
            PlanarWaterCandidate {
                origin_ecef: up * 60.0,
                normal_ecef: up,
                altitude_m: 60.0,
                weight: 50.0,
            },
            PlanarWaterCandidate {
                origin_ecef: up * 150.0, // above camera: invalid
                normal_ecef: up,
                altitude_m: 150.0,
                weight: 500.0,
            },
        ];
        let best = select_dominant_water_plane(&candidates, cam).unwrap();
        assert!((best.weight - 75.0).abs() < 1e-6);
        assert!((best.altitude_m - (0.5 * 35.0 / 75.0)).abs() < 1e-6);
    }

    #[test]
    fn dominant_water_plane_merges_across_bucket_boundary_without_overmerging() {
        let up = DVec3::Z;
        let cam = up * 100.0;
        let candidates = [
            PlanarWaterCandidate {
                origin_ecef: up * -0.2,
                normal_ecef: up,
                altitude_m: -0.2, // bin -1
                weight: 30.0,
            },
            PlanarWaterCandidate {
                origin_ecef: up * 0.3,
                normal_ecef: up,
                altitude_m: 0.3, // bin 0 (within 2 m of -0.2)
                weight: 45.0,
            },
            PlanarWaterCandidate {
                origin_ecef: up * 3.5,
                normal_ecef: up,
                altitude_m: 3.5, // bin 1 (> 2 m above 0.3)
                weight: 50.0,
            },
        ];
        let best = select_dominant_water_plane(&candidates, cam).unwrap();
        assert!((best.weight - 75.0).abs() < 1e-6);
        assert!((best.altitude_m - ((-0.2 * 30.0 + 0.3 * 45.0) / 75.0)).abs() < 1e-6);
    }

    #[test]
    fn wgs84_dominant_water_plane_eliminates_chord_sag() {
        // Two Sydney Harbour ocean chunks separated by ~3.5 km along sea level.
        // Naive ECEF averaging sags ~0.24 m below the ellipsoid, exposing
        // -0.05 m submerged ocean chunk skirts in the planar reflection pass.
        let lat0 = (-33.8568_f64).to_radians();
        let lon0 = 151.2000_f64.to_radians();
        let lat1 = (-33.8568_f64).to_radians();
        let lon1 = 151.2380_f64.to_radians();
        let p0 = vearth_core::ellipsoid::geodetic_to_ecef(lat0, lon0, 0.0);
        let p1 = vearth_core::ellipsoid::geodetic_to_ecef(lat1, lon1, 0.0);
        let n0 = vearth_core::ellipsoid::geodetic_normal(p0);
        let n1 = vearth_core::ellipsoid::geodetic_normal(p1);
        let cam = vearth_core::ellipsoid::geodetic_to_ecef(
            (-33.8568_f64).to_radians(),
            151.2190_f64.to_radians(),
            80.0,
        );
        let candidates = [
            PlanarWaterCandidate {
                origin_ecef: p0,
                normal_ecef: n0,
                altitude_m: 0.0,
                weight: 10.0,
            },
            PlanarWaterCandidate {
                origin_ecef: p1,
                normal_ecef: n1,
                altitude_m: 0.0,
                weight: 10.0,
            },
        ];
        let best = select_dominant_water_plane(&candidates, cam).unwrap();
        let surf = vearth_core::ellipsoid::surface_point_along(best.origin_ecef);
        let actual_alt_m = (best.origin_ecef - surf).dot(best.normal_ecef);
        assert!(
            actual_alt_m.abs() < 1e-4,
            "dominant plane sagged to {actual_alt_m} m instead of 0.0 m"
        );
    }

    #[test]
    fn foreshortened_water_coverage_attenuates_grazing_rivers_and_handles_edge_inputs() {
        let denom = 1.5;
        let overhead = foreshortened_water_coverage(100_000.0, 1_000.0, 1.0, denom);
        let grazing = foreshortened_water_coverage(100_000.0, 1_000.0, 0.02, denom);
        let oblique = foreshortened_water_coverage(100_000.0, 1_000.0, -0.5, denom);
        assert!((overhead - (100_000.0 / 1_500_000.0) as f32).abs() < 1e-6);
        // Grazing angle clamps to FORESHORTEN_MIN_COS (0.08), suppressing distant rivers
        // below the planar threshold on frame 0.
        assert!((grazing - overhead * FORESHORTEN_MIN_COS as f32).abs() < 1e-6);
        assert!(grazing < PLANAR_MIN_SCREEN_COVERAGE);
        assert!((oblique - overhead * 0.5).abs() < 1e-6);

        assert_eq!(foreshortened_water_coverage(0.0, 100.0, 1.0, denom), 0.0);
        assert_eq!(foreshortened_water_coverage(-10.0, 100.0, 1.0, denom), 0.0);
        assert_eq!(
            foreshortened_water_coverage(f32::NAN, 100.0, 1.0, denom),
            0.0
        );
        assert_eq!(
            foreshortened_water_coverage(100.0, f64::NAN, 1.0, denom),
            0.0
        );
        assert_eq!(foreshortened_water_coverage(100.0, 10.0, 1.0, 0.0), 0.0);
        assert_eq!(foreshortened_water_coverage(1e12, 1.0, 1.0, denom), 1.0);
    }

    #[test]
    fn occluded_river_feedback_gates_planar_off_and_preserves_coastal_hysteresis() {
        // Midtown Manhattan: skyscrapers occlude the Hudson/East River even
        // though frustum water coverage estimate is high (0.28).
        assert!(!should_enable_planar_with_feedback(
            180.0,
            0.28,
            Some(0.004)
        ));
        assert!(!should_enable_planar_with_hysteresis(
            180.0,
            0.28,
            Some(0.005),
            true
        ));

        // Coastal harbor (Sydney / Santorini / Tokyo Bay) stays enabled.
        assert!(should_enable_planar_with_feedback(120.0, 0.02, Some(0.18)));

        // Frame 0 (no GPU readback yet) falls back to CPU coverage estimate.
        assert!(should_enable_planar_with_feedback(120.0, 0.03, None));
        assert!(!should_enable_planar_with_feedback(120.0, 0.01, None));

        // Altitude cap always wins even with large observed water fraction.
        assert!(!should_enable_planar_with_hysteresis(
            PLANAR_MAX_OBSERVER_ALT_M,
            0.80,
            Some(0.80),
            true
        ));
        assert!(!should_enable_planar_with_feedback(
            120.0,
            0.50,
            Some(f32::NAN)
        ));

        // Stateful hysteresis band [0.006, 0.012).
        let mut gate = PlanarFeedbackGate::new();
        assert!(!gate.is_active());
        assert!(!gate.evaluate(120.0, 0.30, Some(0.010))); // below 0.012 enable
        assert!(gate.evaluate(120.0, 0.30, Some(0.013))); // crosses 0.012 -> ON
        assert!(gate.evaluate(120.0, 0.30, Some(0.008))); // stays ON down to 0.006
        assert!(gate.evaluate(120.0, 0.30, Some(0.006))); // boundary inclusive -> ON
        assert!(!gate.evaluate(120.0, 0.30, Some(0.005))); // drops below 0.006 -> OFF
        assert!(!gate.evaluate(120.0, 0.30, Some(0.011))); // stays OFF until >= 0.012
        gate.reset();
        assert!(!gate.is_active());
    }
}

//! Procedural 2048x1024 (4x2 grid of 512x512 cells) coverage-preserving foliage
//! sprig atlas for alpha-tested tree leaf cards, pine needle tufts, conifer
//! bough sprays, and tapered spruce apex leaders.
//!
//! Channel layout:
//! - `R`: leaf luminance (depth-sorted dark interior `0.26` -> bright sunlit tips `0.94` + midribs)
//! - `G`: warm/sunlit tip factor (blends `FoliagePalette::col_a` shadow core and `col_b` sunlit tips)
//! - `B`: woody twig/stem mask (`1.0` twig, `0.0` leaf)
//! - `A`: alpha coverage, rescaled per cell per mip level via binary search so
//!   alpha-tested trees preserve silhouette coverage across distance.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub const WIDTH: usize = 2048;
pub const HEIGHT: usize = 1024;
pub const CELL: usize = 512;
pub const COLS: usize = 4;
pub const ROWS: usize = 2;
pub const MIPS: usize = 9; // 2048x1024 down to 8x4
pub const CHANNELS: usize = 4;

const CELL_PAD: i32 = 10;
const ALPHA_CUTOFF: f32 = 0.45;

#[derive(Clone, Copy)]
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(seed ^ 0x9e37_79b9)
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

struct CellCanvas {
    data: Vec<[f32; 4]>,
}

impl CellCanvas {
    fn new() -> Self {
        Self {
            data: vec![[0.0; 4]; CELL * CELL],
        }
    }

    fn blend_pixel(&mut self, x: i32, y: i32, rgb: [f32; 3], alpha: f32) {
        // Inset 10px from cell borders so bilinear taps never bleed or clip a straight card edge.
        if x < CELL_PAD
            || y < CELL_PAD
            || x >= (CELL as i32 - CELL_PAD)
            || y >= (CELL as i32 - CELL_PAD)
        {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        if a <= 1e-4 {
            return;
        }
        let idx = (y as usize) * CELL + (x as usize);
        let dst = self.data[idx];
        let out_a = a + dst[3] * (1.0 - a);
        if out_a <= 1e-5 {
            return;
        }
        for c in 0..3 {
            self.data[idx][c] = (rgb[c] * a + dst[c] * dst[3] * (1.0 - a)) / out_a;
        }
        self.data[idx][3] = out_a;
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_twig(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r0: f32, r1: f32, lum: f32) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = (dx * dx + dy * dy).max(1e-4);
        let max_r = r0.max(r1) + 2.0;
        let min_x = (x0.min(x1) - max_r).floor() as i32;
        let max_x = (x0.max(x1) + max_r).ceil() as i32;
        let min_y = (y0.min(y1) - max_r).floor() as i32;
        let max_y = (y0.max(y1) + max_r).ceil() as i32;
        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;
                let t = (((fx - x0) * dx + (fy - y0) * dy) / len2).clamp(0.0, 1.0);
                let cx = x0 + dx * t;
                let cy = y0 + dy * t;
                let dist = ((fx - cx) * (fx - cx) + (fy - cy) * (fy - cy)).sqrt();
                let r = r0 + (r1 - r0) * t;
                let a = (r + 1.0 - dist).clamp(0.0, 1.0);
                if a > 0.0 {
                    self.blend_pixel(px, py, [lum, 0.22, 1.0], a);
                }
            }
        }
    }

    /// Draws an organic leaf (lobed, serrated ovate, or tapered needle) rotated by `angle`.
    /// `lobes`: `> 1.5` deep lobes (oak/maple), `< -0.5` fine serrations (birch), `0.0` smooth/needle.
    #[allow(clippy::too_many_arguments)]
    fn draw_leaf(
        &mut self,
        cx: f32,
        cy: f32,
        angle: f32,
        length: f32,
        width: f32,
        lobes: f32,
        lum: f32,
        warm: f32,
    ) {
        let (sa, ca) = angle.sin_cos();
        let bound = length.max(width) + 3.0;
        let min_x = (cx - bound).floor() as i32;
        let max_x = (cx + bound).ceil() as i32;
        let min_y = (cy - bound).floor() as i32;
        let max_y = (cy + bound).ceil() as i32;
        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let rx = px as f32 + 0.5 - cx;
                let ry = py as f32 + 0.5 - cy;
                let u = (rx * ca + ry * sa) / length;
                let v = (-rx * sa + ry * ca) / width;
                if u < -1.06 || u > 1.06 || v.abs() > 1.40 {
                    continue;
                }
                let t = (u * 0.5 + 0.5).clamp(0.0, 1.0);
                let base_profile = (t.powf(0.60) * (1.0 - t).powf(0.76) * 3.15).min(1.0);
                let edge_mod = if lobes > 0.5 {
                    1.0 + 0.26 * (t * PI * lobes).sin()
                } else if lobes < -0.5 {
                    1.0 + 0.14 * (t * PI * (-lobes)).sin()
                } else {
                    1.0
                };
                let half_w = base_profile * edge_mod;
                let edge_dist = (half_w - v.abs()) * width;
                let alpha = (edge_dist * 0.85 + 0.5).clamp(0.0, 1.0);
                if alpha > 0.01 {
                    let vein = (1.0 - (v.abs() * 6.0).min(1.0)) * 0.09;
                    let tip_lift = t * 0.13;
                    let shade = (lum + vein + tip_lift - v.abs() * 0.08).clamp(0.20, 0.98);
                    let w_tint = (warm + tip_lift * 0.72).clamp(0.0, 1.0);
                    self.blend_pixel(px, py, [shade, w_tint, 0.0], alpha);
                }
            }
        }
    }
}

/// Paints `total_leaves` fine leaves distributed across `blobs` uneven ragged
/// sub-clusters in 4 depth-sorted luminance layers (`0.26..0.94`), preventing
/// smooth circular silhouettes on alpha-tested broadleaf cards.
#[allow(clippy::too_many_arguments)]
fn paint_subblob_cluster(
    canvas: &mut CellCanvas,
    rng: &mut Rng,
    blobs: &[(f32, f32, f32)],
    layer_counts: [usize; 4],
    len_range: (f32, f32),
    aspect_range: (f32, f32),
    lobes: f32,
    lum_layers: [f32; 4],
    warm_layers: [f32; 4],
) {
    let rad_scale = [0.68_f32, 0.84, 0.96, 1.06];
    for layer in 0..4 {
        let count = layer_counts[layer];
        for i in 0..count {
            let &(bx, by, br) = &blobs[i % blobs.len()];
            let a = rng.range(0.0, TAU);
            // Skew slightly outward on upper layers for ragged leaf-tip perimeters.
            let radial_u = rng.f32().powf(if layer >= 2 { 0.42 } else { 0.54 });
            let r = radial_u * br * rad_scale[layer];
            let cx = bx + a.cos() * r;
            let cy = by + a.sin() * r * rng.range(0.86, 1.06);
            let leaf_ang = a + rng.range(-0.82, 0.82);
            let len = rng.range(len_range.0, len_range.1);
            let wid = len * rng.range(aspect_range.0, aspect_range.1);
            let lum = (lum_layers[layer] + rng.range(-0.08, 0.08)).clamp(0.22, 0.96);
            let warm = (warm_layers[layer] + rng.range(-0.14, 0.14)).clamp(0.0, 1.0);
            canvas.draw_leaf(cx, cy, leaf_ang, len, wid, lobes, lum, warm);
        }
    }
}

/// Cell 0: Fine lobed oak / temperate deciduous sprig cluster (`360` leaves, `6` ragged sub-blobs).
fn paint_oak(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x0a11_2026);
    let blobs = [
        (256.0_f32, 266.0_f32, 92.0_f32),
        (162.0, 296.0, 84.0),
        (354.0, 286.0, 82.0),
        (178.0, 174.0, 86.0),
        (338.0, 168.0, 84.0),
        (254.0, 118.0, 78.0),
    ];
    canvas.draw_twig(256.0, 482.0, 252.0, 110.0, 6.2, 1.8, 0.34);
    for &(bx, by, _) in &blobs[1..] {
        canvas.draw_twig(254.0, (by + 112.0).min(450.0), bx, by, 3.6, 1.2, 0.32);
    }
    paint_subblob_cluster(
        canvas,
        &mut rng,
        &blobs,
        [84, 102, 96, 78], // 360 fine leaves
        (15.0, 25.0),
        (0.52, 0.68),
        5.0,
        [0.28, 0.48, 0.72, 0.92],
        [0.12, 0.34, 0.64, 0.90],
    );
}

/// Cell 1: Airy serrated birch / beech / aspen foliage sprig (`380` leaves, `7` ragged sub-blobs).
fn paint_birch(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x1b22_3037);
    let blobs = [
        (256.0_f32, 260.0_f32, 82.0_f32),
        (152.0, 318.0, 76.0),
        (362.0, 304.0, 78.0),
        (146.0, 206.0, 74.0),
        (364.0, 198.0, 74.0),
        (216.0, 122.0, 70.0),
        (304.0, 134.0, 68.0),
    ];
    canvas.draw_twig(256.0, 484.0, 260.0, 96.0, 4.8, 1.4, 0.50);
    for &(bx, by, _) in &blobs[1..] {
        canvas.draw_twig(258.0, (by + 104.0).min(454.0), bx, by, 2.8, 1.0, 0.46);
    }
    paint_subblob_cluster(
        canvas,
        &mut rng,
        &blobs,
        [90, 108, 102, 80], // 380 fine serrated leaves
        (13.0, 21.0),
        (0.46, 0.62),
        -9.0,
        [0.30, 0.52, 0.74, 0.94],
        [0.16, 0.40, 0.68, 0.92],
    );
}

/// Cell 2: Full broad-canopy / maple / tropical broadleaf sprig (`350` leaves, `6` ragged sub-blobs).
fn paint_broadleaf(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x2c33_4048);
    let blobs = [
        (256.0_f32, 268.0_f32, 96.0_f32),
        (156.0, 286.0, 86.0),
        (356.0, 276.0, 88.0),
        (182.0, 168.0, 84.0),
        (338.0, 174.0, 84.0),
        (258.0, 114.0, 78.0),
    ];
    canvas.draw_twig(256.0, 478.0, 256.0, 120.0, 6.0, 1.8, 0.34);
    for &(bx, by, _) in &blobs[1..] {
        canvas.draw_twig(256.0, (by + 108.0).min(448.0), bx, by, 3.4, 1.2, 0.32);
    }
    paint_subblob_cluster(
        canvas,
        &mut rng,
        &blobs,
        [82, 98, 94, 76], // 350 fine leaves
        (15.5, 26.0),
        (0.56, 0.74),
        3.0,
        [0.26, 0.46, 0.68, 0.90],
        [0.12, 0.34, 0.62, 0.88],
    );
}

/// Cell 3: Feathery drooping spruce / fir / cedar needle bough spray (v=0 base -> v=1 tip).
fn paint_spruce_spray(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x3d44_5059);
    // Central woody bough shoot running from bottom (y=492) to tip (y=24).
    canvas.draw_twig(256.0, 492.0, 256.0, 26.0, 7.6, 1.8, 0.30);

    let pairs = 22usize;
    for i in 0..pairs {
        let t = i as f32 / (pairs - 1) as f32; // 0 = base, 1 = tip
        let y_base = 478.0 - t * 430.0;
        let envelope = (1.0 - t * 0.84) * (0.64 + 0.36 * (t * PI).sin().sqrt());
        for &side in &[-1.0_f32, 1.0] {
            let shoot_len = (218.0 * envelope * rng.range(0.86, 1.12)).max(26.0);
            let sweep = side * rng.range(0.74, 0.96);
            let ex = 256.0 + sweep.sin() * shoot_len;
            let ey = y_base - sweep.cos() * shoot_len * 0.80;
            canvas.draw_twig(256.0, y_base, ex, ey, 3.4 * (1.0 - t * 0.42), 1.1, 0.28);

            let needle_count = (shoot_len * 0.38) as usize + 8;
            for n in 0..needle_count {
                let nt = n as f32 / needle_count as f32;
                let nx = 256.0 + (ex - 256.0) * nt;
                let ny = y_base + (ey - y_base) * nt;
                let base_ang = (ey - y_base).atan2(ex - 256.0);
                for &nside in &[-1.0_f32, 1.0] {
                    let ang = base_ang + nside * rng.range(0.46, 0.92);
                    let nlen = rng.range(15.0, 25.0) * (1.0 - nt * 0.28);
                    let nwid = rng.range(3.2, 5.0);
                    let lum =
                        (0.28 + 0.44 * nt + 0.20 * t + rng.range(-0.07, 0.07)).clamp(0.22, 0.96);
                    let warm =
                        (0.14 + 0.56 * nt + 0.22 * t + rng.range(-0.10, 0.10)).clamp(0.0, 1.0);
                    canvas.draw_leaf(nx, ny, ang, nlen, nwid, 0.0, lum, warm);
                }
            }
        }
    }
    // Central spine needles keep the bough ridge dense and dark-cored.
    for k in 0..84 {
        let t = k as f32 / 83.0;
        let ny = 482.0 - t * 442.0;
        let side = if k % 2 == 0 { -1.0 } else { 1.0 };
        let ang = -FRAC_PI_2 + side * rng.range(0.32, 0.85);
        canvas.draw_leaf(
            256.0 + rng.range(-12.0, 12.0),
            ny,
            ang,
            rng.range(18.0, 28.0),
            rng.range(3.6, 5.4),
            0.0,
            (0.38 + 0.46 * t).clamp(0.24, 0.94),
            (0.20 + 0.56 * t).clamp(0.0, 1.0),
        );
    }
}

/// Cell 4: Scots / Ponderosa pine flattened needle-rosette tuft pads (`10` asymmetric tufts).
fn paint_pine_tufts(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x4e55_606a);
    let centers = [
        (256.0_f32, 256.0_f32, 1.05_f32),
        (146.0, 210.0, 0.92),
        (366.0, 204.0, 0.94),
        (158.0, 336.0, 0.90),
        (356.0, 330.0, 0.88),
        (254.0, 134.0, 0.96),
        (256.0, 378.0, 0.86),
        (182.0, 132.0, 0.78),
        (334.0, 136.0, 0.78),
        (258.0, 200.0, 0.90),
    ];
    for &(cx, cy, _) in &centers[1..] {
        canvas.draw_twig(256.0, 396.0, cx, cy, 5.0, 2.0, 0.36);
    }
    for (ci, &(cx, cy, scale)) in centers.iter().enumerate() {
        let needles = 38;
        let depth_t = ci as f32 / (centers.len() - 1) as f32;
        for i in 0..needles {
            let a = (i as f32 / needles as f32) * TAU + rng.range(-0.14, 0.14);
            let len = rng.range(36.0, 62.0) * scale;
            let wid = rng.range(3.6, 5.4);
            let ox = cx + a.cos() * (len * 0.44);
            let oy = cy + a.sin() * (len * 0.44);
            let lum = (0.30 + depth_t * 0.40 + rng.range(0.0, 0.24)).clamp(0.24, 0.94);
            let warm = (0.18 + depth_t * 0.45 + rng.range(0.0, 0.34)).clamp(0.0, 1.0);
            canvas.draw_leaf(ox, oy, a, len * 0.62, wid, 0.0, lum, warm);
        }
    }
}

/// Cell 5: Dense shaded interior core cluster (`320` leaves, `5` uneven sub-blobs)
/// preventing hollow trunks without reading as hard circles.
fn paint_dense_core(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x5f66_707b);
    let blobs = [
        (256.0_f32, 256.0_f32, 120.0_f32),
        (178.0, 238.0, 96.0),
        (336.0, 244.0, 96.0),
        (246.0, 174.0, 92.0),
        (264.0, 336.0, 92.0),
    ];
    paint_subblob_cluster(
        canvas,
        &mut rng,
        &blobs,
        [85, 85, 80, 70], // 320 shaded core leaves
        (18.0, 30.0),
        (0.60, 0.78),
        3.0,
        [0.24, 0.36, 0.50, 0.66],
        [0.08, 0.20, 0.36, 0.54],
    );
}

/// Cell 6: Feathery palm frond pinnate leaflets (v=0 base -> v=1 tip).
fn paint_palm_frond(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x6077_808c);
    canvas.draw_twig(256.0, 494.0, 256.0, 24.0, 7.6, 2.2, 0.44);
    let pairs = 28usize;
    for i in 0..pairs {
        let t = i as f32 / (pairs - 1) as f32;
        let y = 480.0 - t * 438.0;
        let env = (t * PI).sin().max(0.12).powf(0.55);
        for &side in &[-1.0_f32, 1.0] {
            let len = 194.0 * env * rng.range(0.92, 1.06);
            let ang = -FRAC_PI_2 + side * (1.14 - t * 0.44);
            let cx = 256.0 + ang.cos() * (len * 0.52);
            let cy = y + ang.sin() * (len * 0.52);
            let lum = (0.44 + 0.42 * t + rng.range(-0.06, 0.06)).clamp(0.26, 0.94);
            let warm = (0.28 + 0.58 * t).clamp(0.0, 1.0);
            canvas.draw_leaf(cx, cy, ang, len * 0.56, rng.range(6.8, 9.6), 0.0, lum, warm);
        }
    }
}

/// Cell 7 (`CELL_SPRUCE_TOP`): Tapered ragged conical spruce/fir/cedar apex leader & core.
fn paint_spruce_top(canvas: &mut CellCanvas) {
    let mut rng = Rng::new(0x7188_909d);
    // Tapered woody leader stem from bottom (y=496) to fine spire tip (y=18).
    canvas.draw_twig(256.0, 496.0, 256.0, 18.0, 7.2, 1.4, 0.30);

    // 24 irregular tiered whorl shoots tapering smoothly to a sharp ragged spire tip.
    let tiers = 24usize;
    for i in 0..tiers {
        let t = i as f32 / (tiers - 1) as f32; // 0 = base, 1 = spire apex
        let y_base = 486.0 - t * 452.0;
        // Conical taper with subtle irregular whorl notches so the silhouette reads jagged.
        let notch = 0.78 + 0.36 * rng.f32();
        let half_span = (188.0 * (1.0 - t * 0.93).powf(0.88) * notch).max(14.0);
        for &side in &[-1.0_f32, 1.0] {
            let shoot_len = half_span * rng.range(0.84, 1.14);
            // Lower shoots droop slightly outward; upper leader shoots angle sharply upward.
            let pitch = -0.18 + 0.92 * t + rng.range(-0.12, 0.12);
            let ex = 256.0 + side * shoot_len * pitch.cos();
            let ey = y_base - shoot_len * pitch.sin();
            canvas.draw_twig(256.0, y_base, ex, ey, 3.0 * (1.0 - t * 0.55), 0.9, 0.28);

            let needles = (shoot_len * 0.36) as usize + 6;
            let base_ang = (ey - y_base).atan2(ex - 256.0);
            for n in 0..needles {
                let nt = n as f32 / needles as f32;
                let nx = 256.0 + (ex - 256.0) * nt;
                let ny = y_base + (ey - y_base) * nt;
                for &nside in &[-1.0_f32, 1.0] {
                    let ang = base_ang + nside * rng.range(0.40, 0.86);
                    let nlen = rng.range(13.0, 22.0) * (1.0 - t * 0.30);
                    let nwid = rng.range(3.0, 4.6);
                    let lum =
                        (0.26 + 0.42 * nt + 0.24 * t + rng.range(-0.07, 0.07)).clamp(0.22, 0.95);
                    let warm =
                        (0.14 + 0.54 * nt + 0.24 * t + rng.range(-0.10, 0.10)).clamp(0.0, 1.0);
                    canvas.draw_leaf(nx, ny, ang, nlen, nwid, 0.0, lum, warm);
                }
            }
        }
    }

    // Dense upright needle crown along the central leader and fine pointed apex.
    for k in 0..76 {
        let t = k as f32 / 75.0;
        let ny = 488.0 - t * 468.0;
        let spread = 24.0 * (1.0 - t * 0.85);
        let side = if k % 2 == 0 { -1.0 } else { 1.0 };
        let ang = -FRAC_PI_2 + side * rng.range(0.18, 0.65);
        canvas.draw_leaf(
            256.0 + rng.range(-spread, spread),
            ny,
            ang,
            rng.range(14.0, 24.0) * (1.0 - t * 0.32),
            rng.range(3.2, 4.8),
            0.0,
            (0.32 + 0.54 * t).clamp(0.24, 0.94),
            (0.16 + 0.64 * t).clamp(0.0, 1.0),
        );
    }
}

/// Dilates RGB into transparent neighbors so bilinear filtering never pulls black halos.
fn dilate_rgb(buf: &mut [[f32; 4]], w: usize, h: usize) {
    let src = buf.to_vec();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if src[idx][3] > 0.05 {
                continue;
            }
            let mut sum = [0.0_f32; 3];
            let mut weight = 0.0_f32;
            for oy in -2_i32..=2 {
                let ny = (y as i32 + oy).clamp(0, h as i32 - 1) as usize;
                for ox in -2_i32..=2 {
                    let nx = (x as i32 + ox).clamp(0, w as i32 - 1) as usize;
                    let s = src[ny * w + nx];
                    if s[3] > 0.05 {
                        for c in 0..3 {
                            sum[c] += s[c] * s[3];
                        }
                        weight += s[3];
                    }
                }
            }
            if weight > 1e-4 {
                for c in 0..3 {
                    buf[idx][c] = sum[c] / weight;
                }
            }
        }
    }
}

fn cell_coverage(buf: &[[f32; 4]], w: usize, cx: usize, cy: usize, cw: usize, ch: usize) -> f32 {
    let mut covered = 0usize;
    let total = (cw * ch).max(1);
    for y in cy..cy + ch {
        for x in cx..cx + cw {
            if buf[y * w + x][3] >= ALPHA_CUTOFF {
                covered += 1;
            }
        }
    }
    covered as f32 / total as f32
}

/// Rescales each cell's alpha in mip `m` via binary search so the fraction of
/// texels above `ALPHA_CUTOFF` matches mip 0 (prevents distance thinning).
fn preserve_cell_coverage(
    buf: &mut [[f32; 4]],
    w: usize,
    h: usize,
    target_cov: &[f32; COLS * ROWS],
) {
    let cw = (w / COLS).max(1);
    let ch = (h / ROWS).max(1);
    for row in 0..ROWS {
        for col in 0..COLS {
            let cell_idx = row * COLS + col;
            let target = target_cov[cell_idx];
            if target <= 0.001 {
                continue;
            }
            let cx = col * cw;
            let cy = row * ch;
            let mut lo = 0.7_f32;
            let mut hi = 3.2_f32;
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                let mut covered = 0usize;
                for y in cy..cy + ch {
                    for x in cx..cx + cw {
                        if buf[y * w + x][3] * mid >= ALPHA_CUTOFF {
                            covered += 1;
                        }
                    }
                }
                let cov = covered as f32 / (cw * ch) as f32;
                if cov < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let scale = 0.5 * (lo + hi);
            for y in cy..cy + ch {
                for x in cx..cx + cw {
                    let idx = y * w + x;
                    buf[idx][3] = (buf[idx][3] * scale).clamp(0.0, 1.0);
                }
            }
        }
    }
}

fn encode_rgba8(buf: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len() * 4);
    for px in buf {
        for c in 0..4 {
            out.push((px[c].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    out
}

pub fn build() -> Vec<(u32, u32, Vec<u8>)> {
    let painters: [fn(&mut CellCanvas); COLS * ROWS] = [
        paint_oak,
        paint_birch,
        paint_broadleaf,
        paint_spruce_spray,
        paint_pine_tufts,
        paint_dense_core,
        paint_palm_frond,
        paint_spruce_top,
    ];

    let mut level0 = vec![[0.0_f32; 4]; WIDTH * HEIGHT];
    for row in 0..ROWS {
        for col in 0..COLS {
            let mut cell = CellCanvas::new();
            painters[row * COLS + col](&mut cell);
            dilate_rgb(&mut cell.data, CELL, CELL);
            dilate_rgb(&mut cell.data, CELL, CELL);
            let ox = col * CELL;
            let oy = row * CELL;
            for y in 0..CELL {
                for x in 0..CELL {
                    level0[(oy + y) * WIDTH + (ox + x)] = cell.data[y * CELL + x];
                }
            }
        }
    }

    let mut target_cov = [0.0_f32; COLS * ROWS];
    for row in 0..ROWS {
        for col in 0..COLS {
            target_cov[row * COLS + col] =
                cell_coverage(&level0, WIDTH, col * CELL, row * CELL, CELL, CELL);
        }
    }

    let mut mips = Vec::with_capacity(MIPS);
    mips.push((WIDTH as u32, HEIGHT as u32, encode_rgba8(&level0)));

    let mut prev = level0;
    let mut pw = WIDTH;
    let mut ph = HEIGHT;
    for _ in 1..MIPS {
        let nw = (pw / 2).max(1);
        let nh = (ph / 2).max(1);
        let mut next = vec![[0.0_f32; 4]; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                let mut rgb = [0.0_f32; 3];
                let mut a_sum = 0.0_f32;
                let mut w_sum = 0.0_f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let s = prev[(y * 2 + dy) * pw + (x * 2 + dx)];
                        a_sum += s[3];
                        if s[3] > 0.01 {
                            for c in 0..3 {
                                rgb[c] += s[c] * s[3];
                            }
                            w_sum += s[3];
                        }
                    }
                }
                let out = &mut next[y * nw + x];
                out[3] = a_sum * 0.25;
                if w_sum > 1e-4 {
                    for c in 0..3 {
                        out[c] = rgb[c] / w_sum;
                    }
                }
            }
        }
        dilate_rgb(&mut next, nw, nh);
        preserve_cell_coverage(&mut next, nw, nh, &target_cov);
        mips.push((nw as u32, nh as u32, encode_rgba8(&next)));
        prev = next;
        pw = nw;
        ph = nh;
    }

    mips
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foliage_atlas_builds_2048x1024_with_all_eight_cells_covered() {
        let mips = build();
        assert_eq!(mips.len(), MIPS);
        assert_eq!(mips[0].0 as usize, WIDTH);
        assert_eq!(mips[0].1 as usize, HEIGHT);
        assert_eq!(mips[0].2.len(), WIDTH * HEIGHT * CHANNELS);

        // Verify all 8 cells (including Cell 7 CELL_SPRUCE_TOP) have meaningful coverage
        // and clean transparent padding borders.
        let level0 = &mips[0].2;
        for row in 0..ROWS {
            for col in 0..COLS {
                let mut covered = 0usize;
                let ox = col * CELL;
                let oy = row * CELL;
                for y in 0..CELL {
                    for x in 0..CELL {
                        let a = level0[((oy + y) * WIDTH + (ox + x)) * 4 + 3];
                        if x < CELL_PAD as usize
                            || y < CELL_PAD as usize
                            || x >= CELL - CELL_PAD as usize
                            || y >= CELL - CELL_PAD as usize
                        {
                            assert_eq!(a, 0, "cell ({col},{row}) border pad must stay transparent");
                        }
                        if a >= 115 {
                            covered += 1;
                        }
                    }
                }
                let frac = covered as f32 / (CELL * CELL) as f32;
                assert!(
                    (0.18..=0.88).contains(&frac),
                    "cell ({col},{row}) coverage {frac:.3} out of expected range"
                );
            }
        }
    }
}

//! High-resolution procedural tileable textures for landscape terrain and rock.
//!
//! Three seamless 1024x1024 RGBA8 mipmapped tiles (11 mips) are generated
//! deterministically at startup:
//! - `noise`: multi-scale organic grain (`R` broad 4-cell fBM, `G` medium
//!   16-cell ridged+fBM blend, `B` crisp 64-to-256-cell high-frequency granular
//!   detail, `A` ragged 24-cell cellular bush/boulder clump distance).
//! - `slope`: exact-mean-centered (127.5) analytical central-difference
//!   gradients (`RG` = 12-cell medium eroded heightfield, `BA` = 4-cell broad
//!   hummock heightfield) so soft terrain normals never derive from noisy scalar
//!   value samples.
//! - `rock_struct`: jagged domain-warped cleaved rock formations, oblique
//!   shatter-zone fractured blocks, discontinuous overhanging bedding ledges,
//!   chipped crystalline stone micro-grain, and 34 sparse non-closing jagged
//!   open fractures (`RG` mean-centered face-tilt slopes, `B` sharp overhead
//!   lip-shadow + deep crevice AO down to 0.12, `A` wide-dynamic-range
//!   mean-centered mineral block & quartz/charcoal facet tone).

pub const TILE: usize = 1024;
pub const MIPS: usize = 11; // 1024 -> 1
pub const CHANNELS: usize = 4;

pub struct LandscapeTextures {
    pub noise_mips: Vec<Vec<u8>>,
    pub slope_mips: Vec<Vec<u8>>,
    pub rock_struct_mips: Vec<Vec<u8>>,
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn hash2(x: i32, y: i32, px: i32, py: i32, salt: u32) -> f32 {
    let wx = x.rem_euclid(px) as u32;
    let wy = y.rem_euclid(py) as u32;
    let h = hash_u32(wx.wrapping_mul(374_761_393) ^ wy.wrapping_mul(668_265_263) ^ salt);
    (h & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn hash1(i: usize, salt: u32) -> f32 {
    let h = hash_u32((i as u32).wrapping_mul(374_761_393) ^ salt);
    (h & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wrap_unit(x: f32) -> f32 {
    let f = x - x.floor();
    if f >= 1.0 { 0.0 } else { f }
}

/// Precomputed seamless periodic value-noise lattice with 1-cell wrap padding
/// so per-pixel sampling executes with zero hashing or integer modulo.
struct ValueGrid {
    freq_x: usize,
    freq_y: usize,
    stride: usize,
    vals: Vec<f32>,
}

impl ValueGrid {
    fn new(freq_x: usize, freq_y: usize, salt: u32) -> Self {
        let stride = freq_x + 1;
        let mut vals = vec![0.0_f32; stride * (freq_y + 1)];
        let px = freq_x as i32;
        let py = freq_y as i32;
        for y in 0..freq_y {
            let row = y * stride;
            for x in 0..freq_x {
                vals[row + x] = hash2(x as i32, y as i32, px, py, salt);
            }
            vals[row + freq_x] = vals[row];
        }
        let last_row = freq_y * stride;
        for x in 0..stride {
            vals[last_row + x] = vals[x];
        }
        Self {
            freq_x,
            freq_y,
            stride,
            vals,
        }
    }

    #[inline]
    fn sample(&self, u: f32, v: f32) -> f32 {
        let x = wrap_unit(u) * self.freq_x as f32;
        let y = wrap_unit(v) * self.freq_y as f32;
        let ix = (x as usize).min(self.freq_x - 1);
        let iy = (y as usize).min(self.freq_y - 1);
        let fx = x - ix as f32;
        let fy = y - iy as f32;
        let wx = fx * fx * (3.0 - 2.0 * fx);
        let wy = fy * fy * (3.0 - 2.0 * fy);
        let r0 = iy * self.stride + ix;
        let r1 = r0 + self.stride;
        let a = self.vals[r0];
        let b = self.vals[r0 + 1];
        let c = self.vals[r1];
        let d = self.vals[r1 + 1];
        let lo = a + (b - a) * wx;
        let hi = c + (d - c) * wx;
        lo + (hi - lo) * wy
    }
}

struct PeriodicFbm {
    octaves: Vec<(ValueGrid, f32)>,
    inv_norm: f32,
}

impl PeriodicFbm {
    fn new(base_freq: usize, octaves: u32, gain: f32, salt: u32) -> Self {
        let mut layers = Vec::with_capacity(octaves as usize);
        let mut norm = 0.0_f32;
        let mut amp = 1.0_f32;
        let mut freq = base_freq;
        for oct in 0..octaves {
            layers.push((
                ValueGrid::new(freq, freq, salt ^ (oct.wrapping_mul(0x9e37_79b9))),
                amp,
            ));
            norm += amp;
            amp *= gain;
            freq *= 2;
        }
        Self {
            octaves: layers,
            inv_norm: 1.0 / norm,
        }
    }

    #[inline]
    fn sample(&self, u: f32, v: f32) -> f32 {
        let mut sum = 0.0_f32;
        for (grid, amp) in &self.octaves {
            sum += grid.sample(u, v) * *amp;
        }
        sum * self.inv_norm
    }

    /// C1-smooth ridged multifractal evaluation over the precomputed octaves.
    #[inline]
    fn sample_ridged(&self, u: f32, v: f32) -> f32 {
        let mut sum = 0.0_f32;
        for (grid, amp) in &self.octaves {
            let s = grid.sample(u, v) * 2.0 - 1.0;
            let ridge = (1.0 - (s * s + 0.020).sqrt()).max(0.0);
            sum += ridge * ridge * *amp;
        }
        sum * self.inv_norm
    }
}

/// Partition `[0, 1)` into `count` unequal intervals whose widths sum to 1.0.
fn unequal_edges(count: usize, min_rel: f32, max_rel: f32, salt: u32) -> Vec<f32> {
    let mut widths = Vec::with_capacity(count);
    let mut total = 0.0_f32;
    for i in 0..count {
        let w = min_rel + (max_rel - min_rel) * hash1(i, salt);
        widths.push(w);
        total += w;
    }
    let mut edges = Vec::with_capacity(count + 1);
    let mut acc = 0.0_f32;
    edges.push(0.0);
    for w in widths {
        acc += w / total;
        edges.push(acc);
    }
    *edges.last_mut().unwrap() = 1.0;
    edges
}

/// Find `(interval_index, local_t_in_0_1, edge_distance_in_u)` on a periodic `[0, 1)` partition.
#[inline]
fn locate_partition(x: f32, edges: &[f32]) -> (usize, f32, f32) {
    let x = wrap_unit(x);
    let count = edges.len() - 1;
    let mut idx = count - 1;
    for i in 0..count {
        if x < edges[i + 1] {
            idx = i;
            break;
        }
    }
    let lo = edges[idx];
    let hi = edges[idx + 1];
    let w = (hi - lo).max(1e-5);
    let t = (x - lo) / w;
    let dist = (x - lo).min(hi - x);
    (idx, t, dist)
}

struct SlabGrid {
    col_edges: Vec<f32>,
    row_edges: Vec<Vec<f32>>,
    row_stagger: Vec<f32>,
    salt: u32,
    joint_width: f32,
}

struct SlabSample {
    height: f32,
    tone: f32,
    joint: f32,
}

impl SlabGrid {
    fn new(cols: usize, min_rows: usize, max_rows: usize, joint_width: f32, salt: u32) -> Self {
        let col_edges = unequal_edges(cols, 0.48, 1.66, salt ^ 0x1111_2222);
        let mut row_edges = Vec::with_capacity(cols);
        let mut row_stagger = Vec::with_capacity(cols);
        let span = (max_rows - min_rows + 1).max(1);
        for c in 0..cols {
            let r_count =
                min_rows + (hash_u32((c as u32).wrapping_mul(265_443_5761) ^ salt) as usize % span);
            row_edges.push(unequal_edges(
                r_count,
                0.46,
                1.68,
                salt ^ ((c as u32).wrapping_mul(0x45d9_f3b)),
            ));
            row_stagger.push(hash1(c, salt ^ 0x7777_8888));
        }
        Self {
            col_edges,
            row_edges,
            row_stagger,
            salt,
            joint_width,
        }
    }

    /// Evaluates a sharply cleaved, tilted rock facet in `(u, v)` with deep fracture joints.
    #[inline]
    fn sample(&self, u: f32, v: f32) -> SlabSample {
        let (col, tu, du_edge) = locate_partition(u, &self.col_edges);
        let v_staggered = wrap_unit(v + self.row_stagger[col]);
        let (row, tv, dv_edge) = locate_partition(v_staggered, &self.row_edges[col]);

        let cell_key = (col as u32).wrapping_mul(374_761_393)
            ^ (row as u32).wrapping_mul(668_265_263)
            ^ self.salt;
        let h_base =
            ((hash_u32(cell_key ^ 0x1357_9bdf) & 0x00ff_ffff) as f32 / 16_777_216.0) * 2.0 - 1.0;
        let tilt_u =
            (((hash_u32(cell_key ^ 0x2468_ace0) & 0x00ff_ffff) as f32 / 16_777_216.0) - 0.5) * 0.78;
        let tilt_v =
            (((hash_u32(cell_key ^ 0x9753_1fdb) & 0x00ff_ffff) as f32 / 16_777_216.0) - 0.5) * 0.84;
        let tone = (hash_u32(cell_key ^ 0x55aa_cc33) & 0x00ff_ffff) as f32 / 16_777_216.0;

        let edge_dist = du_edge.min(dv_edge);
        let joint = 1.0 - smoothstep(0.0, self.joint_width, edge_dist);
        let bevel = smoothstep(0.0, self.joint_width * 1.25, edge_dist);
        // Steep angular rock facet with a deep recessed cleavage seam.
        let plane = h_base * 0.78 + (tu - 0.5) * tilt_u + (tv - 0.5) * tilt_v;
        let height = plane * (0.68 + 0.32 * bevel) - joint * 0.56;
        SlabSample {
            height,
            tone,
            joint,
        }
    }
}

fn build_mips(base: Vec<u8>) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity(MIPS);
    mips.push(base);
    let mut side = TILE;
    while side > 1 {
        let prev = mips.last().unwrap();
        let next_side = side / 2;
        let mut next = vec![0u8; next_side * next_side * CHANNELS];
        let row_bytes = side * CHANNELS;
        for y in 0..next_side {
            let r0 = (y * 2) * row_bytes;
            let r1 = r0 + row_bytes;
            let out_row = y * next_side * CHANNELS;
            for x in 0..next_side {
                let c0 = r0 + x * 8;
                let c1 = r1 + x * 8;
                let o = out_row + x * 4;
                next[o] = ((u32::from(prev[c0])
                    + u32::from(prev[c0 + 4])
                    + u32::from(prev[c1])
                    + u32::from(prev[c1 + 4])
                    + 2)
                    >> 2) as u8;
                next[o + 1] = ((u32::from(prev[c0 + 1])
                    + u32::from(prev[c0 + 5])
                    + u32::from(prev[c1 + 1])
                    + u32::from(prev[c1 + 5])
                    + 2)
                    >> 2) as u8;
                next[o + 2] = ((u32::from(prev[c0 + 2])
                    + u32::from(prev[c0 + 6])
                    + u32::from(prev[c1 + 2])
                    + u32::from(prev[c1 + 6])
                    + 2)
                    >> 2) as u8;
                next[o + 3] = ((u32::from(prev[c0 + 3])
                    + u32::from(prev[c0 + 7])
                    + u32::from(prev[c1 + 3])
                    + u32::from(prev[c1 + 7])
                    + 2)
                    >> 2) as u8;
            }
        }
        mips.push(next);
        side = next_side;
    }
    mips
}

/// Encodes a centered signed channel to RGBA8 with exact mean 127.5 (`0.5` unorm).
fn encode_centered_channel(values: &[f32]) -> Vec<u8> {
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64;
    let mut out = Vec::with_capacity(values.len());
    // Bias by exact 127.5 so rounding around 0.0 is symmetric between 127 and 128.
    for &v in values {
        let centered = (0.5 + (f64::from(v) - mean)).clamp(0.0, 1.0);
        out.push((centered * 255.0).round() as u8);
    }
    out
}

fn build_noise_base() -> Vec<u8> {
    let mut out = vec![0u8; TILE * TILE * CHANNELS];
    let inv = 1.0 / TILE as f32;

    // R: broad 4-cell fBM (macro biome/mosaic drift).
    let fbm_broad = PeriodicFbm::new(4, 4, 0.50, 0x1047_3311);
    // G: medium 16-cell ridged + fBM blend (scrub clusters, erosion channels, boulder bands).
    let fbm_med = PeriodicFbm::new(16, 4, 0.50, 0x4829_7731);
    let ridged_med = PeriodicFbm::new(16, 3, 0.52, 0x62d5_3a17);
    // B: crisp high-frequency 64-to-256-cell granular detail (foliage canopy speckles, soil grit, scree).
    let fbm_grain = PeriodicFbm::new(64, 3, 0.58, 0x89f1_55c3);
    // High-frequency botanical edge jitter for ragged 24-cell bush/boulder clump silhouettes.
    let jitter_u = PeriodicFbm::new(64, 2, 0.55, 0x3b71_91a5);
    let jitter_v = PeriodicFbm::new(64, 2, 0.55, 0x7e29_4c63);

    // Precompute padded 26x26 Worley feature points for 24-cell seamless clumps (zero modulo in inner loop).
    let worley_n: usize = 24;
    let pad = worley_n + 2;
    let mut pts_x = vec![0.0_f32; pad * pad];
    let mut pts_y = vec![0.0_f32; pad * pad];
    for py in 0..pad {
        let cy = (py as i32 - 1).rem_euclid(worley_n as i32);
        for px in 0..pad {
            let cx = (px as i32 - 1).rem_euclid(worley_n as i32);
            let idx = py * pad + px;
            pts_x[idx] = 0.14 + 0.72 * hash2(cx, cy, worley_n as i32, worley_n as i32, 0x51a7_2025);
            pts_y[idx] = 0.14 + 0.72 * hash2(cx, cy, worley_n as i32, worley_n as i32, 0x9b3e_4419);
        }
    }

    let worley_f = worley_n as f32;
    for y in 0..TILE {
        let v = (y as f32 + 0.5) * inv;
        let row_off = y * TILE * CHANNELS;
        for x in 0..TILE {
            let u = (x as f32 + 0.5) * inv;

            let r = fbm_broad.sample(u, v);

            // Medium 16-cell ridged + fBM blend with balanced ~0.50 mean.
            let g_f = fbm_med.sample(u, v);
            let g_r = ridged_med.sample_ridged(u, v);
            let g = (0.56 * g_f + 0.44 * (g_r * 1.38).min(1.0)).clamp(0.0, 1.0);

            // Crisp high-frequency 64..256-cell granular detail with full tonal contrast.
            let b_raw = fbm_grain.sample(u, v);
            let b = (0.5 + (b_raw - 0.5) * 1.65).clamp(0.0, 1.0);

            // Ragged 24-cell cellular bush/boulder clump distance via high-freq edge jitter.
            let ju = (jitter_u.sample(u, v) - 0.5) * 0.018;
            let jv = (jitter_v.sample(u, v) - 0.5) * 0.018;
            let wx = wrap_unit(u + ju) * worley_f;
            let wy = wrap_unit(v + jv) * worley_f;
            let wix = (wx as usize).min(worley_n - 1);
            let wiy = (wy as usize).min(worley_n - 1);
            let fx = wx - wix as f32;
            let fy = wy - wiy as f32;
            let mut min_d2 = 1e9_f32;
            for oy in 0..3usize {
                let pr = (wiy + oy) * pad + wix;
                let dy_base = (oy as f32 - 1.0) - fy;
                for ox in 0..3usize {
                    let pidx = pr + ox;
                    let dx = (ox as f32 - 1.0) + pts_x[pidx] - fx;
                    let dy = dy_base + pts_y[pidx];
                    min_d2 = min_d2.min(dx * dx + dy * dy);
                }
            }
            let edge_d = min_d2.sqrt() + (b_raw - 0.5) * 0.08;
            let a = smoothstep(0.03, 0.78, edge_d);

            let idx = row_off + x * CHANNELS;
            out[idx] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[idx + 1] = (g * 255.0).round() as u8;
            out[idx + 2] = (b * 255.0).round() as u8;
            out[idx + 3] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

fn build_slope_base() -> Vec<u8> {
    let n = TILE;
    let inv = 1.0 / n as f32;
    let mut h_med = vec![0.0_f32; n * n];
    let mut h_broad = vec![0.0_f32; n * n];

    let warp_u_fbm = PeriodicFbm::new(2, 2, 0.50, 0x31a5_7921);
    let warp_v_fbm = PeriodicFbm::new(2, 2, 0.50, 0x7c93_1d45);
    let med_smooth_fbm = PeriodicFbm::new(12, 4, 0.50, 0x4829_7731);
    let med_ridge_fbm = PeriodicFbm::new(12, 4, 0.52, 0x64b1_2e89);
    let broad_smooth_fbm = PeriodicFbm::new(4, 4, 0.50, 0x1047_3311);
    let broad_ridge_fbm = PeriodicFbm::new(4, 4, 0.52, 0x29d7_8a53);

    for y in 0..n {
        let v = (y as f32 + 0.5) * inv;
        let row = y * n;
        for x in 0..n {
            let u = (x as f32 + 0.5) * inv;
            let idx = row + x;
            // Gentle tectonic domain warp curves erosion spurs and gullies organically.
            let wu = (warp_u_fbm.sample(u, v) - 0.5) * 0.055;
            let wv = (warp_v_fbm.sample(u, v) - 0.5) * 0.055;

            // 12-cell medium heightfield: smooth swells + eroded micro-ridges & rills.
            let m_smooth = med_smooth_fbm.sample(u, v);
            let m_ridge = med_ridge_fbm.sample_ridged(u + wu * 0.45, v + wv * 0.45);
            h_med[idx] = m_smooth * 0.52 + m_ridge * 0.48;

            // 4-cell broad heightfield: mountain hummocks + macro spurs & drainage gullies.
            let b_smooth = broad_smooth_fbm.sample(u, v);
            let b_ridge = broad_ridge_fbm.sample_ridged(u + wu, v + wv);
            h_broad[idx] = b_smooth * 0.50 + b_ridge * 0.50;
        }
    }

    let mut mx = vec![0.0_f32; n * n];
    let mut my = vec![0.0_f32; n * n];
    let mut bx = vec![0.0_f32; n * n];
    let mut by = vec![0.0_f32; n * n];

    let mut max_med = 1e-6_f32;
    let mut max_broad = 1e-6_f32;

    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        let row = y * n;
        let row_m = ym * n;
        let row_p = yp * n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let idx = row + x;
            let dmx = h_med[row + xp] - h_med[row + xm];
            let dmy = h_med[row_p + x] - h_med[row_m + x];
            let dbx = h_broad[row + xp] - h_broad[row + xm];
            let dby = h_broad[row_p + x] - h_broad[row_m + x];
            mx[idx] = dmx;
            my[idx] = dmy;
            bx[idx] = dbx;
            by[idx] = dby;
            max_med = max_med.max(dmx.abs()).max(dmy.abs());
            max_broad = max_broad.max(dbx.abs()).max(dby.abs());
        }
    }

    // Calibrate isotropic X/Y gain within [-0.38, +0.38] around 0.5 without clipping,
    // scaled for 1024 central-difference step so eroded ridge/gully relief stays crisp.
    let gain_med = (0.34 / max_med).min(16.0);
    let gain_broad = (0.38 / max_broad).min(40.0);
    for idx in 0..(n * n) {
        mx[idx] *= gain_med;
        my[idx] *= gain_med;
        bx[idx] *= gain_broad;
        by[idx] *= gain_broad;
    }

    let rx = encode_centered_channel(&mx);
    let gy = encode_centered_channel(&my);
    let b_x = encode_centered_channel(&bx);
    let a_y = encode_centered_channel(&by);

    let mut out = vec![0u8; n * n * CHANNELS];
    for idx in 0..(n * n) {
        let o = idx * CHANNELS;
        out[o] = rx[idx];
        out[o + 1] = gy[idx];
        out[o + 2] = b_x[idx];
        out[o + 3] = a_y[idx];
    }
    out
}

fn build_rock_struct_base() -> Vec<u8> {
    let n = TILE;
    let inv = 1.0 / n as f32;
    let mut height = vec![0.0_f32; n * n];
    let mut raw_tone = vec![0.0_f32; n * n];
    let mut crack = vec![0.0_f32; n * n];

    // Coarse monumental cleaved granite/limestone formations (6 unequal cols x 2..=4 rows).
    let coarse_grid = SlabGrid::new(6, 2, 4, 0.0105, 0xa1b2_c3d4);
    // Secondary shattered rock blocks (15 unequal cols x 3..=8 rows), cleaved obliquely.
    let shatter_grid = SlabGrid::new(15, 3, 8, 0.0080, 0x5e6f_7a8b);
    // 11 unequal horizontal bedding ledges that taper out cleanly along strike.
    let bed_edges = unequal_edges(11, 0.52, 1.58, 0x3c4d_5e6f);

    // Multi-scale jagged tectonic & fracture domain warps so slabs never look like rectangular bricks.
    let warp_broad_u = PeriodicFbm::new(4, 2, 0.50, 0x2201_7741);
    let warp_broad_v = PeriodicFbm::new(4, 2, 0.50, 0x6641_9923);
    let warp_kink_u = PeriodicFbm::new(16, 2, 0.52, 0x4a73_1c85);
    let warp_kink_v = PeriodicFbm::new(16, 2, 0.52, 0x8f15_3e29);
    let warp_chip_u = PeriodicFbm::new(64, 2, 0.55, 0x19d3_7b4f);
    let warp_chip_v = PeriodicFbm::new(64, 2, 0.55, 0x5c81_2a97);

    let shatter_mask_fbm = PeriodicFbm::new(4, 2, 0.50, 0x71ab_4921);
    let bed_presence_grid = ValueGrid::new(7, 11, 0x3c4d_5e6f);

    // High-frequency chipped crystalline stone micro-grain & fine splinter fissures.
    let chip_mid = PeriodicFbm::new(32, 2, 0.54, 0x7123_9abc);
    let chip_fine = PeriodicFbm::new(128, 2, 0.56, 0x9e47_13d5);
    let quartz_fleck = PeriodicFbm::new(64, 3, 0.58, 0xb319_6f21);

    for y in 0..n {
        let v = (y as f32 + 0.5) * inv;
        let row = y * n;
        for x in 0..n {
            let u = (x as f32 + 0.5) * inv;

            // Strong multi-scale jagged domain warp breaks straight grid joints into cleaved rock.
            let wu_broad = (warp_broad_u.sample(u, v) - 0.5) * 0.088;
            let wv_broad = (warp_broad_v.sample(u, v) - 0.5) * 0.070;
            let wu_kink = (warp_kink_u.sample_ridged(u, v) - 0.35) * 0.056;
            let wv_kink = (warp_kink_v.sample_ridged(u, v) - 0.35) * 0.048;
            let wu_chip = (warp_chip_u.sample(u, v) - 0.5) * 0.011;
            let wv_chip = (warp_chip_v.sample(u, v) - 0.5) * 0.011;

            let warp_u = wu_broad + wu_kink + wu_chip;
            let warp_v = wv_broad + wv_kink + wv_chip;

            let coarse = coarse_grid.sample(u + warp_u, v + warp_v);
            // Oblique cleavage shear on secondary shatter grid avoids orthogonal brick crossing.
            let sh_u = u + warp_u * 0.85 + warp_v * 0.42;
            let sh_v = v + warp_v * 0.85 - warp_u * 0.38;
            let shatter = shatter_grid.sample(sh_u, sh_v);

            // 4-cell shatter mask balances monumental sound rock slabs with intensely splintered zones.
            let shatter_zone = smoothstep(0.40, 0.70, shatter_mask_fbm.sample(u, v));

            // Discontinuous overhanging bedding ledges (11 unequal beds tapering cleanly).
            let v_bed = wrap_unit(v + warp_v * 0.72 + coarse.tone * 0.028);
            let (bed_idx, bed_t, _) = locate_partition(v_bed, &bed_edges);
            let bed_presence = smoothstep(
                0.32,
                0.76,
                bed_presence_grid.sample(u, (bed_idx as f32 + 0.5) / 11.0),
            );
            // Flat rising shelf (0..0.74) with crisp overhanging drop (0.74..0.89).
            let ledge_step = if bed_t < 0.74 {
                bed_t / 0.74
            } else {
                1.0 - smoothstep(0.74, 0.89, bed_t)
            };
            let ledge_h = (ledge_step - 0.5) * 0.32 * bed_presence;
            let ledge_top_rim = smoothstep(0.56, 0.73, bed_t)
                * (1.0 - smoothstep(0.73, 0.80, bed_t))
                * bed_presence;
            let ledge_undercut = smoothstep(0.72, 0.81, bed_t)
                * (1.0 - smoothstep(0.84, 0.93, bed_t))
                * bed_presence;

            // Chipped crystalline stone micro-grain & splinter micro-fissures.
            let c_mid = chip_mid.sample(u + wu_chip, v + wv_chip);
            let c_ridge = chip_mid.sample_ridged(u + wu_kink * 0.3, v + wv_kink * 0.3);
            let c_fine = chip_fine.sample(u, v);
            let q_fleck = quartz_fleck.sample(u, v);

            let micro_grain = (c_mid - 0.5) * (0.11 + 0.07 * shatter_zone)
                + (c_fine - 0.5) * 0.085
                + (c_ridge - 0.35) * 0.08;
            let splinter_crack =
                (1.0 - smoothstep(0.0, 0.14, c_ridge)) * (0.28 + 0.36 * shatter_zone);

            let idx = row + x;
            height[idx] = coarse.height * 0.80
                + shatter.height * (0.46 * shatter_zone)
                + ledge_h
                + micro_grain
                - splinter_crack * 0.20;

            let block_tone =
                coarse.tone * (1.0 - 0.42 * shatter_zone) + shatter.tone * (0.42 * shatter_zone);
            // Wide-dynamic-range mineral tone: dark charcoal/slate facets to bright sun-bleached quartz/bone.
            let mineral_grain = (q_fleck - 0.5) * 0.28 + (c_fine - 0.5) * 0.18;
            raw_tone[idx] = (block_tone - 0.5) * 0.90 + ledge_top_rim * 0.16 + mineral_grain;

            // Sharp crevices along slab joints, shatter fissures, and overhanging ledge undercuts.
            let c_joint = smoothstep(0.18, 0.82, coarse.joint);
            let s_joint = smoothstep(0.16, 0.80, shatter.joint);
            crack[idx] = (c_joint * 0.88)
                .max(s_joint * 0.72 * shatter_zone)
                .max(ledge_undercut * 0.78)
                .max(splinter_crack * 0.58);
        }
    }

    // 2. Sparse non-closing jagged open fractures: 20 near-vertical + 14 oblique (34 total),
    // scaled cleanly across the full 1024x1024 tile with sharp angular kinks and tapered ends.
    let tile_mask = (n as u32) - 1;
    for i in 0..34u32 {
        let near_vertical = i < 20;
        let mut x = (hash_u32(i * 919 + 17) & tile_mask) as f32;
        let mut y = (hash_u32(i * 1307 + 53) & tile_mask) as f32;
        let steps = 165 + (hash_u32(i * 401 + 7) % 320) as usize;
        let width = 1.45 + ((hash_u32(i * 733 + 11) & 255) as f32 / 255.0) * 1.65;
        let slant_sign = if (hash_u32(i * 613 + 3) & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        let mut drift = if near_vertical {
            ((hash_u32(i * 571 + 29) & 255) as f32 / 255.0 - 0.5) * 0.45
        } else {
            slant_sign * (0.48 + ((hash_u32(i * 571 + 29) & 255) as f32 / 255.0) * 0.52)
        };
        for s in 0..steps {
            let fade =
                smoothstep(0.0, 26.0, s as f32) * smoothstep(0.0, 26.0, (steps - 1 - s) as f32);
            if s % 12 == 0 {
                let r = (hash_u32(i * 4099 + s as u32 * 131) & 255) as f32 / 255.0 - 0.5;
                if near_vertical {
                    drift = (drift * 0.52 + r * 0.78).clamp(-0.72, 0.72);
                } else {
                    drift = (drift * 0.65 + r * 0.60).clamp(-1.20, 1.20);
                }
            }
            let cx = x.round() as i32;
            let cy = y.round() as i32;
            let r_i = width.ceil() as i32 + 1;
            for oy in -r_i..=r_i {
                for ox in -r_i..=r_i {
                    let dist = ((ox as f32) * (ox as f32) + (oy as f32) * (oy as f32)).sqrt();
                    let w = (1.0 - smoothstep(0.0, width, dist)) * fade;
                    if w > 0.0 {
                        let px = (cx + ox).rem_euclid(n as i32) as usize;
                        let py = (cy + oy).rem_euclid(n as i32) as usize;
                        let idx = py * n + px;
                        height[idx] -= w * 0.58;
                        crack[idx] = crack[idx].max(w * 0.96);
                    }
                }
            }
            if near_vertical {
                y += 1.0;
                x += drift;
            } else {
                x += 1.0;
                y += drift;
            }
        }
    }

    // 3. Dual-stride central-difference face-tilt slopes (monumental facets + crisp 1-px stone
    // chips), exact mean-centered to 127.5.
    let mut sx = vec![0.0_f32; n * n];
    let mut sy = vec![0.0_f32; n * n];
    for y in 0..n {
        let ym1 = (y + n - 1) % n;
        let yp1 = (y + 1) % n;
        let ym2 = (y + n - 2) % n;
        let yp2 = (y + 2) % n;
        let row = y * n;
        let r_m1 = ym1 * n;
        let r_p1 = yp1 * n;
        let r_m2 = ym2 * n;
        let r_p2 = yp2 * n;
        for x in 0..n {
            let xm1 = (x + n - 1) % n;
            let xp1 = (x + 1) % n;
            let xm2 = (x + n - 2) % n;
            let xp2 = (x + 2) % n;
            let idx = row + x;
            let gx_macro = (height[row + xp2] - height[row + xm2]) * 0.95;
            let gy_macro = (height[r_p2 + x] - height[r_m2 + x]) * 0.95;
            let gx_micro = (height[row + xp1] - height[row + xm1]) * 0.85;
            let gy_micro = (height[r_p1 + x] - height[r_m1 + x]) * 0.85;
            sx[idx] = gx_macro + gx_micro;
            sy[idx] = gy_macro + gy_micro;
            // Deepen mineral tone inside sharp fractures before exact mean-centering.
            raw_tone[idx] -= crack[idx] * 0.24;
        }
    }
    let r_chan = encode_centered_channel(&sx);
    let g_chan = encode_centered_channel(&sy);
    let a_chan = encode_centered_channel(&raw_tone);

    // 4. Raymarched overhead lip-shadow + sharp fracture crevice occlusion (`0.12..1.0`).
    const LIP_TAPS: [usize; 7] = [1, 2, 4, 6, 9, 12, 16];
    const CLEFT_TAPS: [usize; 4] = [1, 2, 4, 7];
    let mut out = vec![0u8; n * n * CHANNELS];
    for y in 0..n {
        let row = y * n;
        for x in 0..n {
            let idx = row + x;
            let h0 = height[idx];
            let mut lip_shadow = 0.0_f32;
            for &k in &LIP_TAPS {
                let yy = (y + k) % n;
                let dh = height[yy * n + x] - h0;
                let excess = dh - k as f32 * 0.022;
                if excess > 0.0 {
                    lip_shadow = lip_shadow.max((excess * 1.45).clamp(0.0, 1.0));
                }
            }
            let mut cleft = 0.0_f32;
            for &k in &CLEFT_TAPS {
                let xl = (x + n - k) % n;
                let xr = (x + k) % n;
                let dh_l = (height[row + xl] - h0).max(0.0);
                let dh_r = (height[row + xr] - h0).max(0.0);
                cleft = cleft.max((dh_l.min(dh_r) * 1.50).clamp(0.0, 1.0));
            }
            // Sunlit protruding rock lips push cleanly to 1.0; deep crevices drop to 0.12..0.25.
            let protrusion = (1.0 - crack[idx]) * (1.0 - lip_shadow) * (1.0 - cleft);
            let raw_occ = 1.0 - (lip_shadow * 0.36 + crack[idx] * 0.64 + cleft * 0.32);
            let occ = (raw_occ + protrusion * 0.06).clamp(0.12, 1.0);

            let o = idx * CHANNELS;
            out[o] = r_chan[idx];
            out[o + 1] = g_chan[idx];
            out[o + 2] = (occ * 255.0).round() as u8;
            out[o + 3] = a_chan[idx];
        }
    }
    out
}

pub fn build() -> LandscapeTextures {
    std::thread::scope(|s| {
        let noise_handle = s.spawn(|| build_mips(build_noise_base()));
        let slope_handle = s.spawn(|| build_mips(build_slope_base()));
        let rock_handle = s.spawn(|| build_mips(build_rock_struct_base()));
        LandscapeTextures {
            noise_mips: noise_handle.join().expect("build landscape noise mips"),
            slope_mips: slope_handle.join().expect("build landscape slope mips"),
            rock_struct_mips: rock_handle.join().expect("build rock struct mips"),
        }
    })
}

/// Builds and uploads the 1024x1024 RGBA8 mipmapped `landscape_slope_tex`
/// (`RG` = 12-cell medium heightfield slopes, `BA` = 4-cell broad hummock slopes,
/// exact-mean-centered to 127.5).
pub fn create_landscape_slope_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    let mips = build_mips(build_slope_base());
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("landscape smooth slope map"),
        size: wgpu::Extent3d {
            width: TILE as u32,
            height: TILE as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: MIPS as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (mip, data) in mips.iter().enumerate() {
        let side = (TILE >> mip).max(1) as u32;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * CHANNELS as u32),
                rows_per_image: Some(side),
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channel_mean(rgba: &[u8], channel: usize) -> f64 {
        let pixels = rgba.len() / CHANNELS;
        let sum: u64 = (0..pixels)
            .map(|i| u64::from(rgba[i * CHANNELS + channel]))
            .sum();
        sum as f64 / pixels as f64
    }

    #[test]
    fn slope_and_rock_struct_channels_are_mean_centered() {
        let tex = build();
        assert_eq!(tex.noise_mips.len(), MIPS);
        assert_eq!(tex.slope_mips.len(), MIPS);
        assert_eq!(tex.rock_struct_mips.len(), MIPS);

        for c in 0..4 {
            let m = channel_mean(&tex.slope_mips[0], c);
            assert!(
                (m - 127.5).abs() < 1.0,
                "slope channel {c} mean drifted from 127.5: {m}"
            );
        }
        for c in [0, 1, 3] {
            let m = channel_mean(&tex.rock_struct_mips[0], c);
            assert!(
                (m - 127.5).abs() < 1.0,
                "rock_struct channel {c} mean drifted from 127.5: {m}"
            );
        }

        // Verify 1024x1024 high-frequency grain & jagged rock fracture dynamic range.
        assert_eq!(TILE, 1024);
        assert_eq!(MIPS, 11);
        assert_eq!(tex.noise_mips[0].len(), TILE * TILE * CHANNELS);

        let (mut occ_min, mut occ_max) = (255u8, 0u8);
        let (mut tone_min, mut tone_max) = (255u8, 0u8);
        let (mut grain_min, mut grain_max) = (255u8, 0u8);
        for px in tex.rock_struct_mips[0].chunks_exact(CHANNELS) {
            occ_min = occ_min.min(px[2]);
            occ_max = occ_max.max(px[2]);
            tone_min = tone_min.min(px[3]);
            tone_max = tone_max.max(px[3]);
        }
        for px in tex.noise_mips[0].chunks_exact(CHANNELS) {
            grain_min = grain_min.min(px[2]);
            grain_max = grain_max.max(px[2]);
        }
        assert!(
            occ_min <= 64 && occ_max == 255,
            "rock crevice AO must span deep fractures (<=64) to sunlit lips (255): {occ_min}..{occ_max}"
        );
        assert!(
            tone_min <= 40 && tone_max >= 215,
            "rock mineral tone must span dark slate to bright quartz: {tone_min}..{tone_max}"
        );
        assert!(
            grain_min <= 40 && grain_max >= 215,
            "high-freq noise grain (B) must have crisp dynamic range: {grain_min}..{grain_max}"
        );
    }
}

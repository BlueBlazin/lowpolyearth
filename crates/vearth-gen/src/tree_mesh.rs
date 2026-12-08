//! Procedural branching tree geometry with volumetric canopy shading.
//!
//! - LOD 0 and LOD 1 use alpha-tested cupped leaf-card clusters (broadleaves,
//!   columnar, palms), tiered horizontal needle-tuft pads (pines), and
//!   3-segment curved V-roof drooping needle bough sprays with dedicated spire
//!   leaders (conifers) over curved multi-level trunks and limbs. Card corner
//!   UV and foliage-atlas cell are packed into `rgba.a` (`< 255`), while every
//!   foliage vertex carries a bent spherical+clump canopy normal and deep
//!   radial/vertical occlusion.
//! - LOD 2 uses compact sculpted multi-clump silhouettes with smooth volumetric
//!   canopy normals (`rgba.a == 255`) so coarse fallback trees shade as cohesive
//!   organic volumes without alpha-test overhead.

use crate::tier0::NearTreeMesh;
use crate::vegetation::{
    CrownGrammar, FoliageSeasonClass, RootStyle, TreeProfile, TreeProfileId, foliage_palette,
    tree_profile,
};
use glam::Vec3;
use std::f32::consts::{PI, TAU};
use vearth_core::mesh::{MeshBuffers, SurfaceVertex, encode_surface_normal};

/// Foliage atlas cell assignments matching `vearth_app::foliage_atlas`.
const CELL_OAK: u8 = 0;
const CELL_BIRCH: u8 = 1;
const CELL_BROADLEAF: u8 = 2;
const CELL_SPRUCE: u8 = 3;
const CELL_PINE: u8 = 4;
const CELL_DENSE_CORE: u8 = 5;
const CELL_PALM: u8 = 6;
const CELL_SPRUCE_TOP: u8 = 7;

#[derive(Clone, Copy)]
struct Clump {
    centre: Vec3,
    radius: Vec3,
    phase: f32,
    shade: f32,
}

struct Builder {
    mesh: MeshBuffers,
    profile: &'static TreeProfile,
    lod: u8,
    height: f32,
    radius: f32,
    trunk: f32,
    phase: f32,
    bark: [f32; 3],
    leaves: [f32; 3],
    crown_center: Vec3,
    crown_radii: Vec3,
}

fn linear_to_srgb_255(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).clamp(0.0, 255.0)
}

/// Derives sRGB vertex anchors directly from the calibrated filmic linear
/// `FoliagePalette` so near 3D trees and distant impostors share one palette.
fn palette(profile: &TreeProfile) -> ([f32; 3], [f32; 3]) {
    let pal = foliage_palette(profile.id);
    let bark = std::array::from_fn(|i| linear_to_srgb_255(pal.bark[i]));
    let leaves = std::array::from_fn(|i| {
        let mid = pal.col_a[i] * 0.45 + pal.col_b[i] * 0.55;
        linear_to_srgb_255(mid)
    });
    (bark, leaves)
}

fn hash01(mut value: u32) -> f32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    (value >> 8) as f32 / 16_777_216.0
}

fn radial(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), 0.0, angle.sin())
}

#[inline]
fn encode_card_alpha(cell: u8, corner: u8, ao_tier: u8) -> u8 {
    // corner <= 4 guarantees value <= 252 < 255 (255 is reserved for opaque geometry).
    ((ao_tier.min(3) << 6) | ((cell & 7) << 3) | (corner & 7)) as u8
}

fn dominant_face(normal: Vec3) -> u32 {
    let axis = normal.abs().max_element();
    if normal.x.abs() == axis {
        u32::from(normal.x < 0.0)
    } else if normal.y.abs() == axis {
        2 + u32::from(normal.y < 0.0)
    } else {
        4 + u32::from(normal.z < 0.0)
    }
}

impl Builder {
    fn foliage_cell(&self) -> u8 {
        match self.profile.grammar {
            CrownGrammar::Cone => CELL_SPRUCE,
            CrownGrammar::Pine => CELL_PINE,
            CrownGrammar::Palm => CELL_PALM,
            CrownGrammar::Columnar => {
                if self.profile.id == TreeProfileId::ItalianCypress {
                    CELL_SPRUCE_TOP
                } else {
                    CELL_BIRCH
                }
            }
            CrownGrammar::Weeping | CrownGrammar::Open => CELL_BIRCH,
            CrownGrammar::Round | CrownGrammar::Spreading => {
                if matches!(
                    self.profile.id,
                    TreeProfileId::SilverBirch | TreeProfileId::Aspen
                ) {
                    CELL_BIRCH
                } else if self.profile.foliage.season == FoliageSeasonClass::TropicalBroadleaf {
                    CELL_BROADLEAF
                } else {
                    CELL_OAK
                }
            }
            CrownGrammar::Umbrella
            | CrownGrammar::Baobab
            | CrownGrammar::Emergent
            | CrownGrammar::Rooted => CELL_BROADLEAF,
        }
    }

    /// Computes a deep volumetric canopy normal (`0.62 * out_crown + 0.38 * out_clump + 0.12 * Y`)
    /// and radial/vertical AO in `0.20..1.0`.
    fn canopy_normal_and_ao(&self, point: Vec3, clump_center: Vec3) -> (Vec3, f32) {
        let rel_crown = (point - self.crown_center) / self.crown_radii.max(Vec3::splat(0.25));
        let r_crown = rel_crown.length();
        let out_crown = rel_crown.normalize_or_zero();
        let out_clump = (point - clump_center).normalize_or_zero();
        let bent = (out_crown * 0.62 + out_clump * 0.38 + Vec3::Y * 0.12).normalize_or_zero();
        let normal = if bent.length_squared() > 0.01 {
            bent
        } else {
            Vec3::Y
        };
        let height_frac = ((point.y - self.height * self.profile.crown_base)
            / (self.height * (1.0 - self.profile.crown_base)).max(0.25))
        .clamp(0.0, 1.0);
        let radial_ao = ((r_crown - 0.16) / 0.84).clamp(0.0, 1.0);
        let ao = (0.22 + 0.78 * radial_ao) * (0.52 + 0.48 * height_frac);
        (normal, ao.clamp(0.20, 1.0))
    }

    fn push_vertex(
        &mut self,
        point: Vec3,
        normal: Vec3,
        leaf: bool,
        shade: f32,
        ao_01: f32,
        alpha: u8,
    ) -> u32 {
        let p = Vec3::new(point.x, point.y.max(0.0), point.z);
        let n = normal.normalize_or_zero();
        let n = if n.length_squared() > 0.01 {
            n
        } else {
            Vec3::Y
        };
        let source = if leaf { self.leaves } else { self.bark };
        let height = (p.y / self.height.max(0.1)).clamp(0.0, 1.0);
        let value = shade
            * if leaf {
                0.76 + 0.30 * ao_01
            } else {
                0.82 + 0.18 * height
            };
        let color =
            std::array::from_fn::<_, 3, _>(|i| (source[i] * value).round().clamp(0.0, 255.0) as u8);
        let face = dominant_face(n);
        let ao_bits = (ao_01.clamp(0.0, 1.0) * 3.0).round() as u32;
        let material = if leaf {
            crate::material::foliage(self.profile.foliage)
        } else {
            crate::material::TRUNK
        };
        let face_ao = encode_surface_normal(
            face | ((ao_bits & 3) << 3) | (u32::from(material) << 5),
            n.to_array(),
        );
        let index = self.mesh.vertices.len() as u32;
        self.mesh.vertices.push(SurfaceVertex {
            pos: p.to_array(),
            face_ao,
            rgba: [color[0], color[1], color[2], alpha],
        });
        index
    }

    /// Emits a cupped 4-triangle alpha-tested leaf card (4 corners + raised center)
    /// with bent volumetric canopy normals and smooth radial/vertical AO.
    #[allow(clippy::too_many_arguments)]
    fn emit_cupped_card(
        &mut self,
        center: Vec3,
        right: Vec3,
        up: Vec3,
        half_w: f32,
        half_h: f32,
        clump_center: Vec3,
        cell: u8,
        shade: f32,
        ao_boost: f32,
    ) {
        let card_normal = right.cross(up).normalize_or_zero();
        let cup = card_normal * (half_w.min(half_h) * 0.24);
        let p0 = center - right * half_w - up * half_h;
        let p1 = center + right * half_w - up * half_h;
        let p2 = center + right * half_w + up * half_h;
        let p3 = center - right * half_w + up * half_h;
        let pc = center + cup;

        let pts = [p0, p1, p2, p3, pc];
        let mut idx = [0u32; 5];
        for (corner, &pt) in pts.iter().enumerate() {
            let (n, ao) = self.canopy_normal_and_ao(pt, clump_center);
            let final_ao = (ao * ao_boost).clamp(0.20, 1.0);
            let ao_tier = (final_ao * 3.0).round() as u8;
            let alpha = encode_card_alpha(cell, corner as u8, ao_tier);
            idx[corner] = self.push_vertex(pt, n, true, shade, final_ao, alpha);
        }
        self.mesh.indices.extend([
            idx[0], idx[1], idx[4], idx[1], idx[2], idx[4], idx[2], idx[3], idx[4], idx[3], idx[0],
            idx[4],
        ]);
    }

    /// Emits a 4-triangle centered tapered card whose midline (`u = 0.5`) stays
    /// pinned along the vertical axis even under strong tip taper (preventing the
    /// diagonal UV shear of 2-triangle trapezoids on conifer spire leaders).
    #[allow(clippy::too_many_arguments)]
    fn emit_tapered_spire_card(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        clump_center: Vec3,
        cell: u8,
        shade: f32,
        ao_boost: f32,
    ) {
        let pc = ((p0 + p1) * 0.5).lerp((p2 + p3) * 0.5, 0.5);
        let pts = [p0, p1, p2, p3, pc];
        let mut idx = [0u32; 5];
        for (corner, &pt) in pts.iter().enumerate() {
            let (n, ao) = self.canopy_normal_and_ao(pt, clump_center);
            let final_ao = (ao * ao_boost).clamp(0.20, 1.0);
            let ao_tier = (final_ao * 3.0).round() as u8;
            let alpha = encode_card_alpha(cell, corner as u8, ao_tier);
            idx[corner] = self.push_vertex(pt, n, true, shade, final_ao, alpha);
        }
        self.mesh.indices.extend([
            idx[0], idx[1], idx[4], idx[1], idx[2], idx[4], idx[2], idx[3], idx[4], idx[3], idx[0],
            idx[4],
        ]);
    }

    /// Emits a 2-triangle alpha-tested card (used for LOD 1, core cards, and spire leaders).
    #[allow(clippy::too_many_arguments)]
    fn emit_flat_card(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        clump_center: Vec3,
        cell: u8,
        shade: f32,
        ao_boost: f32,
    ) {
        let pts = [p0, p1, p2, p3];
        let mut idx = [0u32; 4];
        for (corner, &pt) in pts.iter().enumerate() {
            let (n, ao) = self.canopy_normal_and_ao(pt, clump_center);
            let final_ao = (ao * ao_boost).clamp(0.20, 1.0);
            let ao_tier = (final_ao * 3.0).round() as u8;
            let alpha = encode_card_alpha(cell, corner as u8, ao_tier);
            idx[corner] = self.push_vertex(pt, n, true, shade, final_ao, alpha);
        }
        self.mesh
            .indices
            .extend([idx[0], idx[1], idx[2], idx[0], idx[2], idx[3]]);
    }

    fn tube(&mut self, path: &[(Vec3, f32)], sides: usize, shade: f32) {
        if path.len() < 2 {
            return;
        }
        let mut ring_indices: Vec<Vec<u32>> = Vec::with_capacity(path.len());
        for (i, &(centre, radius)) in path.iter().enumerate() {
            let previous = path[i.saturating_sub(1)].0;
            let next = path[(i + 1).min(path.len() - 1)].0;
            let tangent = (next - previous).normalize_or_zero();
            let reference = if tangent.x.abs() > 0.9 {
                Vec3::Z
            } else {
                Vec3::X
            };
            let u = tangent.cross(reference).normalize();
            let v = tangent.cross(u);
            let height_ao =
                (0.45 + 0.55 * (centre.y / self.height.max(0.1)).clamp(0.0, 1.0)).min(1.0);
            let mut ring = Vec::with_capacity(sides);
            for j in 0..sides {
                let angle = TAU * j as f32 / sides as f32 + self.phase;
                let dir = u * angle.cos() + v * angle.sin();
                let mut p = centre + dir * radius;
                p.y = p.y.max(0.0);
                ring.push(self.push_vertex(p, dir, false, shade, height_ao, 255));
            }
            ring_indices.push(ring);
        }
        for i in 0..path.len() - 1 {
            for j in 0..sides {
                let k = (j + 1) % sides;
                let a = ring_indices[i][j];
                let b = ring_indices[i][k];
                let c = ring_indices[i + 1][k];
                let d = ring_indices[i + 1][j];
                let pa = Vec3::from_array(self.mesh.vertices[a as usize].pos);
                let pb = Vec3::from_array(self.mesh.vertices[b as usize].pos);
                let pc = Vec3::from_array(self.mesh.vertices[c as usize].pos);
                let outward = (pa + pb + pc) / 3.0 - (path[i].0 + path[i + 1].0) * 0.5;
                if (pb - pa).cross(pc - pa).dot(outward) >= 0.0 {
                    self.mesh.indices.extend([a, b, c, a, c, d]);
                } else {
                    self.mesh.indices.extend([a, c, b, a, d, c]);
                }
            }
        }
    }

    fn stem_at(&self, fraction: f32) -> Vec3 {
        let palm = self.profile.grammar == CrownGrammar::Palm;
        let pine = self.profile.grammar == CrownGrammar::Pine;
        let lean = if palm && self.profile.variant == 0 {
            0.21 * self.height
        } else if pine {
            0.22 * self.radius
        } else if self.forked_crown() {
            0.20 * self.radius
        } else {
            0.09 * self.radius
        };
        let direction = radial(self.phase + 0.5);
        let side = radial(self.phase + 2.1);
        let curve = if palm {
            fraction * fraction
        } else if pine {
            fraction + 0.42 * (fraction * PI * 1.9).sin()
        } else {
            fraction + 0.28 * (fraction * PI * 1.6).sin()
        };
        let sway = if pine {
            side * (self.radius * 0.09 * (fraction * PI * 2.4).sin())
        } else {
            Vec3::ZERO
        };
        direction * (lean * curve) + sway + Vec3::Y * (fraction * self.height)
    }

    fn stem(&mut self, top: f32) {
        let segments = [6, 4, 2][self.lod as usize];
        let sides = [8, 6, 4][self.lod as usize];
        let palm = self.profile.grammar == CrownGrammar::Palm;
        let baobab = self.profile.grammar == CrownGrammar::Baobab;
        let path = (0..=segments)
            .map(|i| {
                let t = i as f32 / segments as f32;
                let flare = (1.0 - t * 4.5).max(0.0) * if baobab { 0.16 } else { 0.50 };
                let taper = if palm {
                    0.94 - t * 0.28
                } else if baobab {
                    1.10 - t * 0.44
                } else if self.forked_crown() {
                    1.0 - t * 0.68
                } else {
                    1.0 - t * 0.84
                };
                (self.stem_at(t * top), self.trunk * (taper + flare))
            })
            .collect::<Vec<_>>();
        self.tube(&path, sides, 1.0);
        if self.lod == 0 && !palm {
            self.buttresses();
        }
    }

    fn buttresses(&mut self) {
        let count = if self.profile.grammar == CrownGrammar::Emergent {
            6
        } else {
            4
        };
        for i in 0..count {
            let direction = radial(self.phase + TAU * i as f32 / count as f32);
            let reach = self.trunk
                * if self.profile.grammar == CrownGrammar::Emergent {
                    3.0
                } else {
                    2.1
                };
            let path = [
                (direction * reach, self.trunk * 0.16),
                (
                    direction * (reach * 0.42) + Vec3::Y * (self.trunk * 0.7),
                    self.trunk * 0.34,
                ),
                (Vec3::Y * (self.trunk * 1.8), self.trunk * 0.24),
            ];
            self.tube(&path, 4, 0.94);
        }
    }

    /// Emits a primary limb from the curved trunk plus 2 secondary branches at LOD 0.
    fn branch(&mut self, end: Vec3, index: usize, fork: f32) {
        let start = self.stem_at(fork);
        let delta = end - start;
        let forked = self.forked_crown();
        let middle = start
            + Vec3::new(
                delta.x * 0.52,
                delta.y * if forked { 0.46 } else { 0.38 },
                delta.z * 0.52,
            );
        let thickness = self.trunk
            * (if forked { 0.52 } else { 0.40 }
                + hash01(index as u32 + self.profile.id as u32 * 19) * 0.10);
        let sides = [5, 4, 3][self.lod as usize];
        if self.lod == 2 {
            self.tube(&[(start, thickness), (end, thickness * 0.22)], sides, 0.96);
        } else {
            self.tube(
                &[
                    (start, thickness),
                    (middle, thickness * if forked { 0.70 } else { 0.62 }),
                    (end, thickness * 0.14),
                ],
                sides,
                0.96,
            );
        }
        if self.lod == 0 {
            let tangent = Vec3::new(-delta.z, 0.0, delta.x).normalize_or_zero();
            let twig_a = end + tangent * (self.radius * 0.18) + Vec3::Y * (self.height * 0.075);
            let twig_b = end - tangent * (self.radius * 0.16) + Vec3::Y * (self.height * 0.055);
            self.tube(
                &[
                    (middle.lerp(end, 0.50), thickness * 0.28),
                    (twig_a, thickness * 0.055),
                ],
                3,
                0.98,
            );
            self.tube(
                &[
                    (middle.lerp(end, 0.68), thickness * 0.22),
                    (twig_b, thickness * 0.048),
                ],
                3,
                0.98,
            );
        }
    }

    /// Emits cupped leaf-sprig cards around an outer Fibonacci broadleaf sub-clump
    /// (LOD 0 & LOD 1), or a sculpted organic volume (LOD 2).
    fn emit_broadleaf_subclump(
        &mut self,
        clump: Clump,
        clump_idx: usize,
        cell: u8,
        cards_per_clump: usize,
        card_radius_scale: f32,
    ) {
        if self.lod == 2 {
            self.emit_sculpted_clump_lod2(clump, clump_idx);
            return;
        }
        let seed_base = self.profile.id as u32 * 97 + clump_idx as u32 * 31 + self.lod as u32 * 7;
        let is_lod0 = self.lod == 0;
        let avg_r = (clump.radius.x + clump.radius.y + clump.radius.z) / 3.0;
        // Scale leaf-sprig cards to ~1.2–1.6 m diameter on a mature broadleaf, scaled
        // proportionally for compact trees (orchards/acacias) and wider for LOD 1.
        let crown_scale = (self.radius / 4.2).clamp(0.55, 1.30);
        let base_half = if is_lod0 {
            (0.62 * card_radius_scale * crown_scale).clamp(
                avg_r * 0.34 * card_radius_scale,
                avg_r * 0.72 * card_radius_scale,
            )
        } else {
            (0.82 * crown_scale).clamp(avg_r * 0.52, avg_r * 0.92)
        };

        let golden_angle = 2.399_963_2_f32;
        for i in 0..cards_per_clump {
            let s = seed_base + i as u32 * 13;
            let fi = (i as f32 + 0.5) / cards_per_clump as f32;
            let y_unit = 1.0 - 2.0 * fi;
            let ring_r = (1.0 - y_unit * y_unit).max(0.0).sqrt();
            let theta = clump.phase + i as f32 * golden_angle + (hash01(s) - 0.5) * 0.55;
            let dir = Vec3::new(theta.cos() * ring_r, y_unit, theta.sin() * ring_r);

            let radial_jitter = 0.54 + 0.42 * hash01(s + 1);
            let card_pos = clump.centre + dir * clump.radius * radial_jitter;
            let half_w = base_half * (0.86 + 0.30 * hash01(s + 2));
            let half_h = half_w * (0.88 + 0.24 * hash01(s + 3));

            let ref_up = if dir.y.abs() > 0.88 { Vec3::X } else { Vec3::Y };
            let t_right = dir.cross(ref_up).normalize_or_zero();
            let t_up = t_right.cross(dir).normalize_or_zero();
            let spin = hash01(s + 4) * TAU;
            let (ss, cs) = spin.sin_cos();
            let tilt = (hash01(s + 5) - 0.5) * 0.58;
            let right = (t_right * cs + t_up * ss + dir * tilt).normalize_or_zero();
            let up = (-t_right * ss + t_up * cs).normalize_or_zero();
            let shade = clump.shade * (0.86 + 0.24 * hash01(s + 6));

            if is_lod0 {
                self.emit_cupped_card(
                    card_pos,
                    right,
                    up,
                    half_w,
                    half_h,
                    clump.centre,
                    cell,
                    shade,
                    1.0,
                );
            } else {
                self.emit_flat_card(
                    card_pos - right * half_w - up * half_h,
                    card_pos + right * half_w - up * half_h,
                    card_pos + right * half_w + up * half_h,
                    card_pos - right * half_w + up * half_h,
                    clump.centre,
                    cell,
                    shade,
                    1.0,
                );
            }
        }
    }

    /// Emits 5 dark inner core cards (`ao = 0.40`) inside the broadleaf crown heart
    /// so trunks and branch forks never look hollow from underneath or side views.
    fn emit_broadleaf_inner_core(&mut self, base_frac: f32) {
        if self.lod == 2 {
            return;
        }
        let count = if self.lod == 0 { 5 } else { 3 };
        let crown_h = self.height * (1.0 - base_frac);
        let core_w = self.radius * 0.54;
        let core_h = crown_h * 0.34;
        for k in 0..count {
            let ang = self.phase + k as f32 * (PI / count as f32);
            let right = radial(ang);
            let y_frac = base_frac + (1.0 - base_frac) * (0.34 + 0.28 * (k % 2) as f32);
            let c = self.stem_at(y_frac) + right * (self.radius * 0.10 * ((k % 3) as f32 - 1.0));
            self.emit_flat_card(
                c - right * core_w - Vec3::Y * core_h,
                c + right * core_w - Vec3::Y * core_h,
                c + right * core_w + Vec3::Y * core_h,
                c - right * core_w + Vec3::Y * core_h,
                self.crown_center,
                CELL_DENSE_CORE,
                0.74,
                0.40,
            );
        }
    }

    /// Compact organic lumpy sub-crown for distant chunk-baked LOD 2 trees.
    fn emit_sculpted_clump_lod2(&mut self, clump: Clump, clump_idx: usize) {
        let golden = (1.0 + 5.0_f32.sqrt()) / 2.0;
        let points = [
            Vec3::new(-1.0, golden, 0.0),
            Vec3::new(1.0, golden, 0.0),
            Vec3::new(-1.0, -golden, 0.0),
            Vec3::new(1.0, -golden, 0.0),
            Vec3::new(0.0, -1.0, golden),
            Vec3::new(0.0, 1.0, golden),
            Vec3::new(0.0, -1.0, -golden),
            Vec3::new(0.0, 1.0, -golden),
            Vec3::new(golden, 0.0, -1.0),
            Vec3::new(golden, 0.0, 1.0),
            Vec3::new(-golden, 0.0, -1.0),
            Vec3::new(-golden, 0.0, 1.0),
        ]
        .map(Vec3::normalize);
        let faces = [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        let (sin, cos) = clump.phase.sin_cos();
        let seed = self.profile.id as u32 * 53 + clump_idx as u32 * 29;
        let base_idx = self.mesh.vertices.len() as u32;
        for (vi, p) in points.iter().enumerate() {
            let h1 = hash01(seed + vi as u32 * 17);
            let h2 = hash01(seed + vi as u32 * 31 + 7);
            let lump = 0.72 + 0.50 * h1;
            let jitter = Vec3::new(
                (h2 - 0.5) * 0.24,
                (h1 - 0.5) * 0.20,
                (hash01(seed + vi as u32 * 43) - 0.5) * 0.24,
            );
            let rot = Vec3::new(p.x * cos - p.z * sin, p.y, p.x * sin + p.z * cos);
            let world = clump.centre + (rot * lump + jitter) * clump.radius;
            let (n, ao) = self.canopy_normal_and_ao(world, clump.centre);
            self.push_vertex(world, n, true, clump.shade * (0.86 + 0.24 * h1), ao, 255);
        }
        for [a, b, c] in faces {
            let pa = Vec3::from_array(self.mesh.vertices[(base_idx + a as u32) as usize].pos);
            let pb = Vec3::from_array(self.mesh.vertices[(base_idx + b as u32) as usize].pos);
            let pc = Vec3::from_array(self.mesh.vertices[(base_idx + c as u32) as usize].pos);
            let outward = (pa + pb + pc) / 3.0 - clump.centre;
            if (pb - pa).cross(pc - pa).dot(outward) >= 0.0 {
                self.mesh.indices.extend([
                    base_idx + a as u32,
                    base_idx + b as u32,
                    base_idx + c as u32,
                ]);
            } else {
                self.mesh.indices.extend([
                    base_idx + a as u32,
                    base_idx + c as u32,
                    base_idx + b as u32,
                ]);
            }
        }
    }

    fn broadleaf(&mut self) {
        if self.forked_crown() {
            self.forked_broadleaf();
            return;
        }
        let grammar = self.profile.grammar;
        let h = self.height;
        let r = self.radius;
        let base = self.profile.crown_base;
        let columnar = grammar == CrownGrammar::Columnar;
        let umbrella = grammar == CrownGrammar::Umbrella;
        let open = matches!(grammar, CrownGrammar::Open | CrownGrammar::Baobab);
        let weeping = grammar == CrownGrammar::Weeping;
        let crown_height = 1.0 - base;
        let fork = if columnar {
            0.24
        } else {
            (base * 0.80).clamp(0.22, 0.56)
        };
        self.stem(if columnar { 0.92 } else { 0.78 });

        let limb_count = if self.lod == 2 {
            4
        } else if columnar {
            5
        } else {
            6
        };
        let mut limb_tips = Vec::with_capacity(limb_count);
        for i in 0..limb_count {
            let seed = self.profile.id as u32 * 37 + i as u32 * 11;
            let phase =
                self.phase + TAU * i as f32 / limb_count as f32 + (hash01(seed) - 0.5) * 0.34;
            let t = i as f32 / limb_count as f32;
            let elevation = if columnar {
                base + crown_height * (0.20 + 0.56 * t)
            } else if umbrella {
                0.78 + 0.05 * (phase * 2.0).sin()
            } else {
                base + crown_height * (0.38 + 0.26 * hash01(seed + 7))
            };
            let offset = r * if columnar {
                0.28
            } else if umbrella {
                0.68
            } else if open {
                0.64
            } else {
                0.56
            };
            let tip = self.stem_at(elevation) + radial(phase) * offset;
            self.branch(tip - Vec3::Y * (h * 0.04), i, fork + t * 0.08);
            limb_tips.push((tip, phase));
        }

        let cell = self.foliage_cell();
        if self.lod == 2 {
            let mut clumps = vec![Clump {
                centre: self.stem_at(0.95 - crown_height * 0.16),
                radius: Vec3::new(
                    r * if columnar { 0.80 } else { 0.58 },
                    h * if umbrella { 0.14 } else { crown_height * 0.28 },
                    r * if columnar { 0.76 } else { 0.56 },
                ),
                phase: self.phase,
                shade: 1.04,
            }];
            for (i, &(tip, phase)) in limb_tips.iter().enumerate() {
                let seed = self.profile.id as u32 * 41 + i as u32 * 13;
                clumps.push(Clump {
                    centre: tip,
                    radius: Vec3::new(
                        r * if columnar { 0.62 } else { 0.52 },
                        h * if umbrella {
                            0.14
                        } else if weeping {
                            0.32
                        } else {
                            crown_height * 0.26
                        },
                        r * if columnar { 0.58 } else { 0.50 },
                    ),
                    phase,
                    shade: 0.94 + hash01(seed) * 0.10,
                });
            }
            for (idx, clump) in clumps.iter().enumerate() {
                self.emit_sculpted_clump_lod2(*clump, idx);
            }
            self.support_roots(&clumps);
            return;
        }

        self.emit_broadleaf_inner_core(base);

        // Outer Fibonacci sub-clumps (`11–12` at LOD 0, `9` at LOD 1) with +10% card radius.
        let subclump_count = if self.lod == 0 {
            if columnar { 11 } else { 12 }
        } else {
            9
        };
        let cards_per_clump = if self.lod == 0 {
            if columnar { 12 } else { 14 }
        } else {
            9
        };
        let golden_angle = 2.399_963_2_f32;
        let mut clumps = Vec::with_capacity(subclump_count);
        for i in 0..subclump_count {
            let s = self.profile.id as u32 * 67 + i as u32 * 19;
            let fi = (i as f32 + 0.5) / subclump_count as f32;
            let theta = self.phase + i as f32 * golden_angle + (hash01(s) - 0.5) * 0.40;
            let (centre, rad) = if columnar {
                let y_frac = base + crown_height * (0.06 + 0.90 * fi);
                let env = (1.0 - ((fi - 0.42).abs() / 0.58).powf(1.6)).clamp(0.32, 1.0);
                let c = self.stem_at(y_frac) + radial(theta) * (r * 0.30 * env);
                let cr = Vec3::new(r * 0.62 * env, h * crown_height * 0.15, r * 0.62 * env);
                (c, cr)
            } else if umbrella {
                let ring = fi.sqrt();
                let y_frac = 0.72 + 0.24 * (1.0 - ring * 0.65) + (hash01(s + 1) - 0.5) * 0.05;
                let c = self.stem_at(y_frac) + radial(theta) * (r * (0.20 + 0.68 * ring));
                let cr = Vec3::new(r * 0.36, h * 0.11, r * 0.36);
                (c, cr)
            } else {
                let y_u = 1.0 - 1.65 * fi; // bias slightly toward upper crown dome
                let ring_r = (1.0 - y_u * y_u).max(0.08).sqrt();
                let y_frac = (base + crown_height * (0.45 + 0.40 * y_u)).clamp(base + 0.06, 0.86);
                let spread = if open { 0.74 } else { 0.68 };
                let jitter = 0.80 + 0.30 * hash01(s + 1);
                let c = self.stem_at(y_frac) + radial(theta) * (r * spread * ring_r * jitter);
                let ry = if weeping {
                    h * crown_height * 0.26
                } else {
                    h * crown_height * 0.18
                };
                let cr = Vec3::new(r * 0.34, ry, r * 0.32);
                (c, cr)
            };
            clumps.push(Clump {
                centre,
                radius: rad,
                phase: theta,
                shade: 0.90 + 0.16 * hash01(s + 2),
            });
        }
        let card_scale = if self.lod == 0 { 1.10 } else { 1.0 };
        for (idx, clump) in clumps.iter().enumerate() {
            self.emit_broadleaf_subclump(*clump, idx, cell, cards_per_clump, card_scale);
        }
        self.support_roots(&clumps);
    }

    fn forked_crown(&self) -> bool {
        matches!(
            self.profile.grammar,
            CrownGrammar::Round | CrownGrammar::Spreading
        )
    }

    fn forked_broadleaf(&mut self) {
        let h = self.height;
        let r = self.radius;
        let base = (self.profile.crown_base - 0.06).clamp(0.24, 0.44);
        let crown_height = 1.0 - base;
        let spreading = self.profile.grammar == CrownGrammar::Spreading;
        let fork = (base * 0.92).clamp(0.22, 0.40);
        self.stem(0.76);

        // 6–7 curved primary limbs (each spawns 2 secondary branches at LOD 0).
        let limb_count = if self.lod == 2 {
            5
        } else if spreading {
            7
        } else {
            6
        };
        let mut limb_tips = Vec::with_capacity(limb_count);
        for i in 0..limb_count {
            let seed = self.profile.id as u32 * 37 + i as u32 * 11;
            let phase =
                self.phase + TAU * i as f32 / limb_count as f32 + (hash01(seed) - 0.5) * 0.42;
            let elev = base + crown_height * (0.28 + 0.34 * hash01(seed + 7));
            let reach = r * if spreading { 0.72 } else { 0.62 } * (0.86 + 0.24 * hash01(seed + 9));
            let tip = self.stem_at(elev) + radial(phase) * reach;
            self.branch(tip - Vec3::Y * (h * 0.04), i, fork + (i % 3) as f32 * 0.055);
            limb_tips.push((tip, phase));
        }

        let cell = self.foliage_cell();
        if self.lod == 2 {
            let mut clumps = vec![Clump {
                centre: self.stem_at(0.95 - crown_height * 0.22),
                radius: Vec3::new(r * 0.64, h * crown_height * 0.32, r * 0.60),
                phase: self.phase,
                shade: 1.04,
            }];
            for (i, &(tip, phase)) in limb_tips.iter().enumerate() {
                let seed = self.profile.id as u32 * 43 + i as u32 * 13;
                clumps.push(Clump {
                    centre: tip,
                    radius: Vec3::new(r * 0.50, h * crown_height * 0.26, r * 0.48),
                    phase,
                    shade: 0.94 + hash01(seed) * 0.10,
                });
            }
            for (idx, clump) in clumps.iter().enumerate() {
                self.emit_sculpted_clump_lod2(*clump, idx);
            }
            self.support_roots(&clumps);
            return;
        }

        // 5 dark inner core cards (`ao = 0.40`) prevent see-through trunk gaps.
        self.emit_broadleaf_inner_core(base);

        // 13–14 outer Fibonacci sub-clumps at LOD 0 (`10` at LOD 1) with +12% card radius
        // to preserve full volumetric silhouette with ~45% fewer close-up triangles.
        let subclump_count = if self.lod == 0 {
            if spreading { 14 } else { 13 }
        } else {
            10
        };
        let cards_per_clump = if self.lod == 0 { 14 } else { 10 };
        let golden_angle = 2.399_963_2_f32;
        let mut clumps = Vec::with_capacity(subclump_count);
        for i in 0..subclump_count {
            let s = self.profile.id as u32 * 73 + i as u32 * 23;
            let fi = (i as f32 + 0.5) / subclump_count as f32;
            let y_u = 1.0 - 1.72 * fi;
            let ring_r = (1.0 - y_u * y_u).max(0.06).sqrt();
            let theta = self.phase + i as f32 * golden_angle + (hash01(s) - 0.5) * 0.42;
            let y_frac = (base + crown_height * (0.44 + 0.40 * y_u)).clamp(base + 0.05, 0.86);
            let spread = if spreading { 0.76 } else { 0.68 };
            let r_jit = 0.76 + 0.30 * hash01(s + 1);
            let centre = self.stem_at(y_frac) + radial(theta) * (r * spread * ring_r * r_jit);
            let cr = Vec3::new(
                r * (0.32 + 0.08 * hash01(s + 2)),
                h * crown_height * (0.16 + 0.05 * hash01(s + 3)),
                r * (0.30 + 0.08 * hash01(s + 4)),
            );
            clumps.push(Clump {
                centre,
                radius: cr,
                phase: theta,
                shade: 0.90 + 0.16 * hash01(s + 5),
            });
        }
        let card_scale = if self.lod == 0 { 1.12 } else { 1.0 };
        for (idx, clump) in clumps.iter().enumerate() {
            self.emit_broadleaf_subclump(*clump, idx, cell, cards_per_clump, card_scale);
        }
        self.support_roots(&clumps);
    }

    /// Dedicated Scots / Ponderosa pine builder: tall sinuous bare lower trunk
    /// (`crown_base = 0.46..0.58`) with short deadwood stubs, branching into
    /// `10–12` tiered upward-and-outward whorls carrying flattened horizontal
    /// needle-tuft pads (`CELL_PINE`).
    fn pine(&mut self) {
        let base = self.profile.crown_base.clamp(0.46, 0.58);
        self.stem(0.90);

        if self.lod == 2 {
            // Compact irregular flat-topped pine crown pads (opaque `rgba[3] == 255`).
            let h = self.height;
            let r = self.radius;
            let crown_h = 1.0 - base;
            let pads = [
                (0.94, 0.0, 0.0, 0.68, 0.16),
                (base + crown_h * 0.72, 0.58, 0.25, 0.54, 0.14),
                (base + crown_h * 0.54, -0.62, 0.18, 0.52, 0.14),
                (base + crown_h * 0.40, 0.20, -0.58, 0.50, 0.13),
                (base + crown_h * 0.22, -0.35, -0.45, 0.46, 0.12),
            ];
            for (idx, (y_frac, ox, oz, rw, rh)) in pads.into_iter().enumerate() {
                let c = self.stem_at(y_frac) + Vec3::new(r * ox, 0.0, r * oz);
                if idx > 0 {
                    self.branch(
                        c - Vec3::Y * (h * 0.04),
                        idx,
                        (y_frac - 0.14).max(base * 0.85),
                    );
                }
                self.emit_sculpted_clump_lod2(
                    Clump {
                        centre: c,
                        radius: Vec3::new(r * rw, h * rh, r * rw * 0.92),
                        phase: self.phase + idx as f32 * 1.1,
                        shade: 0.90 + idx as f32 * 0.03,
                    },
                    idx,
                );
            }
            return;
        }

        let seed_base = self.profile.id as u32 * 89 + self.lod as u32 * 17;
        // Short lower deadwood stubs below the living crown at LOD 0.
        if self.lod == 0 {
            for i in 0..4 {
                let s = seed_base + i * 19;
                let y_frac = base * (0.48 + 0.44 * (i as f32 / 3.0));
                let ang = self.phase + i as f32 * 2.399_963_2 + hash01(s) * 0.5;
                let start = self.stem_at(y_frac);
                let stub_len = self.radius * (0.24 + 0.16 * hash01(s + 1));
                let end = start + radial(ang) * stub_len - Vec3::Y * (stub_len * 0.28);
                self.tube(
                    &[(start, self.trunk * 0.24), (end, self.trunk * 0.06)],
                    3,
                    0.86,
                );
            }
        }

        // 11 tiered upward-and-outward whorls (LOD 0) / 7 (LOD 1) carrying flattened
        // horizontal needle-tuft pads (`CELL_PINE`).
        let whorls = if self.lod == 0 { 11usize } else { 7usize };
        let golden_angle = 2.399_963_2_f32;
        for w in 0..whorls {
            let t = w as f32 / (whorls - 1).max(1) as f32;
            let s = seed_base + 100 + w as u32 * 31;
            let y_frac = base + (0.94 - base) * t;
            // Broad irregular flat-topped pine crown envelope: widest at upper-mid crown.
            let env = (0.56 + 0.46 * (t * PI * 0.82).sin()).min(1.0) * (1.0 - 0.34 * t * t);
            let ang = self.phase + w as f32 * golden_angle + (hash01(s) - 0.5) * 0.35;
            let dir = radial(ang);
            let reach = self.radius * env * (0.82 + 0.28 * hash01(s + 1));
            let rise = self.height * (0.045 + 0.055 * t);
            let limb_start = self.stem_at((y_frac - 0.06).max(base * 0.86));
            let limb_end = self.stem_at(y_frac) + dir * reach + Vec3::Y * rise;
            let limb_mid = limb_start.lerp(limb_end, 0.55) - Vec3::Y * (self.height * 0.018);
            let limb_r = self.trunk * (0.34 - 0.14 * t);
            self.tube(
                &[
                    (limb_start, limb_r),
                    (limb_mid, limb_r * 0.65),
                    (limb_end, limb_r * 0.16),
                ],
                if self.lod == 0 { 4 } else { 3 },
                0.96,
            );

            // Emit 3–4 flattened horizontal needle-tuft pads per whorl limb.
            let pads = if self.lod == 0 { 4usize } else { 3usize };
            let side = Vec3::new(-dir.z, 0.0, dir.x);
            for p in 0..pads {
                let ps = s + 17 + p as u32 * 11;
                let along = 0.55 + 0.50 * (p as f32 / pads as f32);
                let lat = (hash01(ps) - 0.5) * self.radius * 0.42;
                let y_jit = (hash01(ps + 1) - 0.5) * self.height * 0.04;
                let pad_pos = limb_start.lerp(limb_end, along) + side * lat + Vec3::Y * y_jit;
                let half_w = self.radius * (0.28 + 0.14 * hash01(ps + 2));
                let half_d = half_w * (0.82 + 0.26 * hash01(ps + 3));

                // Nearly horizontal orientation with slight organic tilt so tufts read
                // as layered flat pine pads from both eye level and aerial views.
                let pad_ang = ang + hash01(ps + 4) * TAU;
                let tilt_u = (hash01(ps + 5) - 0.5) * 0.34;
                let tilt_v = (hash01(ps + 6) - 0.5) * 0.34;
                let right = (radial(pad_ang) + Vec3::Y * tilt_u).normalize();
                let fwd = (radial(pad_ang + PI * 0.5) + Vec3::Y * tilt_v).normalize();
                let shade = 0.86 + 0.20 * t + (hash01(ps + 7) - 0.5) * 0.10;
                if self.lod == 0 {
                    self.emit_cupped_card(
                        pad_pos, right, fwd, half_w, half_d, limb_end, CELL_PINE, shade, 1.0,
                    );
                } else {
                    self.emit_flat_card(
                        pad_pos - right * half_w - fwd * half_d,
                        pad_pos + right * half_w - fwd * half_d,
                        pad_pos + right * half_w + fwd * half_d,
                        pad_pos - right * half_w + fwd * half_d,
                        limb_end,
                        CELL_PINE,
                        shade,
                        1.0,
                    );
                }
            }
        }

        // Top crown cap pads + 3 dark inner core cards.
        let top_c = self.stem_at(0.95);
        for k in 0..3 {
            let ang = self.phase + k as f32 * (TAU / 3.0);
            let right = radial(ang);
            let fwd = radial(ang + PI * 0.5);
            let hw = self.radius * 0.44;
            if self.lod == 0 {
                self.emit_cupped_card(
                    top_c + right * (hw * 0.35),
                    right,
                    fwd,
                    hw,
                    hw * 0.90,
                    top_c,
                    CELL_PINE,
                    1.04,
                    1.0,
                );
            } else {
                self.emit_flat_card(
                    top_c - right * hw - fwd * hw,
                    top_c + right * hw - fwd * hw,
                    top_c + right * hw + fwd * hw,
                    top_c - right * hw + fwd * hw,
                    top_c,
                    CELL_PINE,
                    1.02,
                    1.0,
                );
            }
        }
        let core_c = self.stem_at(base + (1.0 - base) * 0.52);
        let core_w = self.radius * 0.46;
        let core_h = self.height * (1.0 - base) * 0.28;
        for k in 0..3 {
            let right = radial(self.phase + k as f32 * (PI / 3.0));
            self.emit_flat_card(
                core_c - right * core_w - Vec3::Y * core_h,
                core_c + right * core_w - Vec3::Y * core_h,
                core_c + right * core_w + Vec3::Y * core_h,
                core_c - right * core_w + Vec3::Y * core_h,
                core_c,
                CELL_DENSE_CORE,
                0.72,
                0.44,
            );
        }
    }

    fn support_roots(&mut self, clumps: &[Clump]) {
        let count = match self.profile.root_style {
            RootStyle::None => return,
            RootStyle::Banyan => [5, 3, 2][self.lod as usize],
            RootStyle::Mangrove => [6, 4, 3][self.lod as usize],
        };
        if clumps.len() < 2 {
            return;
        }
        for i in 0..count {
            let direction = radial(self.phase + TAU * i as f32 / count as f32);
            let radius = self.trunk * 0.19;
            let path = if self.profile.root_style == RootStyle::Banyan {
                let top = clumps[1 + i % (clumps.len() - 1)].centre;
                [
                    (Vec3::new(top.x * 0.92, 0.0, top.z * 0.92), radius * 1.25),
                    (top, radius),
                ]
            } else {
                [
                    (direction * self.trunk * 3.6, radius * 0.55),
                    (
                        self.stem_at(0.17) + direction * self.trunk * 0.7,
                        radius * 1.9,
                    ),
                ]
            };
            self.tube(&path, if self.lod == 2 { 3 } else { 5 }, 0.95);
        }
    }

    /// Emits a 3-segment curved V-roof drooping needle bough spray (LOD 0: 3 chained
    /// overlapping cupped V-roof bough segments = 12 tris, zero awkward vertical cross-drape;
    /// LOD 1: 1 cupped V-roof segment = 4 tris) mapped to `CELL_SPRUCE`.
    #[allow(clippy::too_many_arguments)]
    fn emit_bough_spray(
        &mut self,
        origin: Vec3,
        dir: Vec3,
        length: f32,
        half_width: f32,
        droop: f32,
        tip_lift: f32,
        tier_frac: f32,
        shade: f32,
    ) {
        let side = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
        let roof_drop = half_width * 0.34;

        let sample_spine = |t: f32| {
            let y_sag = -droop * (t * 0.85 + 0.30 * (t * PI * 0.70).sin()) + tip_lift * t * t * t;
            origin + dir * (length * t) + Vec3::Y * y_sag
        };

        let emit_segment = |this: &mut Self, ta: f32, tb: f32, wa_mul: f32, wb_mul: f32| {
            let tm = 0.5 * (ta + tb);
            let sa = sample_spine(ta);
            let sm = sample_spine(tm);
            let sb = sample_spine(tb);
            let wa = half_width * wa_mul;
            let wb = half_width * wb_mul;
            let pitch = roof_drop * (0.55 + 0.45 * (1.0 - tm));

            let make_v = |b: &mut Self, p: Vec3, radial_t: f32, corner: u8| {
                let out = (dir * 0.74 + Vec3::Y * (0.48 + 0.24 * tier_frac)).normalize();
                let ao = ((0.26 + 0.74 * radial_t) * (0.54 + 0.46 * tier_frac)).clamp(0.20, 1.0);
                let ao_tier = (ao * 3.0).round() as u8;
                b.push_vertex(
                    p,
                    out,
                    true,
                    shade,
                    ao,
                    encode_card_alpha(CELL_SPRUCE, corner, ao_tier),
                )
            };

            let l0 = make_v(
                this,
                sa - side * wa - Vec3::Y * (pitch * 0.55),
                ta.max(0.12),
                0,
            );
            let r0 = make_v(
                this,
                sa + side * wa - Vec3::Y * (pitch * 0.55),
                ta.max(0.12),
                1,
            );
            let r2 = make_v(this, sb + side * wb - Vec3::Y * (pitch * 0.25), tb, 2);
            let l2 = make_v(this, sb - side * wb - Vec3::Y * (pitch * 0.25), tb, 3);
            let cm = make_v(this, sm + Vec3::Y * (pitch * 0.48), tm, 4);
            this.mesh
                .indices
                .extend([l0, r0, cm, r0, r2, cm, r2, l2, cm, l2, l0, cm]);
        };

        if self.lod == 0 {
            // 2-segment curved drooping V-roof bough spray along the full arched spine
            // (preserves full bough droop and radius with 33% fewer triangles per spray).
            emit_segment(self, 0.00, 0.62, 0.78, 1.00);
            emit_segment(self, 0.44, 1.00, 0.92, 0.44);
        } else {
            emit_segment(self, 0.00, 1.00, 0.84, 0.48);
        }
    }

    fn conifer(&mut self) {
        // Terminate the trunk inside the upper bough whorls and inner core cards
        // (`<= 0.76 * height`) so bare wood spikes never poke above conifer tops.
        self.stem(0.75);
        if self.lod == 2 {
            self.conifer_lod2();
            return;
        }
        let base = self.profile.crown_base;
        // 19–21 irregular whorls at LOD 0 (`14` at LOD 1) with golden-angle spiral
        // and 15% natural mid-crown whorl dropout, extending organically to `0.945 H`.
        let whorls = if self.lod == 0 {
            if self.profile.id == TreeProfileId::Redwood {
                21
            } else if self.profile.id == TreeProfileId::Cedar {
                20
            } else {
                19
            }
        } else {
            14
        };
        let seed_base = self.profile.id as u32 * 71 + self.lod as u32 * 13;
        let golden_angle = 2.399_963_2_f32;

        for w in 0..whorls {
            let t = w as f32 / (whorls - 1).max(1) as f32;
            let ws = seed_base + w as u32 * 41;
            // 15% natural whorl dropout in mid-crown (never drop bottom 2 or top 3 whorls).
            if w >= 2 && w + 3 < whorls && hash01(ws + 99) < 0.15 {
                continue;
            }
            let y_frac = base + (0.945 - base) * t;
            // Taper smoothly from full skirt radius down toward `0.14 * radius` at the apex.
            let whorl_r = self.radius * (1.0 - t * 0.91).powf(0.82);
            let upper = ((t - 0.65) / 0.35).clamp(0.0, 1.0);
            let boughs = if self.lod == 0 {
                if t < 0.55 { 5 } else { 4 }
            } else if t < 0.55 {
                4
            } else {
                3
            };
            let whorl_phase = self.phase + w as f32 * golden_angle + (hash01(ws + 7) - 0.5) * 0.28;
            for b in 0..boughs {
                let s = ws + b as u32 * 11;
                let ang = whorl_phase + TAU * b as f32 / boughs as f32 + (hash01(s) - 0.5) * 0.44;
                let dir = radial(ang);
                let len = whorl_r * (0.84 + 0.34 * hash01(s + 1));
                let y_off = (hash01(s + 2) - 0.5) * (self.height * 0.022 * (1.0 - 0.55 * upper));
                let radial_inset = self.trunk * 0.18 * (1.0 - 0.85 * t);
                let origin = self.stem_at(y_frac) + Vec3::Y * y_off + dir * radial_inset;
                let min_half_w = self.radius * (0.20 - 0.10 * t);
                let half_w = (len * (0.60 + 0.18 * (1.0 - t))).max(min_half_w);
                // Lower boughs sweep down under weight; upper boughs flatten and lift gently
                // toward the leader so the crown apex reads as a feathery spire of needle sprays.
                let droop = (len * (0.46 - 0.42 * t) + self.height * 0.042 * (1.0 - t).powf(1.35))
                    * (0.86 + 0.28 * hash01(s + 3));
                let max_lift = (self.height * 0.985 - origin.y).max(0.0);
                let tip_lift = (len * (0.14 + 0.34 * t + 0.32 * upper * upper)).min(max_lift);
                let shade = 0.82 + 0.24 * t + (hash01(s + 4) - 0.5) * 0.14;
                self.emit_bough_spray(origin, dir, len, half_w, droop, tip_lift, t, shade);
            }
        }

        // Dedicated feathery apex leader using `CELL_SPRUCE_TOP` (atlas cell 7):
        // 4 crossed centered spire cards at 45 deg increments from `0.76 H..0.99 H`
        // (capped at `<= 1.00 H`) whose top tip vertices pull tightly together so
        // close-up conifers have an organic feathered spire without solid cone geometry
        // or a forked/split spike silhouette.
        let apex_base = self.stem_at(0.76);
        let mut apex_top = self.stem_at(0.99);
        apex_top.y = apex_top.y.min(self.height);
        let apex_w = self.radius * 0.36;
        let tip_w = (apex_w * 0.05).min(0.06);
        let apex_clump = apex_base.lerp(apex_top, 0.5);
        for k in 0..4 {
            let ang = self.phase + k as f32 * (PI * 0.25);
            let right = radial(ang);
            let shade = 0.98 + 0.08 * hash01(seed_base + 500 + k as u32);
            self.emit_tapered_spire_card(
                apex_base - right * apex_w,
                apex_base + right * apex_w,
                apex_top + right * tip_w,
                apex_top - right * tip_w,
                apex_clump,
                CELL_SPRUCE_TOP,
                shade,
                0.96,
            );
        }

        // 2 staggered secondary upper-leader tufts (`0.84 H..0.98 H`) bisecting the
        // primary spire planes with slight base lean for dense coverage from side,
        // 45 deg, and top-down angles while converging tightly at the apex tip.
        for k in 0..2 {
            let ts = seed_base + 540 + k as u32 * 13;
            let base_frac = 0.835 + 0.018 * k as f32;
            let top_frac = 0.976 + 0.008 * k as f32;
            let ang = self.phase + PI * 0.125 + k as f32 * (PI * 0.5);
            let right = radial(ang);
            let tilt_dir = radial(ang + PI * 0.5);
            let base_shift = tilt_dir * (self.radius * 0.045 * if k == 0 { 1.0 } else { -1.0 });
            let tuft_base = self.stem_at(base_frac) + base_shift;
            let mut tuft_top = self.stem_at(top_frac);
            tuft_top.y = tuft_top.y.min(self.height);
            let tuft_w = self.radius * (0.26 + 0.04 * hash01(ts));
            let tuft_tip_w = (tuft_w * 0.05).min(0.05);
            let tuft_clump = tuft_base.lerp(tuft_top, 0.5);
            let shade = 0.96 + 0.10 * hash01(ts + 1);
            self.emit_tapered_spire_card(
                tuft_base - right * tuft_w,
                tuft_base + right * tuft_w,
                tuft_top + right * tuft_tip_w,
                tuft_top - right * tuft_tip_w,
                tuft_clump,
                CELL_SPRUCE_TOP,
                shade,
                0.98,
            );
        }

        // 3 dark inner core cards from `crown_base..0.85 H` (`ao = 0.42`) so trunks never look hollow.
        let core_bot = self.stem_at(base);
        let core_top = self.stem_at(0.85);
        let core_w_bot = self.radius * 0.54;
        let core_w_top = self.radius * 0.16;
        for k in 0..3 {
            let ang = self.phase + k as f32 * (PI / 3.0) + 0.52;
            let right = radial(ang);
            self.emit_tapered_spire_card(
                core_bot - right * core_w_bot,
                core_bot + right * core_w_bot,
                core_top + right * core_w_top,
                core_top - right * core_w_top,
                self.crown_center,
                CELL_SPRUCE_TOP,
                0.72,
                0.42,
            );
        }
    }

    /// Irregular ragged multi-tier conifer crown for distant chunk-baked LOD 2 trees.
    fn conifer_lod2(&mut self) {
        let base = self.profile.crown_base;
        let tiers = 5usize;
        let sides = 8usize;
        let seed_base = self.profile.id as u32 * 83;
        for tier in 0..tiers {
            let t = tier as f32 / tiers as f32;
            let y = self.height * (base + (0.93 - base) * t);
            let r_base = self.radius * (1.0 - t * 0.85).powf(0.84);
            let tier_h = if tier + 1 == tiers {
                self.height * 1.00 - y
            } else {
                self.height * (0.28 - 0.13 * t)
            };
            let centre = self.stem_at(y / self.height);
            let top = centre + Vec3::Y * tier_h;
            let phase = self.phase + tier as f32 * 0.93;
            let shade = 0.86 + 0.18 * t;
            let top_ao = (0.62 + 0.38 * t).clamp(0.45, 1.0);
            let top_idx = self.push_vertex(top, Vec3::Y, true, shade * 1.05, top_ao, 255);
            let bot_idx = self.push_vertex(
                centre + Vec3::Y * (tier_h * 0.12),
                -Vec3::Y,
                true,
                shade * 0.58,
                0.28,
                255,
            );
            let mut ring = Vec::with_capacity(sides);
            for j in 0..sides {
                let s = seed_base + tier as u32 * 19 + j as u32 * 5;
                let angle = phase + TAU * j as f32 / sides as f32;
                let notch = if j % 2 == 0 {
                    0.96 + 0.16 * hash01(s)
                } else {
                    0.66 + 0.14 * hash01(s)
                };
                let droop = if j % 2 == 0 {
                    -tier_h * 0.08
                } else {
                    tier_h * 0.14
                };
                let dir = radial(angle);
                let p = centre + dir * (r_base * notch) + Vec3::Y * droop;
                let n = (dir * 0.80 + Vec3::Y * 0.60).normalize();
                let ao = (0.42 + 0.58 * t) * if j % 2 == 0 { 1.0 } else { 0.72 };
                ring.push(self.push_vertex(p, n, true, shade, ao, 255));
            }
            for j in 0..sides {
                let next = (j + 1) % sides;
                let a = ring[j];
                let b = ring[next];
                let pa = Vec3::from_array(self.mesh.vertices[a as usize].pos);
                let pb = Vec3::from_array(self.mesh.vertices[b as usize].pos);
                let outward = (pa + pb) * 0.5 - centre + Vec3::Y * 0.5;
                if (pa - top).cross(pb - top).dot(outward) >= 0.0 {
                    self.mesh.indices.extend([top_idx, a, b]);
                    self.mesh.indices.extend([bot_idx, b, a]);
                } else {
                    self.mesh.indices.extend([top_idx, b, a]);
                    self.mesh.indices.extend([bot_idx, a, b]);
                }
            }
        }
    }

    fn palm(&mut self) {
        let crown_base = [0.75, 0.78, 0.78, 0.81][self.profile.variant as usize];
        self.stem(crown_base);
        let centre = self.stem_at(crown_base);
        let count = if self.profile.variant == 1 { 11 } else { 9 };
        let use_cards = self.lod < 2;
        for i in 0..count {
            let angle = self.phase + TAU * i as f32 / count as f32;
            let direction = radial(angle);
            let side = radial(angle + PI * 0.5);
            let rise = self.height
                * ([0.30, 0.27, 0.25, 0.235][self.profile.variant as usize]
                    + 0.035 * (i as f32 * 2.1).sin());
            let droop = if self.profile.variant == 1 {
                0.12
            } else {
                0.19
            };
            let length = self.radius * (1.06 + 0.10 * (i as f32 * 1.7).cos());
            let half_w = length * 0.26;
            let shade = 0.94 + (i % 3) as f32 * 0.04;

            if use_cards {
                let s0 = centre;
                let s1 = centre
                    + direction * (length * 0.52)
                    + Vec3::Y * (rise * (PI * 0.48).sin() - self.height * droop * 0.27);
                let s2 =
                    centre + direction * length + Vec3::Y * (rise * 0.25 - self.height * droop);
                let v = |this: &mut Self, p: Vec3, radial_t: f32, corner: u8| {
                    let n = (direction * 0.45 + Vec3::Y * 0.89).normalize();
                    let ao = 0.48 + 0.52 * radial_t;
                    this.push_vertex(
                        p,
                        n,
                        true,
                        shade,
                        ao,
                        encode_card_alpha(CELL_PALM, corner, (ao * 3.0).round() as u8),
                    )
                };
                let l0 = v(self, s0 - side * (half_w * 0.55), 0.15, 0);
                let r0 = v(self, s0 + side * (half_w * 0.55), 0.15, 1);
                let r2 = v(
                    self,
                    s2 + side * (half_w * 0.65) - Vec3::Y * (half_w * 0.28),
                    1.0,
                    2,
                );
                let l2 = v(
                    self,
                    s2 - side * (half_w * 0.65) - Vec3::Y * (half_w * 0.28),
                    1.0,
                    3,
                );
                let cm = v(self, s1 + Vec3::Y * (half_w * 0.22), 0.65, 4);
                self.mesh
                    .indices
                    .extend([l0, r0, cm, r0, r2, cm, r2, l2, cm, l2, l0, cm]);
            } else {
                let segments = 2usize;
                let width = length * 0.18;
                let height = self.height;
                let section = |j: usize| {
                    let t = j as f32 / segments as f32;
                    let p = centre
                        + direction * (length * t)
                        + Vec3::Y * (rise * (PI * t * 0.92).sin() - height * droop * t * t);
                    let w = width * (PI * t).sin().max(0.0).powf(0.72);
                    let fold = w * 0.20;
                    [
                        p - side * w - Vec3::Y * fold,
                        p + Vec3::Y * fold,
                        p + side * w - Vec3::Y * fold,
                    ]
                };
                for j in 0..segments {
                    let a = section(j);
                    let b = section(j + 1);
                    let n = (direction * 0.35 + Vec3::Y * 0.94).normalize();
                    for k in 0..2 {
                        let ia = self.push_vertex(a[k], n, true, shade, 0.78, 255);
                        let ib = self.push_vertex(b[k], n, true, shade, 0.92, 255);
                        let ic = self.push_vertex(b[k + 1], n, true, shade, 0.92, 255);
                        let id = self.push_vertex(a[k + 1], n, true, shade, 0.78, 255);
                        self.mesh.indices.extend([ia, ib, ic, ia, ic, id]);
                        self.mesh.indices.extend([ia, ic, ib, ia, id, ic]);
                    }
                }
            }
        }
    }
}

/// Build a reusable tree in metres, with LOD 0 finest and LOD 2 coarsest.
pub fn build_tree_mesh(profile: TreeProfileId, lod: u8) -> NearTreeMesh {
    let mesh = canonical_mesh(profile, lod);
    NearTreeMesh {
        mesh: mesh.mesh.clone(),
        height_m: mesh.height_m,
        radius_m: mesh.radius_m,
    }
}

pub(crate) fn canonical_mesh(profile: TreeProfileId, lod: u8) -> &'static NearTreeMesh {
    canonical_geometry(profile, lod)
}

pub(crate) fn canonical_height(profile: TreeProfileId) -> f32 {
    canonical_geometry(profile, 0).height_m
}

fn canonical_geometry(profile: TreeProfileId, lod: u8) -> &'static NearTreeMesh {
    type Geometry = std::sync::OnceLock<NearTreeMesh>;
    static SHAPES: std::sync::OnceLock<Vec<[Geometry; 3]>> = std::sync::OnceLock::new();
    let shapes = SHAPES.get_or_init(|| {
        crate::vegetation::TREE_PROFILES
            .iter()
            .map(|_| std::array::from_fn(|_| Geometry::new()))
            .collect()
    });
    shapes[profile as usize][usize::from(lod.min(2))]
        .get_or_init(|| build_tree_geometry(profile, lod))
}

fn build_tree_geometry(profile: TreeProfileId, lod: u8) -> NearTreeMesh {
    let profile = tree_profile(profile);
    let height = (profile.height_m[0] + profile.height_m[1]) * 0.5;
    let radius = height * (profile.radius_ratio[0] + profile.radius_ratio[1]) * 0.5;
    let (bark, leaves) = palette(profile);
    let crown_mid_y = height * (profile.crown_base + (1.0 - profile.crown_base) * 0.54);
    let crown_half_h = (height * (1.0 - profile.crown_base) * 0.52).max(0.5);
    let mut builder = Builder {
        mesh: MeshBuffers::default(),
        profile,
        lod: lod.min(2),
        height,
        radius,
        trunk: height
            * profile.trunk_ratio
            * if matches!(
                profile.grammar,
                CrownGrammar::Baobab | CrownGrammar::Round | CrownGrammar::Spreading
            ) {
                1.0
            } else {
                0.78
            },
        phase: hash01(profile.id as u32 * 43 + 17) * TAU,
        bark,
        leaves,
        crown_center: Vec3::new(0.0, crown_mid_y, 0.0),
        crown_radii: Vec3::new(radius.max(0.5), crown_half_h, radius.max(0.5)),
    };
    match profile.grammar {
        CrownGrammar::Cone => builder.conifer(),
        CrownGrammar::Pine => builder.pine(),
        CrownGrammar::Palm => builder.palm(),
        _ => builder.broadleaf(),
    }
    let height_m = builder
        .mesh
        .vertices
        .iter()
        .map(|v| v.pos[1])
        .fold(0.0, f32::max);
    let radius_m = builder
        .mesh
        .vertices
        .iter()
        .map(|v| v.pos[0].hypot(v.pos[2]))
        .fold(0.0, f32::max);
    NearTreeMesh {
        mesh: builder.mesh,
        height_m,
        radius_m,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vegetation::TREE_PROFILES;

    #[test]
    fn all_profiles_are_bounded_deterministic_volumetric_meshes() {
        for profile in TREE_PROFILES {
            let fine = build_tree_mesh(profile.id, 0);
            for lod in 0..=2 {
                let tree = build_tree_mesh(profile.id, lod);
                let repeated = build_tree_mesh(profile.id, lod);
                assert_eq!(
                    tree.mesh.vertices, repeated.mesh.vertices,
                    "{} LOD {lod}",
                    profile.name
                );
                assert_eq!(tree.mesh.indices, repeated.mesh.indices);
                assert!(
                    tree.height_m > profile.height_m[0] * 0.65
                        && tree.height_m < profile.height_m[1] * 1.35,
                    "{}: height {}",
                    profile.name,
                    tree.height_m
                );
                assert!(tree.radius_m > 0.5 && tree.radius_m.is_finite());
                let triangles = tree.mesh.indices.len() / 3;
                assert!(
                    triangles > 20 && triangles <= [3000, 1000, 300][lod as usize],
                    "{}: LOD {lod} has {triangles} triangles",
                    profile.name
                );
                let mut trunk = false;
                let mut foliage = false;
                for vertex in &tree.mesh.vertices {
                    assert!(vertex.pos.into_iter().all(f32::is_finite));
                    assert!(vertex.pos[1] >= 0.0 && vertex.pos[1] <= tree.height_m + 1e-4);
                    assert!(vertex.pos[0].hypot(vertex.pos[2]) <= tree.radius_m + 1e-4);
                    assert!(
                        vertex.face_ao > u16::MAX as u32,
                        "volumetric normal is missing"
                    );
                    let normal = Vec3::from_array(
                        vearth_core::mesh::decode_surface_normal(vertex.face_ao).unwrap(),
                    );
                    assert!(normal.is_finite() && (normal.length() - 1.0).abs() < 0.05);
                    let material = ((vertex.face_ao >> 5) & 255) as u8;
                    trunk |= material == crate::material::TRUNK;
                    foliage |= material == crate::material::foliage(profile.foliage);
                    assert!(
                        material == crate::material::TRUNK
                            || material == crate::material::foliage(profile.foliage)
                    );
                    if lod == 2 {
                        assert_eq!(
                            vertex.rgba[3], 255,
                            "LOD 2 chunk-baked vertices stay opaque"
                        );
                    } else if material == crate::material::foliage(profile.foliage) {
                        assert!(
                            vertex.rgba[3] < 255,
                            "{}: LOD {lod} foliage vertex must use alpha-tested cards (no opaque cones)",
                            profile.name
                        );
                    }
                }
                assert!(trunk && foliage);
                for triangle in tree.mesh.indices.chunks_exact(3) {
                    for &index in triangle {
                        assert!((index as usize) < tree.mesh.vertices.len());
                    }
                }
            }
            assert!(
                (fine.height_m / build_tree_mesh(profile.id, 2).height_m - 1.0).abs() < 0.25,
                "{}: LOD 0 vs LOD 2 height diverged",
                profile.name
            );
        }
    }

    #[test]
    fn coarse_lod_clamps_and_preserves_species_identity() {
        for profile in TREE_PROFILES {
            let coarse = build_tree_mesh(profile.id, 2);
            let clamped = build_tree_mesh(profile.id, u8::MAX);
            assert_eq!(coarse.mesh.vertices, clamped.mesh.vertices);
            assert_eq!(coarse.mesh.indices, clamped.mesh.indices);
        }
        let oak = build_tree_mesh(TreeProfileId::EnglishOak, 0);
        let spruce = build_tree_mesh(TreeProfileId::NorwaySpruce, 0);
        let pine = build_tree_mesh(TreeProfileId::ScotsPine, 0);
        let cedar = build_tree_mesh(TreeProfileId::Cedar, 0);
        assert!(oak.radius_m / oak.height_m > spruce.radius_m / spruce.height_m);
        // Pine uses CELL_PINE cards and Cedar uses conifer spire geometry with CELL_SPRUCE_TOP.
        assert!(
            pine.mesh
                .vertices
                .iter()
                .any(|v| v.rgba[3] < 255 && ((v.rgba[3] >> 3) & 7) == CELL_PINE)
        );
        assert!(
            cedar
                .mesh
                .vertices
                .iter()
                .any(|v| v.rgba[3] < 255 && ((v.rgba[3] >> 3) & 7) == CELL_SPRUCE_TOP)
        );
        // Redwood apex leader tips converge tightly near the stem axis without forking.
        let redwood = build_tree_mesh(TreeProfileId::Redwood, 0);
        let nominal_h = {
            let p = tree_profile(TreeProfileId::Redwood);
            (p.height_m[0] + p.height_m[1]) * 0.5
        };
        assert!(redwood.height_m <= nominal_h + 1e-3);
        let tip_verts: Vec<[f32; 3]> = redwood
            .mesh
            .vertices
            .iter()
            .filter(|v| {
                v.rgba[3] < 255
                    && ((v.rgba[3] >> 3) & 7) == CELL_SPRUCE_TOP
                    && v.pos[1] >= nominal_h * 0.96
            })
            .map(|v| v.pos)
            .collect();
        assert!(!tip_verts.is_empty());
        let (mut min_x, mut max_x, mut min_z, mut max_z) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in &tip_verts {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_z = min_z.min(p[2]);
            max_z = max_z.max(p[2]);
        }
        assert!(
            (max_x - min_x).hypot(max_z - min_z) < 0.25,
            "redwood apex leader tips must converge cleanly instead of forking"
        );
        for profile_id in [TreeProfileId::Redwood, TreeProfileId::NorwaySpruce] {
            let conifer = build_tree_mesh(profile_id, 0);
            let p = tree_profile(profile_id);
            let h = (p.height_m[0] + p.height_m[1]) * 0.5;
            let max_trunk_y = conifer
                .mesh
                .vertices
                .iter()
                .filter(|v| ((v.face_ao >> 5) & 255) as u8 == crate::material::TRUNK)
                .map(|v| v.pos[1])
                .fold(0.0_f32, f32::max);
            assert!(
                max_trunk_y <= h * 0.76,
                "{:?} trunk vertex {max_trunk_y} exceeds 0.76 * {h}",
                profile_id
            );
        }
        // Every conifer extends feathery `CELL_SPRUCE` bough whorls up into the
        // upper crown (`>= 0.92 * height`) at both LOD 0 and LOD 1.
        for profile in TREE_PROFILES
            .iter()
            .filter(|p| p.grammar == CrownGrammar::Cone)
        {
            let nominal_h = (profile.height_m[0] + profile.height_m[1]) * 0.5;
            for lod in 0..=1 {
                let conifer = build_tree_mesh(profile.id, lod);
                let max_bough_y = conifer
                    .mesh
                    .vertices
                    .iter()
                    .filter(|v| v.rgba[3] < 255 && ((v.rgba[3] >> 3) & 7) == CELL_SPRUCE)
                    .map(|v| v.pos[1])
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_bough_y >= nominal_h * 0.92,
                    "{} LOD {lod} upper boughs stop at {max_bough_y} (< 0.92 * {nominal_h})",
                    profile.name
                );
            }
        }
    }
}

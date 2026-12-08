//! Rural & viticultural 3D landscape anchors (`L >= 16`):
//! - Stepped dry-stone retaining terrace walls (`0.9–1.6 m` tall, `18–24 m`
//!   contour spacing, `<= 64` segments/cell) on sloped `FloraRegionKind::Vineyard`
//!   polygons (`slope > 0.14`, transforming Douro Valley, Tuscany, Valais, Mosel).
//! - Braced vineyard headland timber end-posts (`1.9 m` tall with diagonal
//!   interior brace struts) along vineyard parcel perimeters.
//! - Regional rural barns & field sheds (`<= 2`/cell on `GroundKind::Farmyard`
//!   or large `Vineyard`/`Farmland` parcels `> 4,000 m²` with no mapped building
//!   within `30 m`, ground-locked with a `1.5 m` foundation skirt).

use glam::{DVec2, DVec3};
use vearth_core::{
    ellipsoid::{self, MEAN_RADIUS},
    frame::ChunkFrame,
    mesh::{MeshBuffers, SurfaceVertex, encode_surface_normal},
};
use vearth_data::{
    admin_regions::AdminRegionAtlas,
    vectors::{FeaturePack, FloraRegionKind, GroundKind, Rings},
};

use crate::{
    N, SurfaceAppearance, TerrainSurfaceData,
    architecture_catalog::{self, RegionalFamily},
    built_surface::{BuiltDetailBounds, mesh_bytes},
    material,
    tier0::GridProj,
};

const RURAL_MIN_LEVEL: u8 = 16;
const RURAL_BUDGET_BYTES: usize = 2 * 1024 * 1024;
const MAX_TERRACE_SEGMENTS: usize = 64;
const MAX_HEADLAND_POSTS: usize = 72;
const MAX_BARNS_PER_CELL: usize = 2;
const HEADLAND_MIN_SCREEN_PX: f32 = 34.0;
const MIN_TERRACE_SLOPE: f64 = 0.14;
const MIN_BARN_PARCEL_AREA_M2: f64 = 4_000.0;
const MIN_BARN_BUILDING_CLEARANCE_M: f64 = 30.0;
const MERCATOR_RADIUS: f64 = 6_378_137.0;

/// Opaque terrace walls/barns and detail-culled vineyard headland end-posts.
pub struct RuralAnchorData {
    pub mandatory_mesh: MeshBuffers,
    pub detail_mesh: MeshBuffers,
    pub detail_bounds: Option<BuiltDetailBounds>,
    pub complete: bool,
}

#[derive(Clone, Copy, Debug)]
struct RuralPalette {
    terrace_wall: SurfaceAppearance,
    terrace_coping: SurfaceAppearance,
    post_timber: SurfaceAppearance,
    barn_plinth: SurfaceAppearance,
    barn_wall: SurfaceAppearance,
    barn_gable: SurfaceAppearance,
    barn_roof: SurfaceAppearance,
    barn_door: SurfaceAppearance,
    roof_pitch: f64,
    eave_overhang_m: f64,
}

/// Builds sloped vineyard stone terrace walls, braced vineyard headland timber
/// end-posts, and regional rural barns/sheds for the given cell (`L >= 16`).
pub fn build(
    frame: &ChunkFrame,
    pack: &FeaturePack,
    terrain: &TerrainSurfaceData,
    cell_level: u8,
) -> RuralAnchorData {
    let mut mandatory_mesh = MeshBuffers::default();
    let mut detail_mesh = MeshBuffers::default();

    if cell_level < RURAL_MIN_LEVEL {
        return RuralAnchorData {
            mandatory_mesh,
            detail_mesh,
            detail_bounds: None,
            complete: true,
        };
    }

    let has_vineyards = pack
        .flora
        .iter()
        .any(|f| f.kind == FloraRegionKind::Vineyard);
    let has_farm_parcels = pack.ground.iter().any(|(k, _)| *k == GroundKind::Farmyard)
        || pack.flora.iter().any(|f| {
            matches!(
                f.kind,
                FloraRegionKind::Vineyard | FloraRegionKind::Farmland
            )
        });

    if !has_vineyards && !has_farm_parcels {
        return RuralAnchorData {
            mandatory_mesh,
            detail_mesh,
            detail_bounds: None,
            complete: true,
        };
    }

    let origin = frame.column_latlon(0.5, 0.5);
    let projection = GridProj::of(frame, origin.0, origin.1);
    let metric_scale = origin.0.cos().abs().max(0.1);
    let palette = resolve_rural_palette(origin.0, origin.1);

    let ctx = Context {
        frame,
        pack,
        terrain,
        origin,
        projection,
        metric_scale,
        palette,
    };

    if has_vineyards {
        emit_vineyard_terraces(&ctx, &mut mandatory_mesh);
        emit_vineyard_headland_posts(&ctx, &mut detail_mesh);
    }
    if has_farm_parcels && mesh_bytes(&mandatory_mesh) < RURAL_BUDGET_BYTES {
        emit_rural_barns(&ctx, &mut mandatory_mesh);
    }

    let detail_bounds = compute_detail_bounds(frame, &detail_mesh, HEADLAND_MIN_SCREEN_PX);

    RuralAnchorData {
        mandatory_mesh,
        detail_mesh,
        detail_bounds,
        complete: true,
    }
}

struct Context<'a> {
    frame: &'a ChunkFrame,
    pack: &'a FeaturePack,
    terrain: &'a TerrainSurfaceData,
    origin: (f64, f64),
    projection: GridProj,
    metric_scale: f64,
    palette: RuralPalette,
}

impl Context<'_> {
    fn to_cols(&self, en: DVec2) -> DVec2 {
        let c = self.projection.to_cols([en.x as f32, en.y as f32]);
        DVec2::new(f64::from(c[0]), f64::from(c[1]))
    }

    fn cols_to_en(&self, cols: DVec2) -> DVec2 {
        let (lat, lon) = self.frame.column_latlon(
            (cols.x / N as f64).clamp(0.0, 1.0),
            (cols.y / N as f64).clamp(0.0, 1.0),
        );
        DVec2::new(
            (lon - self.origin.1) * MEAN_RADIUS * self.origin.0.cos(),
            (lat - self.origin.0) * MEAN_RADIUS,
        )
    }

    fn in_cell(&self, cols: DVec2) -> bool {
        cols.x.is_finite()
            && cols.y.is_finite()
            && cols.x >= 0.0
            && cols.x < N as f64
            && cols.y >= 0.0
            && cols.y < N as f64
    }

    fn terrain_h(&self, en: DVec2) -> f64 {
        terrain_height(self.terrain, self.to_cols(en))
    }

    fn terrain_gradient_en(&self, en: DVec2) -> DVec2 {
        let eps = 2.0;
        let hx0 = self.terrain_h(en - DVec2::new(eps, 0.0));
        let hx1 = self.terrain_h(en + DVec2::new(eps, 0.0));
        let hy0 = self.terrain_h(en - DVec2::new(0.0, eps));
        let hy1 = self.terrain_h(en + DVec2::new(0.0, eps));
        DVec2::new((hx1 - hx0) / (2.0 * eps), (hy1 - hy0) / (2.0 * eps))
    }

    fn point(&self, en: DVec2, elev_m: f64) -> DVec3 {
        let (lat, lon) = en_to_latlon(en, self.origin);
        let ecef = ellipsoid::geodetic_to_ecef(lat, lon, elev_m);
        self.frame.ecef_to_local(ecef)
    }

    fn clear_of_roads_water_buildings(&self, en: DVec2, road_pad: f64, bldg_pad: f64) -> bool {
        let bp2 = bldg_pad * bldg_pad;
        for b in &self.pack.buildings {
            if rings_within_dist_sq(en, &b.rings, bp2) {
                return false;
            }
        }
        for r in &self.pack.roads {
            let pad = f64::from(r.width_m()) * 0.5 + road_pad;
            if polyline_within_dist_sq(en, &r.pts, pad * pad) {
                return false;
            }
        }
        let wp2 = (road_pad + 1.5).powi(2);
        for w in &self.pack.water {
            if w.creates_surface_water() && rings_within_dist_sq(en, &w.rings, wp2) {
                return false;
            }
        }
        for wc in &self.pack.watercourses {
            let pad = f64::from(wc.width_m) * 0.5 + road_pad + 1.5;
            if wc
                .paths
                .iter()
                .any(|p| polyline_within_dist_sq(en, p, pad * pad))
            {
                return false;
            }
        }
        true
    }
}

fn resolve_rural_palette(lat_rad: f64, lon_rad: f64) -> RuralPalette {
    let context = AdminRegionAtlas::bundled().context_at(lat_rad, lon_rad);
    let family = context.and_then(architecture_catalog::family_for_context);

    let post_timber = SurfaceAppearance {
        material: material::TIMBER_WALL,
        tint: [112, 88, 62],
    };
    let barn_door = SurfaceAppearance {
        material: material::TIMBER_WALL,
        tint: [86, 64, 44],
    };

    match family {
        Some(RegionalFamily::PortugueseAtlantic | RegionalFamily::Iberian) => RuralPalette {
            // Douro Valley terraced schist/slate walls + whitewashed granite quinta barns.
            terrace_wall: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [118, 112, 102],
            },
            terrace_coping: SurfaceAppearance {
                material: material::STONE_SLAB,
                tint: [140, 132, 120],
            },
            post_timber,
            barn_plinth: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [132, 124, 112],
            },
            barn_wall: SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [222, 214, 198],
            },
            barn_gable: SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [216, 208, 192],
            },
            barn_roof: SurfaceAppearance {
                material: material::TILE_ROOF,
                tint: [164, 86, 56],
            },
            barn_door,
            roof_pitch: 0.44,
            eave_overhang_m: 0.45,
        },
        Some(
            RegionalFamily::Italian
            | RegionalFamily::Mediterranean
            | RegionalFamily::Adriatic
            | RegionalFamily::Aegean,
        ) => RuralPalette {
            // Tuscany golden limestone terraces & stone-and-terracotta villa barns.
            terrace_wall: SurfaceAppearance {
                material: material::WEATHERED_LIMESTONE,
                tint: [178, 162, 134],
            },
            terrace_coping: SurfaceAppearance {
                material: material::STONE_SLAB,
                tint: [192, 178, 150],
            },
            post_timber,
            barn_plinth: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [164, 148, 122],
            },
            barn_wall: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [182, 164, 134],
            },
            barn_gable: SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [204, 182, 148],
            },
            barn_roof: SurfaceAppearance {
                material: material::TILE_ROOF,
                tint: [168, 94, 62],
            },
            barn_door,
            roof_pitch: 0.38,
            eave_overhang_m: 0.50,
        },
        Some(RegionalFamily::BritishIsles) => RuralPalette {
            // Cotswolds honey-limestone dry walls + slate-roofed barns.
            terrace_wall: SurfaceAppearance {
                material: material::WEATHERED_LIMESTONE,
                tint: [184, 168, 136],
            },
            terrace_coping: SurfaceAppearance {
                material: material::STONE_SLAB,
                tint: [194, 180, 148],
            },
            post_timber,
            barn_plinth: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [164, 150, 122],
            },
            barn_wall: SurfaceAppearance {
                material: material::WEATHERED_LIMESTONE,
                tint: [186, 170, 138],
            },
            barn_gable: SurfaceAppearance {
                material: material::WEATHERED_LIMESTONE,
                tint: [180, 164, 132],
            },
            barn_roof: SurfaceAppearance {
                material: material::SLATE_ROOF,
                tint: [82, 88, 94],
            },
            barn_door,
            roof_pitch: 0.62,
            eave_overhang_m: 0.32,
        },
        Some(RegionalFamily::Alpine | RegionalFamily::JulianAlpine | RegionalFamily::Nordic) => {
            RuralPalette {
                // Alpine gneiss retaining walls + weathered-larch overhanging hay barns.
                terrace_wall: SurfaceAppearance {
                    material: material::STONE_WALL,
                    tint: [148, 146, 140],
                },
                terrace_coping: SurfaceAppearance {
                    material: material::STONE_SLAB,
                    tint: [166, 164, 158],
                },
                post_timber,
                barn_plinth: SurfaceAppearance {
                    material: material::STONE_WALL,
                    tint: [144, 140, 134],
                },
                barn_wall: SurfaceAppearance {
                    material: material::TIMBER_WALL,
                    tint: [118, 86, 58],
                },
                barn_gable: SurfaceAppearance {
                    material: material::TIMBER_WALL,
                    tint: [108, 78, 52],
                },
                barn_roof: SurfaceAppearance {
                    material: material::SHINGLE_ROOF,
                    tint: [88, 78, 70],
                },
                barn_door,
                roof_pitch: 0.56,
                eave_overhang_m: 0.95,
            }
        }
        Some(
            RegionalFamily::CentralEurope
            | RegionalFamily::AtlanticEurope
            | RegionalFamily::NorthEuropeanBrick,
        ) => RuralPalette {
            // Alsace/Colmar/Mosel sandstone terraces + half-timbered plaster barns.
            terrace_wall: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [166, 156, 138],
            },
            terrace_coping: SurfaceAppearance {
                material: material::STONE_SLAB,
                tint: [182, 172, 154],
            },
            post_timber,
            barn_plinth: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [148, 142, 132],
            },
            barn_wall: SurfaceAppearance {
                material: material::PLASTER_WALL,
                tint: [216, 206, 186],
            },
            barn_gable: SurfaceAppearance {
                material: material::TIMBER_WALL,
                tint: [128, 96, 68],
            },
            barn_roof: SurfaceAppearance {
                material: material::TILE_ROOF,
                tint: [154, 78, 52],
            },
            barn_door,
            roof_pitch: 0.65,
            eave_overhang_m: 0.45,
        },
        _ => RuralPalette {
            terrace_wall: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [156, 148, 134],
            },
            terrace_coping: SurfaceAppearance {
                material: material::STONE_SLAB,
                tint: [172, 164, 150],
            },
            post_timber,
            barn_plinth: SurfaceAppearance {
                material: material::STONE_WALL,
                tint: [142, 136, 126],
            },
            barn_wall: SurfaceAppearance {
                material: material::TIMBER_WALL,
                tint: [134, 96, 68],
            },
            barn_gable: SurfaceAppearance {
                material: material::TIMBER_WALL,
                tint: [124, 88, 62],
            },
            barn_roof: SurfaceAppearance {
                material: material::METAL_ROOF,
                tint: [108, 114, 118],
            },
            barn_door,
            roof_pitch: 0.52,
            eave_overhang_m: 0.45,
        },
    }
}

// ---------------------------------------------------------------------------
// 1. Stepped Dry-Stone Retaining Terrace Walls on Sloped Vineyards
// ---------------------------------------------------------------------------

fn emit_vineyard_terraces(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let vineyards: Vec<&Rings> = ctx
        .pack
        .flora
        .iter()
        .filter(|f| f.kind == FloraRegionKind::Vineyard)
        .map(|f| &f.rings)
        .collect();
    if vineyards.is_empty() {
        return;
    }

    // Estimate cell terrain elevation range & mean vineyard slope to pick a
    // global elevation contour interval giving ~18–24 m horizontal terrace spacing.
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    let mut slope_sum = 0.0;
    let mut slope_count = 0usize;
    let step = 4usize;

    for gz in (0..N).step_by(step) {
        for gx in (0..N).step_by(step) {
            let cols = DVec2::new(gx as f64 + 2.0, gz as f64 + 2.0);
            let en = ctx.cols_to_en(cols);
            if !vineyards.iter().any(|r| point_in_rings(en, r)) {
                continue;
            }
            let grad = ctx.terrain_gradient_en(en);
            let s = grad.length();
            if s > MIN_TERRACE_SLOPE {
                slope_sum += s;
                slope_count += 1;
                let h = terrain_height(ctx.terrain, cols);
                h_min = h_min.min(h);
                h_max = h_max.max(h);
            }
        }
    }
    if slope_count == 0 || !h_min.is_finite() || !h_max.is_finite() {
        return;
    }

    // Global elevation-contour step so adjacent chunks share identical terrace lines.
    let mean_slope = (slope_sum / slope_count as f64).clamp(MIN_TERRACE_SLOPE, 0.75);
    let contour_step_m = (21.0 * mean_slope).clamp(3.0, 6.0);
    let c0 = (h_min / contour_step_m).floor() as i64;
    let c1 = (h_max / contour_step_m).ceil() as i64;

    let mut emitted = 0usize;
    let grid_stride = 4usize;

    for c_idx in c0..=c1 {
        if emitted >= MAX_TERRACE_SEGMENTS || mesh_bytes(mesh) >= RURAL_BUDGET_BYTES / 2 {
            break;
        }
        let level_h = c_idx as f64 * contour_step_m;
        for gz in (0..N).step_by(grid_stride) {
            for gx in (0..N).step_by(grid_stride) {
                if emitted >= MAX_TERRACE_SEGMENTS || mesh_bytes(mesh) >= RURAL_BUDGET_BYTES / 2 {
                    return;
                }
                let x1 = (gx + grid_stride).min(N);
                let z1 = (gz + grid_stride).min(N);
                let corners = [
                    DVec2::new(gx as f64, gz as f64),
                    DVec2::new(x1 as f64, gz as f64),
                    DVec2::new(x1 as f64, z1 as f64),
                    DVec2::new(gx as f64, z1 as f64),
                ];
                let h = corners.map(|c| {
                    f64::from(ctx.terrain.heights_m[c.y as usize * (N + 1) + c.x as usize])
                });
                let Some((ca, cb)) = marching_squares_contour(corners, h, level_h) else {
                    continue;
                };
                let en_a = ctx.cols_to_en(ca);
                let en_b = ctx.cols_to_en(cb);
                let seg_len = en_a.distance(en_b);
                if seg_len < 2.0 {
                    continue;
                }
                let mid = (en_a + en_b) * 0.5;
                if !vineyards.iter().any(|r| point_in_rings(mid, r)) {
                    continue;
                }
                let grad = ctx.terrain_gradient_en(mid);
                let slope = grad.length();
                if slope <= MIN_TERRACE_SLOPE {
                    continue;
                }
                if !ctx.clear_of_roads_water_buildings(mid, 2.5, 3.0) {
                    continue;
                }

                // Orient wall so `out_down` points strictly downhill.
                let dir = (en_b - en_a) / seg_len;
                let mut down = DVec2::new(-dir.y, dir.x);
                if down.dot(-grad) < 0.0 {
                    down = -down;
                }
                let tangent = DVec2::new(down.y, -down.x);
                let wall_h = (0.9 + (slope - MIN_TERRACE_SLOPE) * 2.2).clamp(0.9, 1.6);

                emit_retaining_wall_segment(ctx, mesh, en_a, en_b, tangent, down, wall_h);
                emitted += 1;
            }
        }
    }
}

/// Emits one battered dry-stone retaining terrace wall segment + flat coping
/// strip, rooted `-0.8 m` into the downhill slope so it never floats.
#[allow(clippy::too_many_arguments)]
fn emit_retaining_wall_segment(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    a: DVec2,
    b: DVec2,
    _tangent: DVec2,
    down: DVec2,
    wall_h: f64,
) {
    let top_thick = 0.55;
    let batter = 0.18;
    let ha = ctx.terrain_h(a);
    let hb = ctx.terrain_h(b);
    let top_a = ha + wall_h * 0.45;
    let top_b = hb + wall_h * 0.45;
    let bot_a = ctx.terrain_h(a + down * (top_thick + batter)).min(ha) - 0.85;
    let bot_b = ctx.terrain_h(b + down * (top_thick + batter)).min(hb) - 0.85;

    // Ensure consistent CCW winding around (a -> b) with `down` on the outward face.
    let seg = b - a;
    let (p0, p1, ta, tb, ba, bb) = if seg.perp_dot(down) < 0.0 {
        (a, b, top_a, top_b, bot_a, bot_b)
    } else {
        (b, a, top_b, top_a, bot_b, bot_a)
    };

    let back_t0 = ctx.point(p0, ta);
    let back_t1 = ctx.point(p1, tb);
    let front_t0 = ctx.point(p0 + down * top_thick, ta);
    let front_t1 = ctx.point(p1 + down * top_thick, tb);
    let front_b0 = ctx.point(p0 + down * (top_thick + batter), ba);
    let front_b1 = ctx.point(p1 + down * (top_thick + batter), bb);
    let back_b0 = ctx.point(p0, ba);
    let back_b1 = ctx.point(p1, bb);

    // Front battered masonry face (downhill), top coping cap, and end returns.
    emit_quad(
        mesh,
        [front_b0, front_b1, front_t1, front_t0],
        ctx.palette.terrace_wall,
        false,
    );
    emit_quad(
        mesh,
        [back_t0, front_t0, front_t1, back_t1],
        ctx.palette.terrace_coping,
        true,
    );
    emit_quad(
        mesh,
        [back_b0, front_b0, front_t0, back_t0],
        ctx.palette.terrace_wall,
        false,
    );
    emit_quad(
        mesh,
        [front_b1, back_b1, back_t1, front_t1],
        ctx.palette.terrace_wall,
        false,
    );
}

fn marching_squares_contour(c: [DVec2; 4], h: [f64; 4], level: f64) -> Option<(DVec2, DVec2)> {
    let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
    let mut hits = [DVec2::ZERO; 4];
    let mut count = 0usize;
    for (i, j) in edges {
        let da = h[i] - level;
        let db = h[j] - level;
        if (da < 0.0) != (db < 0.0) {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            hits[count] = c[i].lerp(c[j], t);
            count += 1;
        }
    }
    (count >= 2).then_some((hits[0], hits[1]))
}

// ---------------------------------------------------------------------------
// 2. Braced Vineyard Headland Timber End-Posts
// ---------------------------------------------------------------------------

fn emit_vineyard_headland_posts(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let spacing_merc = 3.4 / ctx.metric_scale;
    let mut post_count = 0usize;

    for flora in &ctx.pack.flora {
        if flora.kind != FloraRegionKind::Vineyard {
            continue;
        }
        let Some(outer) = flora.rings.first() else {
            continue;
        };
        if outer.len() < 3 {
            continue;
        }
        for i in 0..outer.len() {
            if post_count >= MAX_HEADLAND_POSTS || mesh_bytes(mesh) >= RURAL_BUDGET_BYTES / 3 {
                return;
            }
            let a = DVec2::from_array(outer[i].map(f64::from));
            let b = DVec2::from_array(outer[(i + 1) % outer.len()].map(f64::from));
            let len = a.distance(b);
            if len < 3.0 {
                continue;
            }
            let dir = (b - a) / len;
            let perp = DVec2::new(-dir.y, dir.x);
            let ma = en_to_mercator(a, ctx.origin);
            let mb = en_to_mercator(b, ctx.origin);

            for (_k, mp) in mercator_stations(ma, mb, spacing_merc) {
                if post_count >= MAX_HEADLAND_POSTS {
                    return;
                }
                let p = mercator_to_en(mp, ctx.origin);
                if !ctx.in_cell(ctx.to_cols(p)) {
                    continue;
                }
                if !ctx.clear_of_roads_water_buildings(p, 1.5, 2.0) {
                    continue;
                }
                // Determine inward direction into the vineyard parcel for the diagonal brace strut.
                let inward = if point_in_rings(p + perp * 1.2, &flora.rings) {
                    perp
                } else if point_in_rings(p - perp * 1.2, &flora.rings) {
                    -perp
                } else {
                    continue;
                };
                let along = DVec2::new(inward.y, -inward.x);
                let ground_y = ctx.terrain_h(p);

                // Vertical 1.9 m timber headland post rooted -0.25 m into soil.
                emit_oriented_box(
                    ctx,
                    mesh,
                    p,
                    along,
                    inward,
                    0.065,
                    0.065,
                    ground_y - 0.25,
                    ground_y + 1.90,
                    ctx.palette.post_timber,
                    true,
                );

                // Angled diagonal interior timber brace strut (from +1.35 m on post to ground 1.15 m inward).
                let brace_foot = p + inward * 1.15;
                let foot_y = ctx.terrain_h(brace_foot) - 0.15;
                emit_strut_beam(
                    ctx,
                    mesh,
                    p,
                    ground_y + 1.35,
                    brace_foot,
                    foot_y,
                    along,
                    0.045,
                    ctx.palette.post_timber,
                );

                post_count += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Regional Rural Barns & Field Sheds
// ---------------------------------------------------------------------------

fn emit_rural_barns(ctx: &Context<'_>, mesh: &mut MeshBuffers) {
    let mut candidates: Vec<(&Rings, u64, bool)> = Vec::new();
    for (idx, (kind, rings)) in ctx.pack.ground.iter().enumerate() {
        if *kind == GroundKind::Farmyard {
            candidates.push((rings, hash_u64(idx as u64 ^ 0x4641_524d), true));
        }
    }
    for flora in &ctx.pack.flora {
        if matches!(
            flora.kind,
            FloraRegionKind::Vineyard | FloraRegionKind::Farmland
        ) {
            candidates.push((&flora.rings, flora.seed, false));
        }
    }
    if candidates.is_empty() {
        return;
    }

    let mut placed_centers: Vec<DVec2> = Vec::new();
    for (rings, seed, is_farmyard) in candidates {
        if placed_centers.len() >= MAX_BARNS_PER_CELL || mesh_bytes(mesh) >= RURAL_BUDGET_BYTES {
            break;
        }
        let area = rings_area(rings);
        if !is_farmyard && area < MIN_BARN_PARCEL_AREA_M2 {
            continue;
        }
        let Some((lo, hi)) = rings_bounds(rings) else {
            continue;
        };

        // Pick a deterministic Mercator-seeded spot near the parcel interior edge.
        let h = hash_u64(seed ^ 0x4241_524e);
        if !is_farmyard && (h % 100) >= 48 {
            continue;
        }
        let tx = 0.25 + (((h >> 8) & 0xff) as f64 / 255.0) * 0.50;
        let ty = 0.25 + (((h >> 16) & 0xff) as f64 / 255.0) * 0.50;
        let center = DVec2::new(lo.x + (hi.x - lo.x) * tx, lo.y + (hi.y - lo.y) * ty);
        if !ctx.in_cell(ctx.to_cols(center)) || !point_in_rings(center, rings) {
            continue;
        }
        if placed_centers
            .iter()
            .any(|p| p.distance_squared(center) < 55.0 * 55.0)
        {
            continue;
        }

        // Enforce >= 30 m clearance from existing buildings and clean terrain slope.
        if !ctx.clear_of_roads_water_buildings(center, 12.0, MIN_BARN_BUILDING_CLEARANCE_M) {
            continue;
        }
        let grad = ctx.terrain_gradient_en(center);
        let slope = grad.length();
        if slope > 0.32 {
            continue;
        }

        // Barn footprint: 12x7 m to 18x9 m, oriented along contour on hills or parcel axis.
        let len_m = 12.0 + (((h >> 24) & 0xff) as f64 / 255.0) * 6.0;
        let wid_m = 7.0 + (((h >> 32) & 0xff) as f64 / 255.0) * 2.0;
        let u = if slope > 0.06 {
            let d = grad.normalize();
            DVec2::new(-d.y, d.x)
        } else {
            let ang = (((h >> 40) & 0xff) as f64 / 255.0) * std::f64::consts::PI;
            DVec2::new(ang.cos(), ang.sin())
        };
        let v = DVec2::new(-u.y, u.x);

        // Verify all 4 footprint corners remain inside the parcel and clear of obstacles.
        let hl = len_m * 0.5;
        let hw = wid_m * 0.5;
        let corners = [
            center - u * hl - v * hw,
            center + u * hl - v * hw,
            center + u * hl + v * hw,
            center - u * hl + v * hw,
        ];
        if !corners
            .iter()
            .all(|&c| point_in_rings(c, rings) && ctx.clear_of_roads_water_buildings(c, 4.0, 12.0))
        {
            continue;
        }

        emit_regional_barn(ctx, mesh, center, u, v, hl, hw, &corners);
        placed_centers.push(center);
    }
}

/// Emits a complete ground-locked regional barn: stone plinth rooted 1.5 m
/// below lowest corner ground, main wall volume, double timber barn doors,
/// loft window, gable triangles, and overhanging pitched roof slabs.
#[allow(clippy::too_many_arguments)]
fn emit_regional_barn(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    u: DVec2,
    v: DVec2,
    hl: f64,
    hw: f64,
    corners: &[DVec2; 4],
) {
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    for &c in corners {
        let h = ctx.terrain_h(c);
        h_min = h_min.min(h);
        h_max = h_max.max(h);
    }
    let skirt_y = h_min - 1.5;
    let floor_y = h_max + 0.15;
    let plinth_top = floor_y + 0.85;
    let eave_y = floor_y + 4.4;
    let ridge_y = eave_y + hw * ctx.palette.roof_pitch;

    // 1. Stone foundation plinth + 1.5 m underground skirt.
    emit_oriented_box(
        ctx,
        mesh,
        center,
        u,
        v,
        hl + 0.08,
        hw + 0.08,
        skirt_y,
        plinth_top,
        ctx.palette.barn_plinth,
        false,
    );

    // 2. Main barn walls.
    emit_oriented_box(
        ctx,
        mesh,
        center,
        u,
        v,
        hl,
        hw,
        plinth_top,
        eave_y,
        ctx.palette.barn_wall,
        false,
    );

    // 3. Recessed double timber barn doors on front long wall (`-v` face) + hayloft shutter.
    emit_oriented_box(
        ctx,
        mesh,
        center - v * (hw + 0.04),
        u,
        v,
        1.75,
        0.08,
        floor_y,
        floor_y + 3.25,
        ctx.palette.barn_door,
        true,
    );
    let loft_win = SurfaceAppearance {
        material: material::WINDOW,
        tint: [46, 54, 62],
    };
    emit_oriented_box(
        ctx,
        mesh,
        center + u * (hl + 0.04),
        u,
        v,
        0.06,
        0.75,
        eave_y - 0.1,
        (eave_y + ridge_y) * 0.5 + 0.35,
        loft_win,
        true,
    );

    // 4. Triangular gable end walls at `-u` and `+u`.
    let g_pos_l = ctx.point(center + u * hl - v * hw, eave_y);
    let g_pos_r = ctx.point(center + u * hl + v * hw, eave_y);
    let g_pos_top = ctx.point(center + u * hl, ridge_y);
    emit_triangle(
        mesh,
        [g_pos_l, g_pos_r, g_pos_top],
        ctx.palette.barn_gable,
        false,
    );

    let g_neg_l = ctx.point(center - u * hl + v * hw, eave_y);
    let g_neg_r = ctx.point(center - u * hl - v * hw, eave_y);
    let g_neg_top = ctx.point(center - u * hl, ridge_y);
    emit_triangle(
        mesh,
        [g_neg_l, g_neg_r, g_neg_top],
        ctx.palette.barn_gable,
        false,
    );

    // 5. Overhanging pitched roof planes (double-thick via eave fascia).
    let ov = ctx.palette.eave_overhang_m;
    let r_len = hl + ov;
    let r_wid = hw + ov;
    let eave_drop = ov * ctx.palette.roof_pitch;
    let roof_eave_y = eave_y - eave_drop;
    let roof_thick = 0.24;

    let ridge_a = ctx.point(center - u * r_len, ridge_y + roof_thick);
    let ridge_b = ctx.point(center + u * r_len, ridge_y + roof_thick);
    let eave_s0 = ctx.point(center - u * r_len - v * r_wid, roof_eave_y + roof_thick);
    let eave_s1 = ctx.point(center + u * r_len - v * r_wid, roof_eave_y + roof_thick);
    let eave_n0 = ctx.point(center - u * r_len + v * r_wid, roof_eave_y + roof_thick);
    let eave_n1 = ctx.point(center + u * r_len + v * r_wid, roof_eave_y + roof_thick);

    // Upper roof slopes (outward upward normals).
    emit_quad(
        mesh,
        [eave_s0, eave_s1, ridge_b, ridge_a],
        ctx.palette.barn_roof,
        true,
    );
    emit_quad(
        mesh,
        [ridge_a, ridge_b, eave_n1, eave_n0],
        ctx.palette.barn_roof,
        true,
    );

    // Roof soffit undersides & fascia edges so eaves look solid from below.
    let eave_s0_b = ctx.point(center - u * r_len - v * r_wid, roof_eave_y);
    let eave_s1_b = ctx.point(center + u * r_len - v * r_wid, roof_eave_y);
    let eave_n0_b = ctx.point(center - u * r_len + v * r_wid, roof_eave_y);
    let eave_n1_b = ctx.point(center + u * r_len + v * r_wid, roof_eave_y);
    emit_quad(
        mesh,
        [eave_s0_b, eave_s1_b, eave_s1, eave_s0],
        ctx.palette.barn_roof,
        false,
    );
    emit_quad(
        mesh,
        [eave_n1_b, eave_n0_b, eave_n0, eave_n1],
        ctx.palette.barn_roof,
        false,
    );
}

// ---------------------------------------------------------------------------
// Shared geometry & projection utilities
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn emit_strut_beam(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    a_en: DVec2,
    a_y: f64,
    b_en: DVec2,
    b_y: f64,
    side_en: DVec2,
    half_r: f64,
    appearance: SurfaceAppearance,
) {
    let p0 = ctx.point(a_en, a_y);
    let p1 = ctx.point(b_en, b_y);
    let side = (ctx.point(a_en + side_en, a_y) - p0).normalize_or_zero() * half_r;
    let axis = (p1 - p0).normalize_or_zero();
    let up = axis.cross(side).normalize_or_zero() * half_r;
    if side.length_squared() < 1e-10 || up.length_squared() < 1e-10 {
        return;
    }
    let r0 = [
        p0 - side - up,
        p0 + side - up,
        p0 + side + up,
        p0 - side + up,
    ];
    let r1 = [
        p1 - side - up,
        p1 + side - up,
        p1 + side + up,
        p1 - side + up,
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_quad(mesh, [r0[i], r0[j], r1[j], r1[i]], appearance, false);
    }
}

fn en_to_latlon(en: DVec2, origin: (f64, f64)) -> (f64, f64) {
    let lat = origin.0 + en.y / MEAN_RADIUS;
    let lon = origin.1 + en.x / (MEAN_RADIUS * origin.0.cos().max(1.0e-5));
    (lat, lon)
}

fn latlon_to_mercator(lat: f64, lon: f64) -> DVec2 {
    let clamped = lat.clamp(-1.4835, 1.4835);
    DVec2::new(
        lon * MERCATOR_RADIUS,
        ((std::f64::consts::FRAC_PI_4 + clamped * 0.5).tan().ln()) * MERCATOR_RADIUS,
    )
}

fn en_to_mercator(en: DVec2, origin: (f64, f64)) -> DVec2 {
    let (lat, lon) = en_to_latlon(en, origin);
    latlon_to_mercator(lat, lon)
}

fn mercator_to_en(mp: DVec2, origin: (f64, f64)) -> DVec2 {
    let lon = mp.x / MERCATOR_RADIUS;
    let lat = 2.0 * (mp.y / MERCATOR_RADIUS).exp().atan() - std::f64::consts::FRAC_PI_2;
    DVec2::new(
        (lon - origin.1) * MEAN_RADIUS * origin.0.cos(),
        (lat - origin.0) * MEAN_RADIUS,
    )
}

fn mercator_stations(ma: DVec2, mb: DVec2, spacing: f64) -> Vec<(i64, DVec2)> {
    let delta = mb - ma;
    let len = delta.length();
    if len < 1.0e-6 || spacing <= 1.0e-6 {
        return Vec::new();
    }
    let dir = delta / len;
    let s0 = ma.dot(dir);
    let s1 = mb.dot(dir);
    let (lo, hi) = (s0.min(s1), s0.max(s1));
    let k0 = (lo / spacing).ceil() as i64;
    let k1 = (hi / spacing).floor() as i64;
    (k0..=k1.min(k0 + 128))
        .map(|k| {
            let s = k as f64 * spacing;
            (k, ma + dir * (s - s0))
        })
        .collect()
}

fn hash_u64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn terrain_height(terrain: &TerrainSurfaceData, point: DVec2) -> f64 {
    let x = point.x.clamp(0.0, N as f64 - 1.0e-6);
    let z = point.y.clamp(0.0, N as f64 - 1.0e-6);
    let (ix, iz) = (x.floor() as usize, z.floor() as usize);
    let (fx, fz) = (x.fract(), z.fract());
    let sample = |dx, dz| f64::from(terrain.heights_m[(iz + dz) * (N + 1) + ix + dx]);
    let (h00, h10, h01, h11) = (sample(0, 0), sample(1, 0), sample(0, 1), sample(1, 1));
    if fz <= fx {
        h00 + (h10 - h00) * fx + (h11 - h10) * fz
    } else {
        h00 + (h11 - h01) * fx + (h01 - h00) * fz
    }
}

fn segment_distance_sq(point: DVec2, a: DVec2, b: DVec2) -> f64 {
    let d = b - a;
    let t = ((point - a).dot(d) / d.length_squared().max(1.0e-12)).clamp(0.0, 1.0);
    (point - (a + d * t)).length_squared()
}

fn polyline_within_dist_sq(point: DVec2, pts: &[[f32; 2]], dist_sq: f64) -> bool {
    pts.windows(2).any(|w| {
        segment_distance_sq(
            point,
            DVec2::from_array(w[0].map(f64::from)),
            DVec2::from_array(w[1].map(f64::from)),
        ) <= dist_sq
    })
}

fn point_in_rings(point: DVec2, rings: &Rings) -> bool {
    let mut inside = false;
    for ring in rings {
        for i in 0..ring.len() {
            let a = DVec2::from_array(ring[i].map(f64::from));
            let b = DVec2::from_array(ring[(i + 1) % ring.len()].map(f64::from));
            if (a.y > point.y) != (b.y > point.y)
                && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x
            {
                inside = !inside;
            }
        }
    }
    inside
}

fn rings_within_dist_sq(point: DVec2, rings: &Rings, dist_sq: f64) -> bool {
    if point_in_rings(point, rings) {
        return true;
    }
    if dist_sq <= 0.0 {
        return false;
    }
    for ring in rings {
        for i in 0..ring.len() {
            let a = DVec2::from_array(ring[i].map(f64::from));
            let b = DVec2::from_array(ring[(i + 1) % ring.len()].map(f64::from));
            if segment_distance_sq(point, a, b) <= dist_sq {
                return true;
            }
        }
    }
    false
}

fn rings_bounds(rings: &Rings) -> Option<(DVec2, DVec2)> {
    let mut lo = DVec2::splat(f64::INFINITY);
    let mut hi = DVec2::splat(f64::NEG_INFINITY);
    for p in rings.iter().flatten() {
        let v = DVec2::from_array(p.map(f64::from));
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn rings_area(rings: &Rings) -> f64 {
    let mut area = 0.0;
    for (idx, ring) in rings.iter().enumerate() {
        let mut a = 0.0;
        for i in 0..ring.len() {
            let p = ring[i];
            let q = ring[(i + 1) % ring.len()];
            a += f64::from(p[0]) * f64::from(q[1]) - f64::from(q[0]) * f64::from(p[1]);
        }
        if idx == 0 {
            area += a.abs() * 0.5;
        } else {
            area -= a.abs() * 0.5;
        }
    }
    area.max(0.0)
}

fn emit_triangle(
    mesh: &mut MeshBuffers,
    pts: [DVec3; 3],
    appearance: SurfaceAppearance,
    top_face: bool,
) {
    let n = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
    let len = n.length();
    if !len.is_finite() || len < 1.0e-8 {
        return;
    }
    let normal = (n / len).as_vec3().to_array();
    let face_id: u32 = if top_face { 2 } else { 0 };
    let packed = encode_surface_normal(
        face_id | (3 << 3) | (u32::from(appearance.material) << 5),
        normal,
    );
    let first = mesh.vertices.len() as u32;
    mesh.vertices.extend(pts.map(|p| SurfaceVertex {
        pos: p.to_array().map(|v| v as f32),
        face_ao: packed,
        rgba: [
            appearance.tint[0],
            appearance.tint[1],
            appearance.tint[2],
            255,
        ],
    }));
    mesh.indices.extend([first, first + 1, first + 2]);
}

fn emit_quad(
    mesh: &mut MeshBuffers,
    pts: [DVec3; 4],
    appearance: SurfaceAppearance,
    top_face: bool,
) {
    let n0 = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
    let n1 = (pts[2] - pts[0]).cross(pts[3] - pts[0]);
    if !n0.is_finite()
        || !n1.is_finite()
        || n0.length_squared() < 1.0e-16
        || n1.length_squared() < 1.0e-16
        || n0.dot(n1) <= 0.0
    {
        emit_triangle(mesh, [pts[0], pts[1], pts[2]], appearance, top_face);
        emit_triangle(mesh, [pts[0], pts[2], pts[3]], appearance, top_face);
        return;
    }
    let n = n0 + n1;
    let len = n.length();
    if !len.is_finite() || len < 1.0e-8 {
        return;
    }
    let normal = (n / len).as_vec3().to_array();
    let face_id: u32 = if top_face { 2 } else { 0 };
    let packed = encode_surface_normal(
        face_id | (3 << 3) | (u32::from(appearance.material) << 5),
        normal,
    );
    let first = mesh.vertices.len() as u32;
    mesh.vertices.extend(pts.map(|p| SurfaceVertex {
        pos: p.to_array().map(|v| v as f32),
        face_ao: packed,
        rgba: [
            appearance.tint[0],
            appearance.tint[1],
            appearance.tint[2],
            255,
        ],
    }));
    mesh.indices
        .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
}

#[allow(clippy::too_many_arguments)]
fn emit_oriented_box(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    center: DVec2,
    u: DVec2,
    v: DVec2,
    hu: f64,
    hv: f64,
    y0: f64,
    y1: f64,
    appearance: SurfaceAppearance,
    cap_top: bool,
) {
    let b = [
        ctx.point(center - u * hu - v * hv, y0),
        ctx.point(center + u * hu - v * hv, y0),
        ctx.point(center + u * hu + v * hv, y0),
        ctx.point(center - u * hu + v * hv, y0),
    ];
    let t = [
        ctx.point(center - u * hu - v * hv, y1),
        ctx.point(center + u * hu - v * hv, y1),
        ctx.point(center + u * hu + v * hv, y1),
        ctx.point(center - u * hu + v * hv, y1),
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        emit_quad(mesh, [b[i], b[j], t[j], t[i]], appearance, false);
    }
    if cap_top {
        emit_quad(mesh, [t[0], t[1], t[2], t[3]], appearance, true);
    }
    emit_quad(mesh, [b[3], b[2], b[1], b[0]], appearance, false);
}

fn compute_detail_bounds(
    frame: &ChunkFrame,
    mesh: &MeshBuffers,
    min_screen_px: f32,
) -> Option<BuiltDetailBounds> {
    if mesh.indices.is_empty() || mesh.vertices.is_empty() {
        return None;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in &mesh.vertices {
        for a in 0..3 {
            lo[a] = lo[a].min(v.pos[a]);
            hi[a] = hi[a].max(v.pos[a]);
        }
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    let dx = f64::from(hi[0] - lo[0]) * frame.grid_scale.x;
    let dy = f64::from(hi[1] - lo[1]) * frame.grid_scale.y;
    let dz = f64::from(hi[2] - lo[2]) * frame.grid_scale.z;
    let radius_m = ((dx * dx + dy * dy + dz * dz).sqrt() * 0.5) as f32;
    Some(BuiltDetailBounds {
        center,
        radius_m: radius_m.max(2.0),
        min_screen_px,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::{
        cell::{CellId, ChunkAddr},
        cubesphere::Face,
    };
    use vearth_data::vectors::FloraRegion;

    fn test_frame(level: u8) -> ChunkFrame {
        ChunkFrame::of(ChunkAddr {
            cell: CellId {
                face: Face(0),
                level,
                i: 1 << (level.saturating_sub(1)),
                j: 1 << (level.saturating_sub(1)),
            },
            k: 0,
        })
    }

    fn sloped_terrain(slope: f32) -> TerrainSurfaceData {
        let mut heights = [0.0_f32; (N + 1) * (N + 1)];
        for z in 0..=N {
            for x in 0..=N {
                heights[z * (N + 1) + x] = 100.0 + (x as f32) * slope * 2.5;
            }
        }
        TerrainSurfaceData {
            heights_m: Box::new(heights),
            shading: None,
            source_columns: [u32::MAX; N],
        }
    }

    #[test]
    fn sloped_vineyard_emits_stone_terraces_and_headland_posts() {
        let frame = test_frame(17);
        let mut pack = FeaturePack::empty();
        pack.flora.push(FloraRegion {
            location_rad: None,
            rings: vec![vec![
                [-35.0, -35.0],
                [35.0, -35.0],
                [35.0, 35.0],
                [-35.0, 35.0],
            ]],
            kind: FloraRegionKind::Vineyard,
            seed: 42,
        });
        let terrain = sloped_terrain(0.32);
        let result = build(&frame, &pack, &terrain, 17);
        assert!(result.complete);
        assert!(
            !result.mandatory_mesh.indices.is_empty(),
            "sloped vineyard (> 0.14 slope) should emit dry-stone terrace walls"
        );
        assert!(
            !result.detail_mesh.indices.is_empty(),
            "vineyard parcel perimeter should emit braced headland end-posts"
        );
        assert!(result.detail_bounds.is_some());
        assert!(
            mesh_bytes(&result.mandatory_mesh) + mesh_bytes(&result.detail_mesh)
                <= RURAL_BUDGET_BYTES
        );
    }

    #[test]
    fn farmyard_without_buildings_emits_regional_barn() {
        let frame = test_frame(17);
        let mut pack = FeaturePack::empty();
        pack.ground.push((
            GroundKind::Farmyard,
            vec![vec![
                [-28.0, -28.0],
                [28.0, -28.0],
                [28.0, 28.0],
                [-28.0, 28.0],
            ]],
        ));
        let terrain = sloped_terrain(0.02);
        let result = build(&frame, &pack, &terrain, 17);
        assert!(
            !result.mandatory_mesh.indices.is_empty(),
            "open farmyard with no buildings within 30 m should emit a rural barn"
        );
    }
}

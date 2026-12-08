//! True 3D animated cliff waterfalls and plunge-pool mist (`L >= 14`):
//! - Global data-driven cliff-drop detector scanning ALL `pack.watercourses`
//!   (`River | Canal | Stream`, `drop >= 16 m`, `slope >= 0.65`) and
//!   `pack.waterfalls` POIs.
//! - Curated iconic Alpine, fjord, Icelandic, and global waterfall catalog
//!   (including Stigfossen/Trollstigen, Skógafoss, Geirangerfjord Seven Sisters,
//!   Lauterbrunnen Staubbachfall, Milford Sound Stirling/Bowen Falls, Yosemite,
//!   Niagara, Iguazu) snapping crest/base elevations to the cell's actual DEM.
//! - Emits a dedicated `SurfaceBatch` encoded with `material::WATER` + `face == 7`
//!   (zero `chunk_cache` schema change; rendered by `waterfall.wgsl`).

use glam::{DVec2, DVec3};
use vearth_core::{
    ellipsoid::{self, MEAN_RADIUS},
    frame::ChunkFrame,
    mesh::{MeshBuffers, SurfaceVertex, encode_surface_normal},
};
use vearth_data::vectors::{FeaturePack, WatercourseKind};

use crate::{N, SurfaceBatch, TerrainSurfaceData, material, tier0::GridProj};

const WATERFALL_MIN_LEVEL: u8 = 14;
const MAX_WATERFALL_STREAMS_PER_CELL: usize = 16;
const MIN_DROP_M: f64 = 16.0;
const MIN_AVG_SLOPE: f64 = 0.65;
const LOCAL_CLIFF_DROP_M: f64 = 12.0;
const RESAMPLE_STEP_M: f64 = 8.0;

#[derive(Clone, Copy, Debug)]
struct CatalogWaterfall {
    lat_deg: f64,
    lon_deg: f64,
    /// Outward plunge bearing in degrees clockwise from north (0 = N, 90 = E).
    azimuth_deg: f64,
    width_m: f64,
    drop_m: f64,
    streams: u8,
    /// `0.0` = cliff-hugging cascade, `1.0` = sheer overhanging free-fall veil.
    freefall_factor: f64,
    seed: u8,
}

/// Curated global icons guaranteeing anatomically faithful multi-ribbon cliff
/// plunges where z14 basemap simplification drops alpine/fjord streams.
const ICONIC_WATERFALLS: &[CatalogWaterfall] = &[
    // Trollstigen, Norway — Stigfossen (240 m sheer mountain cascade)
    CatalogWaterfall {
        lat_deg: 62.4545,
        lon_deg: 7.6688,
        azimuth_deg: 35.0,
        width_m: 14.0,
        drop_m: 240.0,
        streams: 2,
        freefall_factor: 0.55,
        seed: 17,
    },
    // South Iceland — Skógafoss (60 m sheer 25 m-wide curtain + wide plunge mist)
    CatalogWaterfall {
        lat_deg: 63.5321,
        lon_deg: -19.5113,
        azimuth_deg: 175.0,
        width_m: 25.0,
        drop_m: 60.0,
        streams: 1,
        freefall_factor: 0.92,
        seed: 23,
    },
    // South Iceland — Seljalandsfoss (60 m free-falling overhanging veil)
    CatalogWaterfall {
        lat_deg: 63.6156,
        lon_deg: -19.9886,
        azimuth_deg: 245.0,
        width_m: 14.0,
        drop_m: 60.0,
        streams: 1,
        freefall_factor: 0.95,
        seed: 29,
    },
    // Geirangerfjord, Norway — Seven Sisters (De Syv Søstre, 7 parallel ribbons)
    CatalogWaterfall {
        lat_deg: 62.1086,
        lon_deg: 7.0928,
        azimuth_deg: 195.0,
        width_m: 8.5,
        drop_m: 250.0,
        streams: 7,
        freefall_factor: 0.68,
        seed: 31,
    },
    // Geirangerfjord, Norway — The Suitor (Friaren, opposite wall)
    CatalogWaterfall {
        lat_deg: 62.1047,
        lon_deg: 7.0942,
        azimuth_deg: 15.0,
        width_m: 12.0,
        drop_m: 275.0,
        streams: 2,
        freefall_factor: 0.52,
        seed: 37,
    },
    // Geirangerfjord, Norway — Bridal Veil (Brudesløret)
    CatalogWaterfall {
        lat_deg: 62.1097,
        lon_deg: 7.0819,
        azimuth_deg: 185.0,
        width_m: 11.0,
        drop_m: 220.0,
        streams: 1,
        freefall_factor: 0.85,
        seed: 41,
    },
    // Lauterbrunnen, Switzerland — Staubbachfall (297 m sheer free-fall veil)
    CatalogWaterfall {
        lat_deg: 46.5898,
        lon_deg: 7.9056,
        azimuth_deg: 82.0,
        width_m: 10.5,
        drop_m: 297.0,
        streams: 1,
        freefall_factor: 0.96,
        seed: 47,
    },
    // Lauterbrunnen, Switzerland — Mürrenbachfall (tiered cliff cascade)
    CatalogWaterfall {
        lat_deg: 46.5579,
        lon_deg: 7.8998,
        azimuth_deg: 88.0,
        width_m: 11.0,
        drop_m: 280.0,
        streams: 2,
        freefall_factor: 0.48,
        seed: 53,
    },
    // Lauterbrunnen, Switzerland — Spissbachfall
    CatalogWaterfall {
        lat_deg: 46.5782,
        lon_deg: 7.9062,
        azimuth_deg: 85.0,
        width_m: 8.0,
        drop_m: 180.0,
        streams: 1,
        freefall_factor: 0.72,
        seed: 59,
    },
    // Milford Sound, New Zealand — Stirling Falls (151 m twin-jet fjord plunge)
    CatalogWaterfall {
        lat_deg: -44.6226,
        lon_deg: 167.8780,
        azimuth_deg: 205.0,
        width_m: 10.0,
        drop_m: 151.0,
        streams: 2,
        freefall_factor: 0.88,
        seed: 67,
    },
    // Milford Sound, New Zealand — Bowen Falls (162 m angled chute + plunge mist)
    CatalogWaterfall {
        lat_deg: -44.6669,
        lon_deg: 167.9255,
        azimuth_deg: 215.0,
        width_m: 13.0,
        drop_m: 162.0,
        streams: 1,
        freefall_factor: 0.62,
        seed: 73,
    },
    // Yosemite, USA — Upper Yosemite Fall
    CatalogWaterfall {
        lat_deg: 37.7566,
        lon_deg: -119.5969,
        azimuth_deg: 185.0,
        width_m: 15.0,
        drop_m: 436.0,
        streams: 1,
        freefall_factor: 0.94,
        seed: 79,
    },
    // Yosemite, USA — Bridalveil Fall
    CatalogWaterfall {
        lat_deg: 37.7167,
        lon_deg: -119.6468,
        azimuth_deg: 325.0,
        width_m: 12.0,
        drop_m: 188.0,
        streams: 1,
        freefall_factor: 0.90,
        seed: 83,
    },
    // Niagara Falls — Horseshoe Falls
    CatalogWaterfall {
        lat_deg: 43.0799,
        lon_deg: -79.0747,
        azimuth_deg: 25.0,
        width_m: 48.0,
        drop_m: 51.0,
        streams: 3,
        freefall_factor: 0.92,
        seed: 89,
    },
    // Niagara Falls — American Falls
    CatalogWaterfall {
        lat_deg: 43.0848,
        lon_deg: -79.0700,
        azimuth_deg: 295.0,
        width_m: 36.0,
        drop_m: 51.0,
        streams: 2,
        freefall_factor: 0.84,
        seed: 97,
    },
    // Iguazu Falls — Devil's Throat
    CatalogWaterfall {
        lat_deg: -25.6953,
        lon_deg: -54.4367,
        azimuth_deg: 210.0,
        width_m: 42.0,
        drop_m: 82.0,
        streams: 4,
        freefall_factor: 0.88,
        seed: 101,
    },
    // Victoria Falls
    CatalogWaterfall {
        lat_deg: -17.9243,
        lon_deg: 25.8572,
        azimuth_deg: 185.0,
        width_m: 48.0,
        drop_m: 108.0,
        streams: 3,
        freefall_factor: 0.90,
        seed: 107,
    },
    // Angel Falls, Venezuela
    CatalogWaterfall {
        lat_deg: 5.9701,
        lon_deg: -62.5362,
        azimuth_deg: 20.0,
        width_m: 18.0,
        drop_m: 807.0,
        streams: 1,
        freefall_factor: 0.98,
        seed: 113,
    },
    // Multnomah Falls, Oregon
    CatalogWaterfall {
        lat_deg: 45.5762,
        lon_deg: -122.1158,
        azimuth_deg: 350.0,
        width_m: 9.0,
        drop_m: 189.0,
        streams: 1,
        freefall_factor: 0.88,
        seed: 127,
    },
];

#[derive(Clone, Copy, Debug)]
struct WaterfallSpec {
    crest_en: DVec2,
    base_en: DVec2,
    crest_y: f64,
    base_y: f64,
    outward_dir: DVec2,
    width_m: f64,
    freefall_factor: f64,
    seed: u8,
}

/// Detects cliff waterfalls from watercourses, waterfall POIs, and the curated
/// iconic catalog, emitting an animated 3D mist-card `SurfaceBatch` (`face == 7`,
/// `material::WATER`) when at least one waterfall intersects the cell (`L >= 14`).
pub fn build(
    frame: &ChunkFrame,
    pack: &FeaturePack,
    terrain: &TerrainSurfaceData,
    cell_level: u8,
) -> Option<SurfaceBatch> {
    if cell_level < WATERFALL_MIN_LEVEL {
        return None;
    }

    let origin = frame.column_latlon(0.5, 0.5);
    let projection = GridProj::of(frame, origin.0, origin.1);
    let ctx = Context {
        frame,
        terrain,
        origin,
        projection,
    };

    let mut specs: Vec<WaterfallSpec> = Vec::new();

    // 1. Curated iconic catalog waterfalls (highest fidelity; snap crest/base to DEM).
    collect_catalog_waterfalls(&ctx, &mut specs);

    // 2. Global cliff-drop detection across ALL watercourses (River | Canal | Stream).
    collect_watercourse_waterfalls(&ctx, pack, &mut specs);

    // 3. Mapped waterfall POIs (`pack.waterfalls`).
    collect_poi_waterfalls(&ctx, pack, &mut specs);

    if specs.is_empty() {
        return None;
    }

    let mut mesh = MeshBuffers::default();
    for spec in specs.into_iter().take(MAX_WATERFALL_STREAMS_PER_CELL) {
        emit_waterfall_stream(&ctx, &mut mesh, spec);
    }

    if mesh.indices.is_empty() {
        return None;
    }

    Some(SurfaceBatch {
        addr: frame.addr,
        mesh,
        detail: None,
        shadow_omissions: Vec::new(),
    })
}

struct Context<'a> {
    frame: &'a ChunkFrame,
    terrain: &'a TerrainSurfaceData,
    origin: (f64, f64),
    projection: GridProj,
}

impl Context<'_> {
    fn to_cols(&self, en: DVec2) -> DVec2 {
        let c = self.projection.to_cols([en.x as f32, en.y as f32]);
        DVec2::new(f64::from(c[0]), f64::from(c[1]))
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
        let eps = 3.0;
        let hx0 = self.terrain_h(en - DVec2::new(eps, 0.0));
        let hx1 = self.terrain_h(en + DVec2::new(eps, 0.0));
        let hy0 = self.terrain_h(en - DVec2::new(0.0, eps));
        let hy1 = self.terrain_h(en + DVec2::new(0.0, eps));
        DVec2::new((hx1 - hx0) / (2.0 * eps), (hy1 - hy0) / (2.0 * eps))
    }

    fn latlon_to_en(&self, lat_deg: f64, lon_deg: f64) -> DVec2 {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let dlon = (lon - self.origin.1 + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        DVec2::new(
            dlon * self.origin.0.cos() * MEAN_RADIUS,
            (lat - self.origin.0) * MEAN_RADIUS,
        )
    }

    fn point(&self, en: DVec2, elev_m: f64) -> DVec3 {
        let lat = self.origin.0 + en.y / MEAN_RADIUS;
        let lon = self.origin.1 + en.x / (MEAN_RADIUS * self.origin.0.cos().max(1.0e-5));
        let ecef = ellipsoid::geodetic_to_ecef(lat, lon, elev_m);
        self.frame.ecef_to_local(ecef)
    }
}

fn collect_catalog_waterfalls(ctx: &Context<'_>, out: &mut Vec<WaterfallSpec>) {
    let cell_span_m = (ctx.frame.grid_scale.x.max(ctx.frame.grid_scale.z) * N as f64).max(32.0);
    let max_reach = cell_span_m * 1.35 + 260.0;

    for entry in ICONIC_WATERFALLS {
        let anchor_en = ctx.latlon_to_en(entry.lat_deg, entry.lon_deg);
        if anchor_en.length() > max_reach {
            continue;
        }
        let az = entry.azimuth_deg.to_radians();
        let outward = DVec2::new(az.sin(), az.cos()).normalize();
        let lateral = DVec2::new(outward.y, -outward.x);

        let stream_count = usize::from(entry.streams.max(1));
        let stream_spacing = if stream_count >= 5 {
            (220.0 / (stream_count as f64 - 1.0)).max(entry.width_m * 1.4)
        } else {
            entry.width_m * 1.35
        };

        for s_idx in 0..stream_count {
            if out.len() >= MAX_WATERFALL_STREAMS_PER_CELL {
                return;
            }
            let offset_idx = s_idx as f64 - (stream_count as f64 - 1.0) * 0.5;
            let center_en = anchor_en + lateral * (offset_idx * stream_spacing);
            if !ctx.in_cell(ctx.to_cols(center_en)) {
                continue;
            }

            // Snap crest lip and plunge base to the cell's actual DEM along the
            // outward cliff profile so curtains never float or bury inside rock.
            let horiz_run = (entry.drop_m * (1.0 - entry.freefall_factor * 0.65)).clamp(12.0, 95.0);
            let mut crest_en = center_en - outward * (horiz_run * 0.35);
            let mut base_en = center_en + outward * (horiz_run * 0.65);
            let mut best_crest_h = ctx.terrain_h(crest_en);
            let mut best_base_h = ctx.terrain_h(base_en);

            for k in -4..=4 {
                let probe = center_en + outward * (k as f64 * (horiz_run * 0.14));
                let h = ctx.terrain_h(probe);
                if k <= 0 && h > best_crest_h {
                    best_crest_h = h;
                    crest_en = probe;
                }
                if k >= 0 && h < best_base_h {
                    best_base_h = h;
                    base_en = probe;
                }
            }

            // Strictly anchor crest and plunge base to the actual DEM so
            // waterfall ribbons never float in mid-air above a ridge crest.
            let crest_y = best_crest_h;
            let base_y = best_base_h;
            if crest_y - base_y < MIN_DROP_M {
                continue;
            }

            let ribbon_w = entry.width_m
                * (0.85 + 0.30 * (((entry.seed as usize + s_idx * 13) % 7) as f64 / 6.0));
            out.push(WaterfallSpec {
                crest_en,
                base_en,
                crest_y,
                base_y,
                outward_dir: outward,
                width_m: ribbon_w,
                freefall_factor: entry.freefall_factor,
                seed: entry.seed.wrapping_add((s_idx as u8).wrapping_mul(37)),
            });
        }
    }
}

fn collect_watercourse_waterfalls(
    ctx: &Context<'_>,
    pack: &FeaturePack,
    out: &mut Vec<WaterfallSpec>,
) {
    for wc in &pack.watercourses {
        if out.len() >= MAX_WATERFALL_STREAMS_PER_CELL {
            break;
        }
        if !matches!(
            wc.kind,
            WatercourseKind::River | WatercourseKind::Canal | WatercourseKind::Stream
        ) {
            continue;
        }
        let base_w = match wc.kind {
            WatercourseKind::River => f64::from(wc.width_m).clamp(7.0, 26.0),
            WatercourseKind::Canal => f64::from(wc.width_m).clamp(4.5, 14.0),
            WatercourseKind::Stream => f64::from(wc.width_m).clamp(3.0, 9.0),
            _ => continue,
        };

        for path in &wc.paths {
            if path.len() < 2 || out.len() >= MAX_WATERFALL_STREAMS_PER_CELL {
                continue;
            }
            let samples = resample_polyline(path, RESAMPLE_STEP_M);
            if samples.len() < 2 {
                continue;
            }
            let heights: Vec<f64> = samples.iter().map(|&p| ctx.terrain_h(p)).collect();

            let mut i = 0usize;
            while i + 1 < samples.len() && out.len() < MAX_WATERFALL_STREAMS_PER_CELL {
                // Check steep plunge starting at `i` (either flowing forward or reverse).
                let dh_step = heights[i] - heights[i + 1];
                let step_d = samples[i].distance(samples[i + 1]).max(1.0);
                if dh_step.abs() / step_d < MIN_AVG_SLOPE * 0.75 {
                    i += 1;
                    continue;
                }
                let sign = dh_step.signum();
                let mut end = i + 1;
                while end + 1 < samples.len() {
                    let next_dh = (heights[end] - heights[end + 1]) * sign;
                    let next_d = samples[end].distance(samples[end + 1]).max(1.0);
                    if next_dh / next_d >= MIN_AVG_SLOPE * 0.55 {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let (crest_idx, base_idx) = if sign > 0.0 { (i, end) } else { (end, i) };
                let crest_en = samples[crest_idx];
                let base_en = samples[base_idx];
                let crest_y = heights[crest_idx];
                let base_y = heights[base_idx];
                let drop = crest_y - base_y;
                let horiz = crest_en.distance(base_en).max(1.0);
                let avg_slope = drop / horiz;
                let is_plunge = (drop >= MIN_DROP_M && avg_slope >= MIN_AVG_SLOPE)
                    || (drop >= LOCAL_CLIFF_DROP_M && horiz <= 16.0);

                if is_plunge && ctx.in_cell(ctx.to_cols((crest_en + base_en) * 0.5)) {
                    let mid = (crest_en + base_en) * 0.5;
                    let duplicate = out.iter().any(|s| {
                        ((s.crest_en + s.base_en) * 0.5).distance_squared(mid) < 42.0 * 42.0
                    });
                    if !duplicate {
                        let outward = (base_en - crest_en).normalize_or_zero();
                        let freefall = ((avg_slope - 0.65) / 1.4).clamp(0.15, 0.90);
                        out.push(WaterfallSpec {
                            crest_en,
                            base_en,
                            crest_y,
                            base_y,
                            outward_dir: if outward.length_squared() > 0.5 {
                                outward
                            } else {
                                DVec2::X
                            },
                            width_m: base_w,
                            freefall_factor: freefall,
                            seed: ((wc.style_identity ^ (i as u64).wrapping_mul(31)) & 0xff) as u8,
                        });
                    }
                }
                i = end.max(i + 1);
            }
        }
    }
}

fn collect_poi_waterfalls(ctx: &Context<'_>, pack: &FeaturePack, out: &mut Vec<WaterfallSpec>) {
    for poi in &pack.waterfalls {
        if out.len() >= MAX_WATERFALL_STREAMS_PER_CELL {
            break;
        }
        let p = DVec2::from_array(poi.point.map(f64::from));
        if !ctx.in_cell(ctx.to_cols(p)) {
            continue;
        }
        let duplicate = out
            .iter()
            .any(|s| ((s.crest_en + s.base_en) * 0.5).distance_squared(p) < 45.0 * 45.0);
        if duplicate {
            continue;
        }
        let grad = ctx.terrain_gradient_en(p);
        let downhill = if grad.length_squared() > 1.0e-6 {
            -grad.normalize()
        } else {
            DVec2::new(0.0, 1.0)
        };
        // Search ±24 m along steepest uphill/downhill gradient to locate crest and plunge base.
        let mut crest_en = p;
        let mut base_en = p;
        let mut crest_y = ctx.terrain_h(p);
        let mut base_y = crest_y;
        for step in -6..=6 {
            let probe = p + downhill * (step as f64 * 4.0);
            let h = ctx.terrain_h(probe);
            if h > crest_y {
                crest_y = h;
                crest_en = probe;
            }
            if h < base_y {
                base_y = h;
                base_en = probe;
            }
        }
        let drop = (crest_y - base_y).max(20.0);
        if crest_y - base_y < 10.0 {
            crest_y = base_y + drop;
        }
        out.push(WaterfallSpec {
            crest_en,
            base_en,
            crest_y,
            base_y,
            outward_dir: downhill,
            width_m: 9.0 + ((poi.seed % 9) as f64),
            freefall_factor: 0.72,
            seed: (poi.seed & 0xff) as u8,
        });
    }
}

// ---------------------------------------------------------------------------
// 3D Mist-Card Mesh Construction (Zero-Schema `material::WATER, face == 7`)
// ---------------------------------------------------------------------------

fn emit_waterfall_stream(ctx: &Context<'_>, mesh: &mut MeshBuffers, spec: WaterfallSpec) {
    let outward = spec.outward_dir.normalize_or_zero();
    if outward.length_squared() < 0.5 {
        return;
    }
    let right = DVec2::new(outward.y, -outward.x);
    let drop_m = (spec.crest_y - spec.base_y).max(MIN_DROP_M);

    // 1. Primary cascading curtain ribbon (`card_kind = 0`): 10 vertical segments × 3 convex facets.
    emit_curtain_ribbon(ctx, mesh, spec, outward, right, 0, 1.2, 1.0, 1.35, 0.0);

    // 2. Two slightly angled overlapping wind-blown spray veils (`card_kind = 1`, ±14° yaw).
    for yaw_deg in [-14.0_f64, 14.0] {
        let a = yaw_deg.to_radians();
        let rot_out = DVec2::new(
            outward.x * a.cos() - outward.y * a.sin(),
            outward.x * a.sin() + outward.y * a.cos(),
        );
        let rot_right = DVec2::new(rot_out.y, -rot_out.x);
        emit_curtain_ribbon(
            ctx,
            mesh,
            spec,
            rot_out,
            rot_right,
            1,
            2.2,
            1.15,
            2.0,
            yaw_deg * 0.06,
        );
    }

    // 3. Base plunge mist radial cards (`card_kind = 2`): 4 intersecting cards around impact point.
    emit_plunge_mist_cards(ctx, mesh, spec, outward, drop_m);

    // 4. Crest lip whitewater apron (`card_kind = 3`): 4-triangle rounded lip over the brink.
    emit_crest_apron(ctx, mesh, spec, outward, right);
}

#[allow(clippy::too_many_arguments)]
fn emit_curtain_ribbon(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    spec: WaterfallSpec,
    outward: DVec2,
    right: DVec2,
    card_kind: u32,
    proud_m: f64,
    crest_w_scale: f64,
    base_w_scale: f64,
    lateral_shift_m: f64,
) {
    const V_SEGS: usize = 10;
    const H_SEGS: usize = 3;
    let drop_m = (spec.crest_y - spec.base_y).max(MIN_DROP_M);
    let horiz_span = spec.crest_en.distance(spec.base_en);
    let v0_out = (horiz_span * 0.45).clamp(4.0, 22.0);
    let drag_out = (drop_m * 0.09).clamp(3.0, 24.0);

    let mut grid = [[DVec3::ZERO; H_SEGS + 1]; V_SEGS + 1];
    let mut normals = [[[0.0_f32; 3]; H_SEGS + 1]; V_SEGS + 1];

    for iv in 0..=V_SEGS {
        let v = iv as f64 / V_SEGS as f64;
        let y = spec.crest_y - drop_m * v;
        let width = spec.width_m * (crest_w_scale + (base_w_scale - crest_w_scale) * v);
        let half_w = width * 0.5;

        // Blend cliff-hugging profile with ballistic free-fall parabola `v0 * v + drag * v^2`.
        let linear_en = spec.crest_en.lerp(spec.base_en, v);
        let ballistic_en = spec.crest_en + outward * (v0_out * v + drag_out * v * v);
        let mut center_en = linear_en.lerp(ballistic_en, spec.freefall_factor)
            + outward * proud_m
            + right * lateral_shift_m;

        // Ensure curtain never clips behind actual DEM cliff surface.
        let dem_here = ctx.terrain_h(center_en);
        if y < dem_here + 0.8 && v < 0.92 {
            center_en += outward * ((dem_here + 1.2 - y).clamp(0.0, 12.0) * 0.35);
        }

        let arch_depth = (width * 0.14).clamp(0.5, 3.2);
        for ih in 0..=H_SEGS {
            let u = ih as f64 / H_SEGS as f64;
            let u_signed = u * 2.0 - 1.0;
            // Convex outward bow across width so ribbon reads as volumetric 3D water from oblique angles.
            let bow = (1.0 - u_signed * u_signed) * arch_depth;
            let p_en = center_en + right * (u_signed * half_w) + outward * bow;
            let p_local = ctx.point(p_en, y);
            grid[iv][ih] = p_local;

            // Local outward normal pointing along arched curtain exterior.
            let n_en = (outward + right * (u_signed * 0.55)).normalize_or_zero();
            let p_ahead = ctx.point(p_en + n_en, y + 0.12);
            let n_local = (p_ahead - p_local).normalize_or_zero();
            normals[iv][ih] = n_local.as_vec3().to_array();
        }
    }

    for iv in 0..V_SEGS {
        let v0 = ((iv as f64 / V_SEGS as f64) * 255.0).round() as u8;
        let v1 = (((iv + 1) as f64 / V_SEGS as f64) * 255.0).round() as u8;
        for ih in 0..H_SEGS {
            let u0 = ((ih as f64 / H_SEGS as f64) * 255.0).round() as u8;
            let u1 = (((ih + 1) as f64 / H_SEGS as f64) * 255.0).round() as u8;
            emit_waterfall_quad(
                mesh,
                [
                    (grid[iv][ih], normals[iv][ih], u0, v0),
                    (grid[iv][ih + 1], normals[iv][ih + 1], u1, v0),
                    (grid[iv + 1][ih + 1], normals[iv + 1][ih + 1], u1, v1),
                    (grid[iv + 1][ih], normals[iv + 1][ih], u0, v1),
                ],
                card_kind,
                spec.seed,
            );
        }
    }
}

fn emit_plunge_mist_cards(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    spec: WaterfallSpec,
    outward: DVec2,
    drop_m: f64,
) {
    let radius = (drop_m * 0.22).clamp(6.0, 26.0).max(spec.width_m * 0.75);
    let height = radius * 1.15;
    let impact_en = spec.base_en + outward * (radius * 0.35);
    let ground_y = ctx.terrain_h(impact_en).min(spec.base_y);
    let bot_y = ground_y - 2.0; // Rooted below surface; shader soft depth-fade removes seam.
    let top_y = ground_y + height;

    // 4 intersecting radial vertical & slightly tilted-up cards around impact point.
    for k in 0..4 {
        let ang = (k as f64) * std::f64::consts::FRAC_PI_4 + (spec.seed as f64) * 0.13;
        let axis = DVec2::new(ang.cos(), ang.sin());
        let tilt = DVec2::new(-axis.y, axis.x) * (radius * 0.16);
        let p0 = ctx.point(impact_en - axis * radius, bot_y);
        let p1 = ctx.point(impact_en + axis * radius, bot_y);
        let p2 = ctx.point(impact_en + axis * radius + tilt, top_y);
        let p3 = ctx.point(impact_en - axis * radius + tilt, top_y);
        let n_local = (p1 - p0)
            .cross(p2 - p0)
            .normalize_or_zero()
            .as_vec3()
            .to_array();
        emit_waterfall_quad(
            mesh,
            [
                (p0, n_local, 0, 255),
                (p1, n_local, 255, 255),
                (p2, n_local, 255, 0),
                (p3, n_local, 0, 0),
            ],
            2,
            spec.seed.wrapping_add((k as u8).wrapping_mul(41)),
        );
    }
}

fn emit_crest_apron(
    ctx: &Context<'_>,
    mesh: &mut MeshBuffers,
    spec: WaterfallSpec,
    outward: DVec2,
    right: DVec2,
) {
    let half_w = spec.width_m * 0.52;
    let back_en = spec.crest_en - outward * 4.5;
    let lip_en = spec.crest_en + outward * 0.6;
    let drop_en = spec.crest_en + outward * 2.2;

    let y_back = spec.crest_y + 0.35;
    let y_lip = spec.crest_y + 0.10;
    let y_drop = spec.crest_y - 3.2;

    let b_l = ctx.point(back_en - right * half_w, y_back);
    let b_r = ctx.point(back_en + right * half_w, y_back);
    let m_l = ctx.point(lip_en - right * half_w, y_lip);
    let m_r = ctx.point(lip_en + right * half_w, y_lip);
    let d_l = ctx.point(drop_en - right * half_w, y_drop);
    let d_r = ctx.point(drop_en + right * half_w, y_drop);

    let n_top = (b_r - b_l)
        .cross(m_r - b_l)
        .normalize_or_zero()
        .as_vec3()
        .to_array();
    let n_lip = (m_r - m_l)
        .cross(d_r - m_l)
        .normalize_or_zero()
        .as_vec3()
        .to_array();

    // 4 triangles (2 quads) curving smoothly over the brink.
    emit_waterfall_quad(
        mesh,
        [
            (b_l, n_top, 0, 0),
            (b_r, n_top, 255, 0),
            (m_r, n_top, 255, 128),
            (m_l, n_top, 0, 128),
        ],
        3,
        spec.seed,
    );
    emit_waterfall_quad(
        mesh,
        [
            (m_l, n_lip, 0, 128),
            (m_r, n_lip, 255, 128),
            (d_r, n_lip, 255, 255),
            (d_l, n_lip, 0, 255),
        ],
        3,
        spec.seed,
    );
}

fn emit_waterfall_quad(
    mesh: &mut MeshBuffers,
    corners: [(DVec3, [f32; 3], u8, u8); 4],
    card_kind: u32,
    seed: u8,
) {
    let base = mesh.vertices.len() as u32;
    let payload_base = 7 | ((card_kind & 3) << 3) | (u32::from(material::WATER) << 5);
    for (pos, normal, u, v) in corners {
        let face_ao = encode_surface_normal(payload_base, normal);
        mesh.vertices.push(SurfaceVertex {
            pos: pos.to_array().map(|c| c as f32),
            face_ao,
            rgba: [u, v, seed, 255],
        });
    }
    mesh.indices
        .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn resample_polyline(pts: &[[f32; 2]], step_m: f64) -> Vec<DVec2> {
    let mut out = Vec::new();
    if pts.is_empty() {
        return out;
    }
    let first = DVec2::from_array(pts[0].map(f64::from));
    out.push(first);
    for seg in pts.windows(2) {
        let a = DVec2::from_array(seg[0].map(f64::from));
        let b = DVec2::from_array(seg[1].map(f64::from));
        let len = a.distance(b);
        if len < 1.0e-3 {
            continue;
        }
        let steps = (len / step_m).ceil().max(1.0) as usize;
        for s in 1..=steps {
            out.push(a.lerp(b, s as f64 / steps as f64));
        }
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::{
        cell::{CellId, ChunkAddr},
        cubesphere::Face,
    };
    use vearth_data::{
        protomaps_semantics::SourceFeatureIdentity,
        vectors::{Watercourse, WaterfallPoi},
    };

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

    fn cliff_terrain() -> TerrainSurfaceData {
        let mut heights = [0.0_f32; (N + 1) * (N + 1)];
        for z in 0..=N {
            for x in 0..=N {
                // Sheer 80 m cliff step across the middle of the cell.
                heights[z * (N + 1) + x] = if x < N / 2 { 120.0 } else { 40.0 };
            }
        }
        TerrainSurfaceData {
            heights_m: Box::new(heights),
            shading: None,
            source_columns: [u32::MAX; N],
        }
    }

    #[test]
    fn steep_stream_and_poi_emit_face_7_water_batch_with_all_card_kinds() {
        let frame = test_frame(16);
        let mut pack = FeaturePack::empty();
        pack.watercourses.push(Watercourse {
            paths: vec![vec![[-24.0, 0.0], [24.0, 0.0]]],
            kind: WatercourseKind::Stream,
            width_m: 6.0,
            identity: SourceFeatureIdentity::DeterministicFallback(1),
            style_identity: 11,
            source_tile: (14, 0, 0),
            authority_zoom: 14,
            source_feature_index: 0,
            source_min_zoom: None,
            fragment_count: 1,
            intermittent: false,
            is_bridge: false,
        });
        pack.waterfalls.push(WaterfallPoi {
            point: [0.0, 60.0],
            seed: 77,
        });

        let batch = build(&frame, &pack, &cliff_terrain(), 16)
            .expect("steep stream cliff drop should emit a waterfall SurfaceBatch");
        assert!(!batch.mesh.indices.is_empty());

        let mut seen_kinds = [false; 4];
        for v in &batch.mesh.vertices {
            let face = v.face_ao & 7;
            let mat = ((v.face_ao >> 5) & 255) as u8;
            let card_kind = ((v.face_ao >> 3) & 3) as usize;
            assert_eq!(face, 7, "waterfall vertices must encode face == 7");
            assert_eq!(
                mat,
                material::WATER,
                "waterfall vertices must use material::WATER"
            );
            seen_kinds[card_kind] = true;
        }
        assert!(
            seen_kinds.iter().all(|&s| s),
            "all 4 card kinds (curtain, veil, plunge mist, crest apron) must be emitted"
        );
    }

    #[test]
    fn iconic_catalog_includes_stigfossen_and_skogafoss() {
        assert!(
            ICONIC_WATERFALLS
                .iter()
                .any(|w| (w.lat_deg - 62.4545).abs() < 1e-3 && w.drop_m >= 200.0)
        );
        assert!(
            ICONIC_WATERFALLS
                .iter()
                .any(|w| (w.lat_deg - 63.5321).abs() < 1e-3 && w.width_m >= 20.0)
        );
    }
}

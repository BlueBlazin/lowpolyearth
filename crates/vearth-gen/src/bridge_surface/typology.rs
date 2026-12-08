//! Regional bridge typology classification and 3D structural member synthesis
//! shared by both catalogued `CanonicalBridge` crossings and uncatalogued OSM
//! `road.is_bridge` fallback crossings.

use super::super::fallback::FallbackCrossing;
use super::{Emitter, Model};
use crate::{
    SurfaceAppearance,
    architecture_catalog::{RegionalFamily, family_for_context},
    material, road_catalog,
};
use glam::{DVec2, DVec3};
use vearth_data::{
    admin_regions::{AdminRegionAtlas, AdminRegionContext},
    bridge_pack::{BridgeMaterial, BridgeStructure},
    vectors::RoadClass,
};

const EPS: f64 = 1.0e-7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BridgeTypology {
    HistoricMasonryArch,
    AlpineStoneViaduct,
    TimberMountainBridge,
    SteelTruss,
    CableStayed,
    Suspension,
    ModernBoxGirder,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ClassifyInput {
    pub lat_rad: f64,
    pub lon_rad: f64,
    pub class: RoadClass,
    pub span_m: f64,
    /// Longest contiguous water-crossing run in metres (`0.0` for dry-land viaducts/overpasses).
    pub water_span_m: f64,
    /// True when both ends of the obstacle span are bounded inside the polyline rather
    /// than cut by a tile boundary (prevents tile-clipped fragments spawning extra towers).
    pub endpoints_bounded: bool,
    pub max_clearance_m: f64,
    pub elev_m: f64,
    pub slope_tan: f64,
    pub tagged_structure: Option<BridgeStructure>,
    pub tagged_material: BridgeMaterial,
    pub seed: u64,
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn is_viaduct_region(family: Option<RegionalFamily>) -> bool {
    matches!(
        family,
        Some(
            RegionalFamily::Alpine
                | RegionalFamily::JulianAlpine
                | RegionalFamily::CentralEurope
                | RegionalFamily::Italian
                | RegionalFamily::BritishIsles
                | RegionalFamily::AtlanticSlate
                | RegionalFamily::Iberian
                | RegionalFamily::PortugueseAtlantic
        )
    )
}

fn is_timber_mountain_region(family: Option<RegionalFamily>) -> bool {
    matches!(
        family,
        Some(
            RegionalFamily::Alpine
                | RegionalFamily::JulianAlpine
                | RegionalFamily::Nordic
                | RegionalFamily::Japanese
                | RegionalFamily::JapaneseSnow
                | RegionalFamily::PacificNorthwest
                | RegionalFamily::NewZealand
        )
    )
}

fn is_historic_stone_region(family: Option<RegionalFamily>) -> bool {
    matches!(
        family,
        Some(
            RegionalFamily::BritishIsles
                | RegionalFamily::AtlanticSlate
                | RegionalFamily::AtlanticEurope
                | RegionalFamily::NorthEuropeanBrick
                | RegionalFamily::CentralEurope
                | RegionalFamily::Alpine
                | RegionalFamily::JulianAlpine
                | RegionalFamily::Italian
                | RegionalFamily::Mediterranean
                | RegionalFamily::Adriatic
                | RegionalFamily::Aegean
                | RegionalFamily::Maltese
                | RegionalFamily::Japanese
                | RegionalFamily::JapaneseSnow
                | RegionalFamily::Iberian
                | RegionalFamily::PortugueseAtlantic
                | RegionalFamily::Balkan
                | RegionalFamily::EastEuropean
        )
    )
}

pub(crate) fn classify(input: ClassifyInput) -> BridgeTypology {
    let context = AdminRegionAtlas::bundled().context_at(input.lat_rad, input.lon_rad);
    let family = context.and_then(family_for_context);

    // Explicit non-Beam catalog structure always takes precedence.
    if let Some(structure) = input.tagged_structure {
        match structure {
            BridgeStructure::Suspension => return BridgeTypology::Suspension,
            BridgeStructure::CableStayed => return BridgeTypology::CableStayed,
            BridgeStructure::Truss => return BridgeTypology::SteelTruss,
            BridgeStructure::Arch => {
                if input.max_clearance_m > 14.0 && is_viaduct_region(family) {
                    return BridgeTypology::AlpineStoneViaduct;
                }
                return BridgeTypology::HistoricMasonryArch;
            }
            BridgeStructure::TiedArch | BridgeStructure::Beam => {}
        }
    }

    match input.tagged_material {
        BridgeMaterial::Wood if input.span_m < 65.0 => {
            return BridgeTypology::TimberMountainBridge;
        }
        BridgeMaterial::Stone | BridgeMaterial::Brick => {
            return if input.max_clearance_m > 14.0 {
                BridgeTypology::AlpineStoneViaduct
            } else {
                BridgeTypology::HistoricMasonryArch
            };
        }
        _ => {}
    }

    // Heuristic Suspension and CableStayed towers require a major vehicular
    // crossing (`Highway | Major`), bounded endpoints, AND either a wide water
    // crossing or a deep canyon/gorge clearance (> 25 m). Dry-land urban rail
    // viaducts and low-clearance road overpasses must never receive suspension
    // pylons or catenary cables.
    let is_major_road = matches!(input.class, RoadClass::Highway | RoadClass::Major);
    let deep_gorge_span = if input.max_clearance_m > 25.0 {
        input.span_m
    } else {
        0.0
    };
    let clear_obstacle_span = input.water_span_m.max(deep_gorge_span);
    if is_major_road && input.endpoints_bounded && clear_obstacle_span > 380.0 {
        return BridgeTypology::Suspension;
    }
    if is_major_road
        && input.endpoints_bounded
        && (input.water_span_m > 200.0 || deep_gorge_span > 160.0)
    {
        return BridgeTypology::CableStayed;
    }

    if input.class == RoadClass::Rail {
        if input.max_clearance_m > 12.0 && is_viaduct_region(family) {
            return BridgeTypology::AlpineStoneViaduct;
        }
        // Overhead steel through-truss cages belong on true river/channel rail
        // crossings or tall gorge spans; flat dry-land urban railway viaducts
        // use masonry arches in historic stone/brick regions or clean box girders.
        if input.water_span_m > 32.0 || input.max_clearance_m > 12.0 {
            return BridgeTypology::SteelTruss;
        }
        if is_historic_stone_region(family) {
            return BridgeTypology::HistoricMasonryArch;
        }
        return BridgeTypology::ModernBoxGirder;
    }

    if input.class == RoadClass::Path
        || (matches!(input.class, RoadClass::Minor | RoadClass::Service) && input.span_m < 38.0)
    {
        if is_timber_mountain_region(family) && (input.elev_m > 450.0 || input.slope_tan > 0.30) {
            return BridgeTypology::TimberMountainBridge;
        }
        if is_historic_stone_region(family) {
            return BridgeTypology::HistoricMasonryArch;
        }
    }

    if input.max_clearance_m > 14.0 && is_viaduct_region(family) {
        return BridgeTypology::AlpineStoneViaduct;
    }

    if is_historic_stone_region(family)
        && ((input.span_m < 70.0 && matches!(input.class, RoadClass::Medium | RoadClass::Minor))
            || (input.span_m < 60.0 && input.class == RoadClass::Major))
    {
        return BridgeTypology::HistoricMasonryArch;
    }

    if (42.0..=160.0).contains(&input.water_span_m)
        && matches!(input.class, RoadClass::Major | RoadClass::Medium)
    {
        return if splitmix(input.seed) % 100 < 55 {
            BridgeTypology::SteelTruss
        } else {
            BridgeTypology::ModernBoxGirder
        };
    }

    if input.span_m < 65.0
        && matches!(input.class, RoadClass::Medium | RoadClass::Minor)
        && is_historic_stone_region(family)
    {
        return BridgeTypology::HistoricMasonryArch;
    }

    BridgeTypology::ModernBoxGirder
}

#[derive(Clone, Copy)]
struct BridgePalette {
    stone: SurfaceAppearance,
    ashlar: SurfaceAppearance,
    timber: SurfaceAppearance,
    shingle: SurfaceAppearance,
    steel: SurfaceAppearance,
    concrete: SurfaceAppearance,
    is_alpine_covered: bool,
}

fn palette_for(
    lat_rad: f64,
    lon_rad: f64,
    context: Option<AdminRegionContext>,
    material_tag: BridgeMaterial,
    seed: u64,
) -> BridgePalette {
    let family = context.and_then(family_for_context);
    let recipe = road_catalog::recipe(lat_rad, lon_rad, context);
    let stone_rgb = recipe.colors[road_catalog::Finish::Stone.index()];
    let clamp_u8 = |v: f32| v.clamp(24.0, 240.0).round() as u8;
    let scale_rgb = |rgb: [f32; 3], k: f32| {
        [
            clamp_u8(rgb[0] * k),
            clamp_u8(rgb[1] * k),
            clamp_u8(rgb[2] * k),
        ]
    };

    let cool_granite = matches!(
        family,
        Some(
            RegionalFamily::Alpine
                | RegionalFamily::JulianAlpine
                | RegionalFamily::Nordic
                | RegionalFamily::Japanese
                | RegionalFamily::JapaneseSnow
                | RegionalFamily::PacificNorthwest
                | RegionalFamily::PortugueseAtlantic
        )
    );
    let stone = match material_tag {
        BridgeMaterial::Brick => SurfaceAppearance {
            material: material::BRICK_WALL,
            tint: scale_rgb(recipe.colors[road_catalog::Finish::Brick.index()], 1.0),
        },
        _ if cool_granite => SurfaceAppearance {
            material: material::STONE_WALL,
            tint: scale_rgb(stone_rgb, 0.94),
        },
        _ => SurfaceAppearance {
            material: material::WEATHERED_LIMESTONE,
            tint: scale_rgb(stone_rgb, 1.02),
        },
    };
    let ashlar = SurfaceAppearance {
        material: material::STONE_SLAB,
        tint: scale_rgb(stone_rgb, 1.14),
    };
    let dark_larch = matches!(
        family,
        Some(RegionalFamily::Alpine | RegionalFamily::JulianAlpine | RegionalFamily::Nordic)
    );
    let timber = SurfaceAppearance {
        material: material::TIMBER_WALL,
        tint: if dark_larch {
            [92, 72, 54]
        } else {
            [118, 90, 64]
        },
    };
    let shingle = SurfaceAppearance {
        material: material::SHINGLE_ROOF,
        tint: [86, 68, 54],
    };
    let steel_tint = match splitmix(seed ^ 0x5354_4545_4c) % 3 {
        0 => [88, 96, 102],
        1 => [72, 92, 86],
        _ => [124, 72, 62],
    };
    let steel = SurfaceAppearance {
        material: material::STEEL,
        tint: steel_tint,
    };
    let concrete = SurfaceAppearance {
        material: material::CONCRETE_PATH,
        tint: [158, 160, 154],
    };
    let is_alpine_covered = matches!(
        family,
        Some(RegionalFamily::Alpine | RegionalFamily::JulianAlpine)
    ) && (splitmix(seed ^ 0x434f_5645_52) % 100) < 35;

    BridgePalette {
        stone,
        ashlar,
        timber,
        shingle,
        steel,
        concrete,
        is_alpine_covered,
    }
}

pub(super) trait Crossing {
    fn total_len(&self) -> f64;
    fn span_start(&self) -> f64;
    fn span_end(&self) -> f64;
    fn bridge_start(&self) -> f64;
    fn bridge_end(&self) -> f64;
    fn width_m(&self) -> f64;
    fn thickness_m(&self) -> f64;
    fn center(&self, s: f64) -> DVec2;
    fn tangent(&self, s: f64) -> DVec2;
    fn point(&self, s: f64, lateral: f64, height: f64) -> DVec3;
    fn deck_height(&self, s: f64) -> f64;
    fn deck_edges(&self, s: f64) -> (f64, f64);
    fn emit_parapets(&self) -> bool;
    fn anchored_endpoints(&self) -> bool;
    fn mercator_phase_m(&self) -> f64;
}

impl Crossing for Model<'_> {
    fn total_len(&self) -> f64 {
        *self.profile.cumulative.last().unwrap_or(&0.0)
    }

    fn span_start(&self) -> f64 {
        self.profile.water_start
    }

    fn span_end(&self) -> f64 {
        self.profile.water_end
    }

    fn bridge_start(&self) -> f64 {
        self.profile.bridge_start
    }

    fn bridge_end(&self) -> f64 {
        self.profile.bridge_end
    }

    fn width_m(&self) -> f64 {
        self.profile.deck_width
    }

    fn thickness_m(&self) -> f64 {
        self.thickness()
    }

    fn center(&self, s: f64) -> DVec2 {
        Model::center(self, s)
    }

    fn tangent(&self, s: f64) -> DVec2 {
        let total = self.total_len();
        let a = Model::center(self, (s - 0.1).max(0.0));
        let b = Model::center(self, (s + 0.1).min(total));
        let d = b - a;
        if d.length_squared() > EPS {
            d.normalize()
        } else {
            DVec2::X
        }
    }

    fn point(&self, s: f64, lateral: f64, height: f64) -> DVec3 {
        Model::point(self, s, lateral, height)
    }

    fn deck_height(&self, s: f64) -> f64 {
        self.height(s)
    }

    fn deck_edges(&self, s: f64) -> (f64, f64) {
        Model::deck_edges(self, s)
    }

    fn emit_parapets(&self) -> bool {
        // Catalogued bridges emit parapets in `deck()` and test that lower-arch
        // `structure()` members stay strictly below the deck.
        false
    }

    fn anchored_endpoints(&self) -> bool {
        true
    }

    fn mercator_phase_m(&self) -> f64 {
        0.0
    }
}

impl Crossing for FallbackCrossing {
    fn total_len(&self) -> f64 {
        *self.cumulative.last().unwrap_or(&0.0)
    }

    fn span_start(&self) -> f64 {
        self.span_start
    }

    fn span_end(&self) -> f64 {
        self.span_end
    }

    fn bridge_start(&self) -> f64 {
        0.0
    }

    fn bridge_end(&self) -> f64 {
        self.total_len()
    }

    fn width_m(&self) -> f64 {
        self.width_m
    }

    fn thickness_m(&self) -> f64 {
        f64::from(super::super::fallback::THICKNESS_M)
    }

    fn center(&self, s: f64) -> DVec2 {
        let total = self.total_len();
        let s = s.clamp(0.0, total);
        let idx = self
            .cumulative
            .partition_point(|&v| v <= s)
            .saturating_sub(1)
            .min(self.points.len().saturating_sub(2));
        let lo = self.cumulative[idx];
        let hi = self.cumulative[idx + 1];
        let t = if hi > lo + EPS {
            ((s - lo) / (hi - lo)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.points[idx].lerp(self.points[idx + 1], t)
    }

    fn tangent(&self, s: f64) -> DVec2 {
        let total = self.total_len();
        let a = self.center((s - 0.1).max(0.0));
        let b = self.center((s + 0.1).min(total));
        let d = b - a;
        if d.length_squared() > EPS {
            d.normalize()
        } else {
            DVec2::X
        }
    }

    fn point(&self, s: f64, lateral: f64, height: f64) -> DVec3 {
        let p = self.center(s);
        let dir = self.tangent(s);
        let offset = p + DVec2::new(-dir.y, dir.x) * lateral;
        DVec3::new(offset.x, height, offset.y)
    }

    fn deck_height(&self, s: f64) -> f64 {
        let idx = self
            .stations
            .partition_point(|st| st.s <= s)
            .saturating_sub(1)
            .min(self.stations.len().saturating_sub(2));
        let a = &self.stations[idx];
        let b = &self.stations[idx + 1];
        let dt = b.s - a.s;
        let t = if dt > EPS {
            ((s - a.s) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        a.deck_y + (b.deck_y - a.deck_y) * t
    }

    fn deck_edges(&self, _s: f64) -> (f64, f64) {
        let half = self.width_m * 0.5;
        (-half, half)
    }

    fn emit_parapets(&self) -> bool {
        true
    }

    fn anchored_endpoints(&self) -> bool {
        self.has_start_ramp && self.has_end_ramp
    }

    fn mercator_phase_m(&self) -> f64 {
        self.mercator_phase_m
    }
}

fn crossing_metrics(crossing: &dyn Crossing, elev_en: &dyn Fn(f64, f64) -> f32) -> (f64, f64, f64) {
    let start = crossing.span_start();
    let end = crossing.span_end();
    let samples = 9usize;
    let mut max_clear = 0.0_f64;
    let mut elev_sum = 0.0_f64;
    let mut elev_count = 0usize;
    let mut max_slope = 0.0_f64;
    for k in 0..samples {
        let t = k as f64 / (samples - 1) as f64;
        let s = start + (end - start) * t;
        let c = crossing.center(s);
        let g = f64::from(elev_en(c.x, c.y));
        if g.is_finite() {
            let d = crossing.deck_height(s);
            max_clear = max_clear.max(d - g);
            elev_sum += g;
            elev_count += 1;
            let side = DVec2::new(-crossing.tangent(s).y, crossing.tangent(s).x);
            let g_l = f64::from(elev_en(c.x + side.x * 8.0, c.y + side.y * 8.0));
            let g_r = f64::from(elev_en(c.x - side.x * 8.0, c.y - side.y * 8.0));
            if g_l.is_finite() && g_r.is_finite() {
                max_slope = max_slope.max((g_l - g_r).abs() / 16.0);
            }
        }
    }
    let avg_elev = if elev_count > 0 {
        elev_sum / elev_count as f64
    } else {
        0.0
    };
    (max_clear, avg_elev, max_slope)
}

pub(super) fn emit_catalog_structure(
    model: &Model<'_>,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) -> Option<()> {
    let (lat_rad, lon_rad) = emitter.frame.column_latlon(0.5, 0.5);
    let span_m = (model.span_end() - model.span_start()).max(1.0);
    let (max_clearance_m, elev_m, slope_tan) = crossing_metrics(model, elev_en);
    let typology = classify(ClassifyInput {
        lat_rad,
        lon_rad,
        class: model.source.class,
        span_m,
        water_span_m: span_m,
        endpoints_bounded: true,
        max_clearance_m,
        elev_m,
        slope_tan,
        tagged_structure: Some(model.source.structure),
        tagged_material: model.source.material,
        seed: model.source.id,
    });
    let context = AdminRegionAtlas::bundled().context_at(lat_rad, lon_rad);
    let palette = palette_for(
        lat_rad,
        lon_rad,
        context,
        model.source.material,
        model.source.id,
    );
    emit_structure(model, typology, palette, emitter, elev_en);
    (!emitter.failed).then_some(())
}

pub(super) fn emit_fallback_structure(
    crossing: &FallbackCrossing,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) -> Option<()> {
    let span_m = crossing.span_end() - crossing.span_start();
    if span_m < 3.5 || crossing.total_len() < 4.0 {
        return Some(());
    }
    let (lat_rad, lon_rad) = emitter.frame.column_latlon(0.5, 0.5);
    let (max_clearance_m, elev_m, slope_tan) = crossing_metrics(crossing, elev_en);
    let endpoints_bounded =
        (crossing.has_start_ramp && crossing.has_end_ramp) || crossing.water_banks_bounded;
    let typology = classify(ClassifyInput {
        lat_rad,
        lon_rad,
        class: crossing.class,
        span_m,
        water_span_m: crossing.water_span_m,
        endpoints_bounded,
        max_clearance_m,
        elev_m,
        slope_tan,
        tagged_structure: None,
        tagged_material: BridgeMaterial::Unknown,
        seed: crossing.seed,
    });
    let context = AdminRegionAtlas::bundled().context_at(lat_rad, lon_rad);
    let palette = palette_for(
        lat_rad,
        lon_rad,
        context,
        BridgeMaterial::Unknown,
        crossing.seed,
    );
    // Keep suspension/cable-stayed towers and cables strictly over the water
    // crossing when a continuous bridge polyline includes dry-land approaches.
    if matches!(
        typology,
        BridgeTypology::Suspension | BridgeTypology::CableStayed
    ) && let (Some(ws), Some(we)) = (crossing.water_start, crossing.water_end)
        && we - ws >= 180.0
    {
        let mut water_only = crossing.clone();
        water_only.span_start = ws;
        water_only.span_end = we;
        emit_structure(&water_only, typology, palette, emitter, elev_en);
    } else {
        emit_structure(crossing, typology, palette, emitter, elev_en);
    }
    (!emitter.failed).then_some(())
}

fn emit_structure(
    crossing: &dyn Crossing,
    typology: BridgeTypology,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    match typology {
        BridgeTypology::HistoricMasonryArch => {
            emit_historic_masonry_arch(crossing, palette, emitter, elev_en);
        }
        BridgeTypology::AlpineStoneViaduct => {
            emit_alpine_stone_viaduct(crossing, palette, emitter, elev_en);
        }
        BridgeTypology::TimberMountainBridge => {
            emit_timber_mountain_bridge(crossing, palette, emitter, elev_en);
        }
        BridgeTypology::SteelTruss => {
            emit_steel_truss(crossing, palette, emitter, elev_en);
        }
        BridgeTypology::CableStayed => {
            emit_cable_stayed(crossing, palette, emitter, elev_en);
        }
        BridgeTypology::Suspension => {
            emit_suspension(crossing, palette, emitter, elev_en);
        }
        BridgeTypology::ModernBoxGirder => {
            emit_modern_box_girder(crossing, palette, emitter, elev_en);
        }
    }
}

/// Computes bay intervals `(s0, s1)` along `[span_start, span_end]`.
/// When both endpoints exist inside the query window, bays divide the span
/// evenly; when clipped across multiple cells, stations snap to global Mercator
/// arclength multiples so neighboring chunks agree at seams.
fn compute_bays(
    crossing: &dyn Crossing,
    target_bay_m: f64,
    min_bays: usize,
    max_bays: usize,
) -> Vec<(f64, f64)> {
    let start = crossing.span_start();
    let end = crossing.span_end();
    let span = end - start;
    if span < 1.0 {
        return Vec::new();
    }
    if crossing.anchored_endpoints() {
        let count = (span / target_bay_m)
            .round()
            .clamp(min_bays as f64, max_bays as f64) as usize;
        let bay = span / count as f64;
        return (0..count)
            .map(|i| (start + bay * i as f64, start + bay * (i + 1) as f64))
            .collect();
    }
    let phase = crossing.mercator_phase_m();
    let k0 = ((start + phase) / target_bay_m).floor() as i64;
    let k1 = ((end + phase) / target_bay_m).ceil() as i64;
    let mut bays = Vec::new();
    for k in k0..k1.min(k0 + max_bays as i64 * 2) {
        let s0 = (k as f64 * target_bay_m - phase).max(start);
        let s1 = ((k + 1) as f64 * target_bay_m - phase).min(end);
        if s1 - s0 >= 2.0 {
            bays.push((s0, s1));
        }
    }
    if bays.is_empty() {
        bays.push((start, end));
    }
    bays
}

fn sample_ground(crossing: &dyn Crossing, s: f64, elev_en: &dyn Fn(f64, f64) -> f32) -> f64 {
    let p = crossing.center(s);
    let h = f64::from(elev_en(p.x, p.y));
    if h.is_finite() {
        h
    } else {
        crossing.deck_height(s) - 5.0
    }
}

/// Emits a vertical tapered frustum pier along `crossing` centered at station `s`,
/// from `bot_y` up to `top_y`, with longitudinal half-lengths `hl_bot/hl_top`
/// and lateral extents `(left_bot, right_bot) .. (left_top, right_top)`.
#[allow(clippy::too_many_arguments)]
fn emit_tapered_pier(
    crossing: &dyn Crossing,
    emitter: &mut Emitter<'_>,
    s: f64,
    hl_bot: f64,
    hl_top: f64,
    left_bot: f64,
    right_bot: f64,
    left_top: f64,
    right_top: f64,
    bot_y: f64,
    top_y: f64,
    mat: SurfaceAppearance,
) {
    if top_y - bot_y < 0.15 {
        return;
    }
    let total = crossing.total_len();
    let s_b0 = (s - hl_bot).max(0.0);
    let s_b1 = (s + hl_bot).min(total);
    let s_t0 = (s - hl_top).max(0.0);
    let s_t1 = (s + hl_top).min(total);
    if s_b1 - s_b0 < 0.1 || s_t1 - s_t0 < 0.1 {
        return;
    }
    let bot = [
        crossing.point(s_b0, left_bot, bot_y),
        crossing.point(s_b1, left_bot, bot_y),
        crossing.point(s_b1, right_bot, bot_y),
        crossing.point(s_b0, right_bot, bot_y),
    ];
    let top = [
        crossing.point(s_t0, left_top, top_y),
        crossing.point(s_t1, left_top, top_y),
        crossing.point(s_t1, right_top, top_y),
        crossing.point(s_t0, right_top, top_y),
    ];
    emitter.prism([bot, top], mat);
}

/// Emits upstream & downstream triangular starling/cutwater noses on a pier,
/// capped with pitched stone pyramids.
#[allow(clippy::too_many_arguments)]
fn emit_cutwaters(
    crossing: &dyn Crossing,
    emitter: &mut Emitter<'_>,
    s: f64,
    half_len: f64,
    left: f64,
    right: f64,
    bot_y: f64,
    cap_y: f64,
    projection_m: f64,
    stone: SurfaceAppearance,
    cap_mat: SurfaceAppearance,
) {
    if cap_y - bot_y < 0.4 {
        return;
    }
    let total = crossing.total_len();
    let s0 = (s - half_len).max(0.0);
    let s1 = (s + half_len).min(total);
    let apex_y = cap_y + 0.55;
    for (edge_lat, dir_sign) in [(left, -1.0_f64), (right, 1.0_f64)] {
        let nose_lat = edge_lat + dir_sign * projection_m;
        let b0 = crossing.point(s0, edge_lat, bot_y);
        let b1 = crossing.point(s1, edge_lat, bot_y);
        let bn = crossing.point(s, nose_lat, bot_y);
        let t0 = crossing.point(s0, edge_lat, cap_y);
        let t1 = crossing.point(s1, edge_lat, cap_y);
        let tn = crossing.point(s, nose_lat, cap_y);
        let tip = crossing.point(s, edge_lat, apex_y);
        if dir_sign < 0.0 {
            emitter.face(&[b0, bn, tn, t0], stone);
            emitter.face(&[bn, b1, t1, tn], stone);
            emitter.face(&[t0, tn, tip], cap_mat);
            emitter.face(&[tn, t1, tip], cap_mat);
        } else {
            emitter.face(&[bn, b0, t0, tn], stone);
            emitter.face(&[b1, bn, tn, t1], stone);
            emitter.face(&[tn, t0, tip], cap_mat);
            emitter.face(&[t1, tn, tip], cap_mat);
        }
    }
}

/// Emits battered stone abutment blocks and 15° flared wing walls at bridge ends.
fn emit_stone_abutments(
    crossing: &dyn Crossing,
    emitter: &mut Emitter<'_>,
    stone: SurfaceAppearance,
    coping: SurfaceAppearance,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let total = crossing.total_len();
    let ends = [
        (crossing.bridge_start(), -1.0_f64),
        (crossing.bridge_end(), 1.0_f64),
    ];
    for (s_end, outward_sign) in ends {
        let deck_y = crossing.deck_height(s_end);
        let ground_y = sample_ground(crossing, s_end, elev_en);
        let top_y = deck_y - crossing.thickness_m();
        let bot_y = ground_y.min(top_y - 0.8) - 2.0;
        let (left, right) = crossing.deck_edges(s_end);
        // Core abutment seat block.
        let s_in = (s_end - outward_sign * 1.1).clamp(0.0, total);
        let s_out = (s_end + outward_sign * 0.6).clamp(0.0, total);
        let (sa, sb) = if s_in <= s_out {
            (s_in, s_out)
        } else {
            (s_out, s_in)
        };
        if sb - sa > 0.15 {
            let bot = [
                crossing.point(sa, left - 0.35, bot_y),
                crossing.point(sb, left - 0.35, bot_y),
                crossing.point(sb, right + 0.35, bot_y),
                crossing.point(sa, right + 0.35, bot_y),
            ];
            let top = [
                crossing.point(sa, left - 0.15, top_y),
                crossing.point(sb, left - 0.15, top_y),
                crossing.point(sb, right + 0.15, top_y),
                crossing.point(sa, right + 0.15, top_y),
            ];
            emitter.prism([bot, top], stone);
        }
        // Two 15° flared wing walls extending 3.5m into embankments.
        let center = crossing.center(s_end);
        let dir = crossing.tangent(s_end) * outward_sign;
        let right_vec = DVec2::new(-crossing.tangent(s_end).y, crossing.tangent(s_end).x);
        let splay = 15.0_f64.to_radians();
        for (edge_lat, side_sign) in [(left, -1.0_f64), (right, 1.0_f64)] {
            let start_en = center + right_vec * edge_lat;
            let wing_dir = (dir * splay.cos() + right_vec * (side_sign * splay.sin())).normalize();
            let wing_n = DVec2::new(-wing_dir.y, wing_dir.x) * 0.32;
            let end_en = start_en + wing_dir * 3.5;
            let end_ground = f64::from(elev_en(end_en.x, end_en.y));
            let end_g = if end_ground.is_finite() {
                end_ground
            } else {
                ground_y
            };
            let h_start = if crossing.emit_parapets() {
                deck_y + 0.90
            } else {
                deck_y - 0.20
            };
            let h_end = (end_g + 0.45).min(h_start);
            let b_start = ground_y.min(top_y - 0.5) - 2.0;
            let b_end = end_g - 1.6;
            let r0 = [
                DVec3::new(start_en.x - wing_n.x, b_start, start_en.y - wing_n.y),
                DVec3::new(start_en.x + wing_n.x, b_start, start_en.y + wing_n.y),
                DVec3::new(start_en.x + wing_n.x, h_start, start_en.y + wing_n.y),
                DVec3::new(start_en.x - wing_n.x, h_start, start_en.y - wing_n.y),
            ];
            let r1 = [
                DVec3::new(end_en.x - wing_n.x, b_end, end_en.y - wing_n.y),
                DVec3::new(end_en.x + wing_n.x, b_end, end_en.y + wing_n.y),
                DVec3::new(end_en.x + wing_n.x, h_end, end_en.y + wing_n.y),
                DVec3::new(end_en.x - wing_n.x, h_end, end_en.y - wing_n.y),
            ];
            emitter.prism([r0, r1], stone);
            // Coping cap along top of wing wall.
            emitter.beam(
                DVec3::new(start_en.x, h_start + 0.07, start_en.y),
                DVec3::new(end_en.x, h_end + 0.07, end_en.y),
                0.76,
                0.14,
                coping,
            );
        }
    }
}

/// Emits continuous stone masonry parapets, overhanging coping cap, and
/// projecting pier pilasters for fallback crossings.
#[allow(clippy::too_many_arguments)]
fn emit_stone_parapets(
    crossing: &dyn Crossing,
    emitter: &mut Emitter<'_>,
    pier_stations: &[f64],
    wall_mat: SurfaceAppearance,
    coping_mat: SurfaceAppearance,
    wall_h: f64,
    refuge_bays: bool,
) {
    let start = crossing.bridge_start();
    let end = crossing.bridge_end();
    let span = end - start;
    if span < 1.0 {
        return;
    }
    let steps = (span / 6.0).ceil().max(1.0) as usize;
    let mut stations = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        stations.push(start + span * i as f64 / steps as f64);
    }
    for pair in stations.windows(2) {
        let (s0, s1) = (pair[0], pair[1]);
        let h0 = crossing.deck_height(s0);
        let h1 = crossing.deck_height(s1);
        let (l0, r0) = crossing.deck_edges(s0);
        let (l1, r1) = crossing.deck_edges(s1);
        for (lat0, lat1) in [(l0 + 0.16, l1 + 0.16), (r0 - 0.16, r1 - 0.16)] {
            // Main masonry wall (0.38m thick x wall_h tall).
            emitter.beam(
                crossing.point(s0, lat0, h0 + wall_h * 0.5),
                crossing.point(s1, lat1, h1 + wall_h * 0.5),
                0.38,
                wall_h,
                wall_mat,
            );
            // Overhanging coping cap (0.48m x 0.14m).
            emitter.beam(
                crossing.point(s0, lat0, h0 + wall_h + 0.07),
                crossing.point(s1, lat1, h1 + wall_h + 0.07),
                0.48,
                0.14,
                coping_mat,
            );
        }
    }
    // Pilasters aligned above each pier (and optional refuge bays on Alpine viaducts).
    for (idx, &s) in pier_stations.iter().enumerate() {
        let h = crossing.deck_height(s);
        let (l, r) = crossing.deck_edges(s);
        for (edge, sign) in [(l + 0.16, -1.0_f64), (r - 0.16, 1.0_f64)] {
            emitter.beam(
                crossing.point(s, edge, h),
                crossing.point(s, edge, h + wall_h + 0.24),
                0.56,
                0.60,
                coping_mat,
            );
            if refuge_bays && idx % 2 == 1 {
                // Projecting stone refuge balcony corbelled outward above alternating piers.
                let out = edge + sign * 0.45;
                let s0 = (s - 1.1).max(start);
                let s1 = (s + 1.1).min(end);
                emitter.beam(
                    crossing.point(s0, out, h - 0.18),
                    crossing.point(s1, out, h - 0.18),
                    0.75,
                    0.36,
                    coping_mat,
                );
                emitter.beam(
                    crossing.point(s0, out + sign * 0.25, h + wall_h * 0.5),
                    crossing.point(s1, out + sign * 0.25, h + wall_h * 0.5),
                    0.34,
                    wall_h,
                    wall_mat,
                );
            }
        }
    }
}

fn emit_steel_railings(
    crossing: &dyn Crossing,
    emitter: &mut Emitter<'_>,
    steel: SurfaceAppearance,
) {
    let start = crossing.bridge_start();
    let end = crossing.bridge_end();
    let span = end - start;
    if span < 1.0 {
        return;
    }
    let steps = (span / 6.0).ceil().max(1.0) as usize;
    for i in 0..steps {
        let s0 = start + span * i as f64 / steps as f64;
        let s1 = start + span * (i + 1) as f64 / steps as f64;
        let h0 = crossing.deck_height(s0);
        let h1 = crossing.deck_height(s1);
        let (l0, r0) = crossing.deck_edges(s0);
        let (l1, r1) = crossing.deck_edges(s1);
        for (lat0, lat1) in [(l0 + 0.12, l1 + 0.12), (r0 - 0.12, r1 - 0.12)] {
            for rail_h in [0.52, 1.02] {
                emitter.beam(
                    crossing.point(s0, lat0, h0 + rail_h),
                    crossing.point(s1, lat1, h1 + rail_h),
                    0.12,
                    0.14,
                    steel,
                );
            }
        }
    }
    let post_count = (span / 3.5).round().clamp(2.0, 64.0) as usize;
    for i in 0..=post_count {
        let s = start + span * i as f64 / post_count as f64;
        let h = crossing.deck_height(s);
        let (l, r) = crossing.deck_edges(s);
        for lat in [l + 0.12, r - 0.12] {
            emitter.beam(
                crossing.point(s, lat, h),
                crossing.point(s, lat, h + 1.08),
                0.12,
                0.12,
                steel,
            );
        }
    }
}

/// 1. Historic Masonry Arch (barrel vaults, projecting voussoirs, cutwaters, abutments, parapets).
fn emit_historic_masonry_arch(
    crossing: &dyn Crossing,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let bays = compute_bays(crossing, 14.0, 1, 12);
    if bays.is_empty() {
        return;
    }
    let thickness = crossing.thickness_m();
    let mut pier_stations = Vec::with_capacity(bays.len() + 1);
    pier_stations.push(bays[0].0);

    for &(s0, s1) in &bays {
        pier_stations.push(s1);
        let bay = s1 - s0;
        let s_mid = (s0 + s1) * 0.5;
        let clearance =
            (crossing.deck_height(s_mid) - sample_ground(crossing, s_mid, elev_en)).max(1.4);
        let rise = (bay * 0.34)
            .clamp(1.4, 5.5)
            .min((clearance - thickness - 0.35).max(0.85));
        let segs = 10usize;
        for step in 0..segs {
            let t0 = step as f64 / segs as f64;
            let t1 = (step + 1) as f64 / segs as f64;
            let st0 = s0 + bay * t0;
            let st1 = s0 + bay * t1;
            let arch_curve = |t: f64| {
                let u = 2.0 * t - 1.0;
                1.0 - (1.0 - u * u).max(0.0).sqrt()
            };
            let rings = [(st0, t0), (st1, t1)].map(|(s, t)| {
                let top = crossing.deck_height(s) - thickness;
                let crown = top - 0.28;
                let intrados = crown - rise * arch_curve(t);
                let (left, right) = crossing.deck_edges(s);
                [
                    crossing.point(s, left, intrados),
                    crossing.point(s, right, intrados),
                    crossing.point(s, right, top),
                    crossing.point(s, left, top),
                ]
            });
            emitter.prism(rings, palette.stone);

            // Projecting dressed-stone voussoir rings (0.18m proud, 0.45m radial depth).
            for side in [-1.0_f64, 1.0_f64] {
                let v_rings = [(st0, t0), (st1, t1)].map(|(s, t)| {
                    let top = crossing.deck_height(s) - thickness;
                    let crown = top - 0.28;
                    let intrados = crown - rise * arch_curve(t);
                    let extrados = (intrados + 0.45).min(top);
                    let (left, right) = crossing.deck_edges(s);
                    let (a_lat, b_lat) = if side < 0.0 {
                        (left - 0.18, left + 0.04)
                    } else {
                        (right - 0.04, right + 0.18)
                    };
                    [
                        crossing.point(s, a_lat, intrados),
                        crossing.point(s, b_lat, intrados),
                        crossing.point(s, b_lat, extrados),
                        crossing.point(s, a_lat, extrados),
                    ]
                });
                emitter.prism(v_rings, palette.ashlar);
            }
        }
    }

    // Rooted masonry piers with upstream/downstream triangular cutwater noses.
    let avg_bay = (crossing.span_end() - crossing.span_start()) / bays.len() as f64;
    let pier_half_len = (avg_bay * 0.075).clamp(0.65, 1.45);
    for (idx, &s) in pier_stations.iter().enumerate() {
        let ground = sample_ground(crossing, s, elev_en);
        let top = crossing.deck_height(s) - thickness;
        let bot = ground - 2.5;
        let (left, right) = crossing.deck_edges(s);
        emit_tapered_pier(
            crossing,
            emitter,
            s,
            pier_half_len + 0.12,
            pier_half_len,
            left - 0.12,
            right + 0.12,
            left,
            right,
            bot,
            top,
            palette.stone,
        );
        // Interior piers get starling cutwaters projecting 0.9m into the channel.
        if idx > 0 && idx + 1 < pier_stations.len() && top - 0.4 > bot + 1.2 {
            let cap_y = (ground + 1.8).clamp(bot + 1.2, top - 0.4);
            emit_cutwaters(
                crossing,
                emitter,
                s,
                pier_half_len,
                left,
                right,
                bot,
                cap_y,
                0.90,
                palette.stone,
                palette.ashlar,
            );
        }
    }

    if crossing.anchored_endpoints() {
        emit_stone_abutments(crossing, emitter, palette.stone, palette.ashlar, elev_en);
    }
    if crossing.emit_parapets() {
        emit_stone_parapets(
            crossing,
            emitter,
            &pier_stations,
            palette.stone,
            palette.ashlar,
            1.05,
            false,
        );
    }
}

/// 2. Alpine Stone Viaduct (high semicircular arches, tall 1:25 tapered piers,
/// cornice stringcourse, and refuge bays above alternating piers).
fn emit_alpine_stone_viaduct(
    crossing: &dyn Crossing,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let bays = compute_bays(crossing, 18.0, 1, 16);
    if bays.is_empty() {
        return;
    }
    let thickness = crossing.thickness_m();
    let mut pier_stations = Vec::with_capacity(bays.len() + 1);
    pier_stations.push(bays[0].0);

    for &(s0, s1) in &bays {
        pier_stations.push(s1);
        let bay = s1 - s0;
        let s_mid = (s0 + s1) * 0.5;
        let clearance =
            (crossing.deck_height(s_mid) - sample_ground(crossing, s_mid, elev_en)).max(3.0);
        let rise = (bay * 0.45)
            .clamp(2.5, 9.5)
            .min((clearance - thickness - 0.5).max(1.8));
        let segs = 10usize;
        for step in 0..segs {
            let t0 = step as f64 / segs as f64;
            let t1 = (step + 1) as f64 / segs as f64;
            let st0 = s0 + bay * t0;
            let st1 = s0 + bay * t1;
            let arch_curve = |t: f64| {
                let u = 2.0 * t - 1.0;
                1.0 - (1.0 - u * u).max(0.0).sqrt()
            };
            let rings = [(st0, t0), (st1, t1)].map(|(s, t)| {
                let top = crossing.deck_height(s) - thickness;
                let crown = top - 0.35;
                let intrados = crown - rise * arch_curve(t);
                let (left, right) = crossing.deck_edges(s);
                [
                    crossing.point(s, left, intrados),
                    crossing.point(s, right, intrados),
                    crossing.point(s, right, top),
                    crossing.point(s, left, top),
                ]
            });
            emitter.prism(rings, palette.stone);

            // Projecting viaduct voussoir ring.
            for side in [-1.0_f64, 1.0_f64] {
                let v_rings = [(st0, t0), (st1, t1)].map(|(s, t)| {
                    let top = crossing.deck_height(s) - thickness;
                    let crown = top - 0.35;
                    let intrados = crown - rise * arch_curve(t);
                    let extrados = (intrados + 0.55).min(top);
                    let (left, right) = crossing.deck_edges(s);
                    let (a_lat, b_lat) = if side < 0.0 {
                        (left - 0.22, left + 0.05)
                    } else {
                        (right - 0.05, right + 0.22)
                    };
                    [
                        crossing.point(s, a_lat, intrados),
                        crossing.point(s, b_lat, intrados),
                        crossing.point(s, b_lat, extrados),
                        crossing.point(s, a_lat, extrados),
                    ]
                });
                emitter.prism(v_rings, palette.ashlar);
            }
        }
    }

    // Tall 1:25 battered masonry piers rooted -3.0m into canyon rock.
    let avg_bay = (crossing.span_end() - crossing.span_start()) / bays.len() as f64;
    let half_top = (avg_bay * 0.08).clamp(0.85, 1.80);
    for &s in &pier_stations {
        let ground = sample_ground(crossing, s, elev_en);
        let top = crossing.deck_height(s) - thickness;
        let bot = ground - 3.0;
        let height = (top - bot).max(1.0);
        let batter = (height / 25.0).min(1.6);
        let (left, right) = crossing.deck_edges(s);
        emit_tapered_pier(
            crossing,
            emitter,
            s,
            half_top + batter,
            half_top,
            left - batter,
            right + batter,
            left,
            right,
            bot,
            top,
            palette.stone,
        );
    }

    // Projecting cornice stringcourse beneath deck edge.
    let start = crossing.bridge_start();
    let end = crossing.bridge_end();
    let steps = ((end - start) / 8.0).ceil().max(1.0) as usize;
    for i in 0..steps {
        let s0 = start + (end - start) * i as f64 / steps as f64;
        let s1 = start + (end - start) * (i + 1) as f64 / steps as f64;
        let h0 = crossing.deck_height(s0) - 0.16;
        let h1 = crossing.deck_height(s1) - 0.16;
        let (l0, r0) = crossing.deck_edges(s0);
        let (l1, r1) = crossing.deck_edges(s1);
        for (lat0, lat1) in [(l0 - 0.14, l1 - 0.14), (r0 + 0.14, r1 + 0.14)] {
            emitter.beam(
                crossing.point(s0, lat0, h0),
                crossing.point(s1, lat1, h1),
                0.32,
                0.30,
                palette.ashlar,
            );
        }
    }

    if crossing.anchored_endpoints() {
        emit_stone_abutments(crossing, emitter, palette.stone, palette.ashlar, elev_en);
    }
    if crossing.emit_parapets() {
        emit_stone_parapets(
            crossing,
            emitter,
            &pier_stations,
            palette.stone,
            palette.ashlar,
            1.10,
            true,
        );
    }
}

/// 3. Timber Mountain Bridge (heavy longitudinal stringers, dry-stone abutments,
/// king/queen-post timber side trusses with X-bracing, optional Alpine shingle roof).
fn emit_timber_mountain_bridge(
    crossing: &dyn Crossing,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let start = crossing.span_start();
    let end = crossing.span_end();
    let span = end - start;
    let thickness = crossing.thickness_m();

    // Heavy longitudinal timber stringers under both edges (and center if wide).
    let steps = (span / 6.0).ceil().max(1.0) as usize;
    for i in 0..steps {
        let s0 = start + span * i as f64 / steps as f64;
        let s1 = start + span * (i + 1) as f64 / steps as f64;
        let h0 = crossing.deck_height(s0) - thickness - 0.24;
        let h1 = crossing.deck_height(s1) - thickness - 0.24;
        let (l0, r0) = crossing.deck_edges(s0);
        let (l1, r1) = crossing.deck_edges(s1);
        for (lat0, lat1) in [(l0 + 0.25, l1 + 0.25), (r0 - 0.25, r1 - 0.25)] {
            emitter.beam(
                crossing.point(s0, lat0, h0),
                crossing.point(s1, lat1, h1),
                0.35,
                0.55,
                palette.timber,
            );
        }
        if crossing.width_m() > 4.2 {
            emitter.beam(
                crossing.point(s0, 0.0, h0),
                crossing.point(s1, 0.0, h1),
                0.32,
                0.50,
                palette.timber,
            );
        }
    }

    // Dry-stone bank abutments + central stone pier if span > 22m.
    if crossing.anchored_endpoints() {
        emit_stone_abutments(crossing, emitter, palette.stone, palette.stone, elev_en);
    }
    if span > 22.0 {
        let piers = ((span / 18.0).ceil() as usize).max(2);
        for i in 1..piers {
            let s = start + span * i as f64 / piers as f64;
            let ground = sample_ground(crossing, s, elev_en);
            let top = crossing.deck_height(s) - thickness - 0.45;
            let (l, r) = crossing.deck_edges(s);
            emit_tapered_pier(
                crossing,
                emitter,
                s,
                0.75,
                0.60,
                l - 0.15,
                r + 0.15,
                l,
                r,
                ground - 2.0,
                top,
                palette.stone,
            );
        }
    }

    if !crossing.emit_parapets() {
        return;
    }

    // King-post / queen-post timber side trusses with X-bracing.
    let panels = (span / 4.0).round().clamp(2.0, 18.0) as usize;
    let covered = palette.is_alpine_covered && (8.0..=42.0).contains(&span);
    let truss_h = if covered { 2.85 } else { 1.35 };
    for i in 0..panels {
        let s0 = start + span * i as f64 / panels as f64;
        let s1 = start + span * (i + 1) as f64 / panels as f64;
        let h0 = crossing.deck_height(s0);
        let h1 = crossing.deck_height(s1);
        let (l0, r0) = crossing.deck_edges(s0);
        let (l1, r1) = crossing.deck_edges(s1);
        for (lat0, lat1) in [(l0 + 0.12, l1 + 0.12), (r0 - 0.12, r1 - 0.12)] {
            // Top handrail / eaves plate + lower sill rail.
            emitter.beam(
                crossing.point(s0, lat0, h0 + truss_h),
                crossing.point(s1, lat1, h1 + truss_h),
                0.22,
                0.20,
                palette.timber,
            );
            emitter.beam(
                crossing.point(s0, lat0, h0 + 0.14),
                crossing.point(s1, lat1, h1 + 0.14),
                0.22,
                0.22,
                palette.timber,
            );
            // X-bracing diagonals in truss panel.
            let brace_top = if covered { 1.35 } else { truss_h };
            emitter.beam(
                crossing.point(s0, lat0, h0 + 0.15),
                crossing.point(s1, lat1, h1 + brace_top),
                0.14,
                0.14,
                palette.timber,
            );
            emitter.beam(
                crossing.point(s0, lat0, h0 + brace_top),
                crossing.point(s1, lat1, h1 + 0.15),
                0.14,
                0.14,
                palette.timber,
            );
        }
        if covered {
            // Pitched Alpine shingle roof panels with 0.45m eaves overhang.
            let ridge_rise = (crossing.width_m() * 0.28).clamp(0.95, 1.85);
            let eave0_l = crossing.point(s0, l0 - 0.45, h0 + truss_h - 0.15);
            let eave1_l = crossing.point(s1, l1 - 0.45, h1 + truss_h - 0.15);
            let eave0_r = crossing.point(s0, r0 + 0.45, h0 + truss_h - 0.15);
            let eave1_r = crossing.point(s1, r1 + 0.45, h1 + truss_h - 0.15);
            let ridge0 = crossing.point(s0, 0.0, h0 + truss_h + ridge_rise);
            let ridge1 = crossing.point(s1, 0.0, h1 + truss_h + ridge_rise);
            // Left and right pitched roof slopes (double-sided for clean underside).
            emitter.face(&[eave0_l, eave1_l, ridge1, ridge0], palette.shingle);
            emitter.face(&[ridge0, ridge1, eave1_l, eave0_l], palette.timber);
            emitter.face(&[ridge0, ridge1, eave1_r, eave0_r], palette.shingle);
            emitter.face(&[eave0_r, eave1_r, ridge1, ridge0], palette.timber);
        }
    }
    for i in 0..=panels {
        let s = start + span * i as f64 / panels as f64;
        let h = crossing.deck_height(s);
        let (l, r) = crossing.deck_edges(s);
        for lat in [l + 0.12, r - 0.12] {
            emitter.beam(
                crossing.point(s, lat, h),
                crossing.point(s, lat, h + truss_h),
                0.20,
                0.20,
                palette.timber,
            );
        }
        if covered {
            // Overhead tie-beam between roof eaves posts.
            emitter.beam(
                crossing.point(s, l + 0.12, h + truss_h - 0.08),
                crossing.point(s, r - 0.12, h + truss_h - 0.08),
                0.20,
                0.20,
                palette.timber,
            );
        }
    }
}

/// 4. Steel Truss (Warren/Pratt truss panels, overhead portal X-bracing,
/// concrete/stone piers with beveled pier caps).
fn emit_steel_truss(
    crossing: &dyn Crossing,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let start = crossing.span_start();
    let end = crossing.span_end();
    let span = end - start;
    if span < 3.0 {
        return;
    }
    let thickness = crossing.thickness_m();
    let depth = (span / 10.0).clamp(4.5, 11.0);
    let panels = (span / 8.5).round().clamp(2.0, 28.0) as usize;
    let overhead_portal = depth >= 5.2;

    // Concrete/stone support piers every <= 55m.
    let pier_bays = compute_bays(crossing, 48.0, 1, 10);
    for (idx, &(s0, s1)) in pier_bays.iter().enumerate() {
        let mut stations = vec![s0];
        if idx + 1 == pier_bays.len() {
            stations.push(s1);
        }
        for s in stations {
            let ground = sample_ground(crossing, s, elev_en);
            let top = crossing.deck_height(s) - thickness;
            let (l, r) = crossing.deck_edges(s);
            let cap_bot = top - 0.90;
            // Beveled hammerhead pier cap.
            emit_tapered_pier(
                crossing,
                emitter,
                s,
                0.90,
                1.25,
                l + 0.25,
                r - 0.25,
                l - 0.35,
                r + 0.35,
                cap_bot,
                top,
                palette.concrete,
            );
            // Twin tapered concrete shafts below cap.
            let mid_offset = ((r - l) * 0.26).max(0.9);
            for offset in [-mid_offset, mid_offset] {
                let p_top = crossing.point(s, offset, cap_bot);
                let g = f64::from(elev_en(p_top.x, p_top.z));
                let bot = if g.is_finite() { g } else { ground } - 2.5;
                emit_tapered_pier(
                    crossing,
                    emitter,
                    s,
                    0.95,
                    0.75,
                    offset - 0.85,
                    offset + 0.85,
                    offset - 0.65,
                    offset + 0.65,
                    bot,
                    cap_bot,
                    palette.concrete,
                );
            }
        }
    }

    // Warren/Pratt truss superstructure along left & right deck edges.
    for i in 0..panels {
        let s0 = start + span * i as f64 / panels as f64;
        let s1 = start + span * (i + 1) as f64 / panels as f64;
        let h0 = crossing.deck_height(s0);
        let h1 = crossing.deck_height(s1);
        let (l0, r0) = crossing.deck_edges(s0);
        let (l1, r1) = crossing.deck_edges(s1);
        let is_start_portal = i == 0;
        let is_end_portal = i + 1 == panels;

        for (lat0, lat1) in [(l0 + 0.18, l1 + 0.18), (r0 - 0.18, r1 - 0.18)] {
            // Bottom chord along deck edge.
            emitter.beam(
                crossing.point(s0, lat0, h0 + 0.22),
                crossing.point(s1, lat1, h1 + 0.22),
                0.45,
                0.45,
                palette.steel,
            );
            if is_start_portal {
                // Inclined portal end-post rising from deck to top chord.
                emitter.beam(
                    crossing.point(s0, lat0, h0 + 0.22),
                    crossing.point(s1, lat1, h1 + depth),
                    0.46,
                    0.46,
                    palette.steel,
                );
            } else if is_end_portal {
                // Inclined portal end-post descending from top chord to deck.
                emitter.beam(
                    crossing.point(s0, lat0, h0 + depth),
                    crossing.point(s1, lat1, h1 + 0.22),
                    0.46,
                    0.46,
                    palette.steel,
                );
            } else {
                // Top chord + alternating Warren diagonal.
                emitter.beam(
                    crossing.point(s0, lat0, h0 + depth),
                    crossing.point(s1, lat1, h1 + depth),
                    0.45,
                    0.45,
                    palette.steel,
                );
                if i % 2 == 0 {
                    emitter.beam(
                        crossing.point(s0, lat0, h0 + 0.25),
                        crossing.point(s1, lat1, h1 + depth),
                        0.28,
                        0.28,
                        palette.steel,
                    );
                } else {
                    emitter.beam(
                        crossing.point(s0, lat0, h0 + depth),
                        crossing.point(s1, lat1, h1 + 0.25),
                        0.28,
                        0.28,
                        palette.steel,
                    );
                }
            }
            // Vertical panel post at interior nodes.
            if i > 0 {
                emitter.beam(
                    crossing.point(s0, lat0, h0 + 0.22),
                    crossing.point(s0, lat0, h0 + depth),
                    0.30,
                    0.30,
                    palette.steel,
                );
            }
        }

        // Overhead portal cross-struts and X-bracing between left & right top chords.
        if overhead_portal && !is_start_portal {
            emitter.beam(
                crossing.point(s0, l0 + 0.18, h0 + depth),
                crossing.point(s0, r0 - 0.18, h0 + depth),
                0.30,
                0.30,
                palette.steel,
            );
            if !is_end_portal {
                emitter.beam(
                    crossing.point(s0, l0 + 0.18, h0 + depth),
                    crossing.point(s1, r1 - 0.18, h1 + depth),
                    0.20,
                    0.20,
                    palette.steel,
                );
                emitter.beam(
                    crossing.point(s0, r0 - 0.18, h0 + depth),
                    crossing.point(s1, l1 + 0.18, h1 + depth),
                    0.20,
                    0.20,
                    palette.steel,
                );
            }
        }
    }

    if crossing.emit_parapets() {
        emit_steel_railings(crossing, emitter, palette.steel);
    }
}

/// Emits a tapered H-frame or A-frame pylon with concrete caisson pedestal,
/// inclined legs, cross-beams, and saddle/finial caps.
#[allow(clippy::too_many_arguments)]
fn emit_pylon(
    crossing: &dyn Crossing,
    emitter: &mut Emitter<'_>,
    s: f64,
    top_y: f64,
    a_frame: bool,
    concrete: SurfaceAppearance,
    steel: SurfaceAppearance,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let deck_y = crossing.deck_height(s);
    let ground = sample_ground(crossing, s, elev_en);
    let (l, r) = crossing.deck_edges(s);
    let half_w = (r - l) * 0.5;
    let leg_base_off = half_w + 0.75;
    let leg_top_off = if a_frame {
        (half_w * 0.18).max(0.65)
    } else {
        (half_w * 0.85).max(1.2)
    };
    let tower_h = (top_y - deck_y).max(12.0);
    let leg_d_bot = (tower_h / 18.0).clamp(1.2, 3.6);
    let leg_d_top = (leg_d_bot * 0.58).max(0.75);

    // Concrete caisson pedestal rooted -3.0m below riverbed/water.
    let caisson_bot = ground - 3.0;
    let caisson_top = (ground + 2.5).min(deck_y - crossing.thickness_m() - 0.2);
    emit_tapered_pier(
        crossing,
        emitter,
        s,
        leg_d_bot * 0.85 + 1.1,
        leg_d_bot * 0.75 + 0.8,
        -leg_base_off - 1.2,
        leg_base_off + 1.2,
        -leg_base_off - 0.9,
        leg_base_off + 0.9,
        caisson_bot,
        caisson_top.max(caisson_bot + 1.0),
        concrete,
    );

    // Tapered inclined legs from caisson top up to pylon crown.
    let leg_start_y = caisson_top.max(caisson_bot + 1.0);
    for sign in [-1.0_f64, 1.0_f64] {
        let lat_bot = sign * leg_base_off;
        let lat_top = sign * leg_top_off;
        emit_tapered_pier(
            crossing,
            emitter,
            s,
            leg_d_bot * 0.55,
            leg_d_top * 0.52,
            lat_bot - leg_d_bot * 0.5,
            lat_bot + leg_d_bot * 0.5,
            lat_top - leg_d_top * 0.5,
            lat_top + leg_d_top * 0.5,
            leg_start_y,
            top_y,
            concrete,
        );
        // Steel cable saddle / finial cap at pylon top.
        emitter.beam(
            crossing.point(s, lat_top, top_y),
            crossing.point(s, lat_top, top_y + 1.35),
            leg_d_top * 0.95,
            leg_d_top * 0.95,
            steel,
        );
    }

    // Horizontal cross-beams (below deck, mid-tower, and upper portal).
    for frac in [-0.04, 0.52, 0.92] {
        let y = deck_y + tower_h * frac;
        if y <= leg_start_y + 0.5 {
            continue;
        }
        let t = ((y - leg_start_y) / (top_y - leg_start_y).max(1.0)).clamp(0.0, 1.0);
        let lat = leg_base_off + (leg_top_off - leg_base_off) * t;
        let beam_d = (leg_d_top * 1.1).clamp(0.8, 2.6);
        emitter.beam(
            crossing.point(s, -lat, y),
            crossing.point(s, lat, y),
            beam_d,
            beam_d * 0.85,
            concrete,
        );
    }
}

/// 5. Cable-Stayed Bridge (tapered A-frame pylons + twin fan stay-cable planes).
fn emit_cable_stayed(
    crossing: &dyn Crossing,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let start = crossing.span_start();
    let end = crossing.span_end();
    let span = end - start;
    if span < 12.0 {
        return;
    }
    let fractions: &[f64] = if span < 140.0 { &[0.50] } else { &[0.30, 0.70] };
    let tower_rise = ((span * 0.45) / 7.5).clamp(18.0, 88.0);
    let stays_per_side = ((span / 18.0).round() as usize).clamp(6, 12);

    for &frac in fractions {
        let s_tower = start + span * frac;
        let h_tower = crossing.deck_height(s_tower);
        let top_y = h_tower + tower_rise;
        emit_pylon(
            crossing,
            emitter,
            s_tower,
            top_y,
            true,
            palette.concrete,
            palette.steel,
            elev_en,
        );
        let (tl, tr) = crossing.deck_edges(s_tower);
        let top_off = ((tr - tl) * 0.5 * 0.18).max(0.65);
        let reach = if fractions.len() == 1 {
            span * 0.46
        } else {
            span * 0.28
        };
        for side_dir in [-1.0_f64, 1.0_f64] {
            for k in 1..=stays_per_side {
                let u = k as f64 / stays_per_side as f64;
                let s_anchor = (s_tower + side_dir * reach * u).clamp(start, end);
                let h_anchor = crossing.deck_height(s_anchor);
                let (al, ar) = crossing.deck_edges(s_anchor);
                let pylon_attach_y = top_y - (1.0 - u) * tower_rise * 0.28;
                for (lat_deck, lat_top) in [(al + 0.2, -top_off), (ar - 0.2, top_off)] {
                    emitter.beam(
                        crossing.point(s_anchor, lat_deck, h_anchor + 0.4),
                        crossing.point(s_tower, lat_top, pylon_attach_y),
                        0.13,
                        0.13,
                        palette.steel,
                    );
                }
            }
        }
    }

    if crossing.emit_parapets() {
        emit_steel_railings(crossing, emitter, palette.steel);
    }
}

/// 6. Suspension Bridge (tapered H-frame pylons, 24-segment parabolic main
/// cables, vertical suspenders, and concrete shore anchorage blocks).
fn emit_suspension(
    crossing: &dyn Crossing,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let start = crossing.span_start();
    let end = crossing.span_end();
    let span = end - start;
    if span < 16.0 {
        return;
    }
    let f0 = 0.20;
    let f1 = 0.80;
    let s_t0 = start + span * f0;
    let s_t1 = start + span * f1;
    let tower_rise = ((span * 0.60) / 9.0).clamp(16.0, 96.0);
    let top0 = crossing.deck_height(s_t0) + tower_rise;
    let top1 = crossing.deck_height(s_t1) + tower_rise;

    for (s_t, top) in [(s_t0, top0), (s_t1, top1)] {
        emit_pylon(
            crossing,
            emitter,
            s_t,
            top,
            false,
            palette.concrete,
            palette.steel,
            elev_en,
        );
    }

    // Concrete shore anchorage blocks rooted -2.5m into embankments.
    for s_end in [start, end] {
        let deck_y = crossing.deck_height(s_end);
        let ground = sample_ground(crossing, s_end, elev_en);
        let (l, r) = crossing.deck_edges(s_end);
        emit_tapered_pier(
            crossing,
            emitter,
            s_end,
            3.5,
            2.4,
            l - 2.2,
            r + 2.2,
            l - 1.5,
            r + 1.5,
            ground - 2.5,
            deck_y + 1.4,
            palette.concrete,
        );
    }

    // Parabolic main cables (24 segments) + vertical suspenders.
    let cable_y = |s: f64| -> f64 {
        let t = ((s - start) / span).clamp(0.0, 1.0);
        let deck = crossing.deck_height(s);
        let low = deck + 3.0;
        if (f0..=f1).contains(&t) {
            let u = (t - f0) / (f1 - f0);
            let top = top0 + (top1 - top0) * u;
            top + (low - top) * (4.0 * u * (1.0 - u))
        } else if t < f0 {
            let u = t / f0;
            deck + 1.2 + (top0 - (deck + 1.2)) * (u * u * 0.35 + u * 0.65)
        } else {
            let u = (1.0 - t) / (1.0 - f1);
            deck + 1.2 + (top1 - (deck + 1.2)) * (u * u * 0.35 + u * 0.65)
        }
    };

    let cable_radius = (span / 1600.0).clamp(0.20, 0.55);
    let segs = 24usize;
    for i in 0..segs {
        let s0 = start + span * i as f64 / segs as f64;
        let s1 = start + span * (i + 1) as f64 / segs as f64;
        let y0 = cable_y(s0);
        let y1 = cable_y(s1);
        let (l0, r0) = crossing.deck_edges(s0);
        let (l1, r1) = crossing.deck_edges(s1);
        let off0 = ((r0 - l0) * 0.5 * 0.85).max(1.2);
        let off1 = ((r1 - l1) * 0.5 * 0.85).max(1.2);
        for sign in [-1.0_f64, 1.0_f64] {
            emitter.beam(
                crossing.point(s0, sign * off0, y0),
                crossing.point(s1, sign * off1, y1),
                cable_radius,
                cable_radius,
                palette.steel,
            );
        }
    }

    let suspender_count = (span / 14.0).round().clamp(8.0, 32.0) as usize;
    for i in 1..suspender_count {
        let s = start + span * i as f64 / suspender_count as f64;
        if (s - s_t0).abs() < 2.5 || (s - s_t1).abs() < 2.5 {
            continue;
        }
        let deck = crossing.deck_height(s);
        let cy = cable_y(s);
        if cy <= deck + 1.2 {
            continue;
        }
        let (l, r) = crossing.deck_edges(s);
        let off = ((r - l) * 0.5 * 0.85).max(1.2);
        for sign in [-1.0_f64, 1.0_f64] {
            emitter.beam(
                crossing.point(s, sign * off, deck + 0.4),
                crossing.point(s, sign * off, cy),
                0.11,
                0.11,
                palette.steel,
            );
        }
    }

    if crossing.emit_parapets() {
        emit_steel_railings(crossing, emitter, palette.steel);
    }
}

/// 7. Modern Box Girder (chamfered concrete box soffit, twin tapered piers
/// with hammerhead caps, concrete/steel crash barriers).
fn emit_modern_box_girder(
    crossing: &dyn Crossing,
    palette: BridgePalette,
    emitter: &mut Emitter<'_>,
    elev_en: &dyn Fn(f64, f64) -> f32,
) {
    let bays = compute_bays(crossing, 32.0, 1, 14);
    if bays.is_empty() {
        return;
    }
    let thickness = crossing.thickness_m();
    let avg_bay = (crossing.span_end() - crossing.span_start()) / bays.len() as f64;
    let box_depth = (avg_bay / 22.0).clamp(0.95, 2.4);

    // Chamfered trapezoidal concrete box soffit beneath the deck.
    let start = crossing.span_start();
    let end = crossing.span_end();
    let steps = ((end - start) / 10.0).ceil().max(1.0) as usize;
    for i in 0..steps {
        let s0 = start + (end - start) * i as f64 / steps as f64;
        let s1 = start + (end - start) * (i + 1) as f64 / steps as f64;
        let rings = [s0, s1].map(|s| {
            let top = crossing.deck_height(s) - thickness;
            let bot = top - box_depth;
            let (l, r) = crossing.deck_edges(s);
            let half = (r - l) * 0.5;
            let mid = (l + r) * 0.5;
            let top_w = half * 0.78;
            let bot_w = half * 0.52;
            [
                crossing.point(s, mid - bot_w, bot),
                crossing.point(s, mid + bot_w, bot),
                crossing.point(s, mid + top_w, top),
                crossing.point(s, mid - top_w, top),
            ]
        });
        emitter.prism(rings, palette.concrete);
    }

    // Twin tapered piers + hammerhead pier caps at bay stations.
    for (idx, &(s0, s1)) in bays.iter().enumerate() {
        let mut stations = Vec::new();
        if idx > 0 || !crossing.anchored_endpoints() {
            stations.push(s0);
        }
        if idx + 1 == bays.len() && !crossing.anchored_endpoints() {
            stations.push(s1);
        }
        for s in stations {
            let ground = sample_ground(crossing, s, elev_en);
            let top = crossing.deck_height(s) - thickness - box_depth;
            let cap_bot = top - 0.85;
            let (l, r) = crossing.deck_edges(s);
            let half = (r - l) * 0.5;
            let mid = (l + r) * 0.5;
            emit_tapered_pier(
                crossing,
                emitter,
                s,
                0.75,
                1.05,
                mid - half * 0.58,
                mid + half * 0.58,
                mid - half * 0.78,
                mid + half * 0.78,
                cap_bot,
                top,
                palette.concrete,
            );
            let shaft_off = (half * 0.42).max(0.75);
            let shafts: &[f64] = if half > 3.2 {
                &[-shaft_off, shaft_off]
            } else {
                &[0.0]
            };
            for &off in shafts {
                emit_tapered_pier(
                    crossing,
                    emitter,
                    s,
                    0.82,
                    0.65,
                    mid + off - 0.72,
                    mid + off + 0.72,
                    mid + off - 0.58,
                    mid + off + 0.58,
                    ground - 2.5,
                    cap_bot,
                    palette.concrete,
                );
            }
        }
    }

    if crossing.anchored_endpoints() {
        emit_stone_abutments(
            crossing,
            emitter,
            palette.concrete,
            palette.concrete,
            elev_en,
        );
    }
    if crossing.emit_parapets() {
        // Jersey concrete barrier + top galvanized steel crash rail.
        let b_steps = ((crossing.bridge_end() - crossing.bridge_start()) / 8.0)
            .ceil()
            .max(1.0) as usize;
        for i in 0..b_steps {
            let s0 = crossing.bridge_start()
                + (crossing.bridge_end() - crossing.bridge_start()) * i as f64 / b_steps as f64;
            let s1 = crossing.bridge_start()
                + (crossing.bridge_end() - crossing.bridge_start()) * (i + 1) as f64
                    / b_steps as f64;
            let h0 = crossing.deck_height(s0);
            let h1 = crossing.deck_height(s1);
            let (l0, r0) = crossing.deck_edges(s0);
            let (l1, r1) = crossing.deck_edges(s1);
            for (lat0, lat1) in [(l0 + 0.16, l1 + 0.16), (r0 - 0.16, r1 - 0.16)] {
                emitter.beam(
                    crossing.point(s0, lat0, h0 + 0.42),
                    crossing.point(s1, lat1, h1 + 0.42),
                    0.30,
                    0.84,
                    palette.concrete,
                );
                emitter.beam(
                    crossing.point(s0, lat0, h0 + 0.96),
                    crossing.point(s1, lat1, h1 + 0.96),
                    0.14,
                    0.12,
                    palette.steel,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tier0::GridProj;
    use vearth_core::{
        cell::{CellId, ChunkAddr},
        ellipsoid,
    };

    fn test_frame(level: u8, lat_deg: f64, lon_deg: f64) -> ChunkFrame {
        let dir = ellipsoid::geodetic_to_ecef(lat_deg.to_radians(), lon_deg.to_radians(), 0.0)
            .normalize();
        ChunkFrame::of(ChunkAddr {
            cell: CellId::from_dir(dir, level),
            k: 0,
        })
    }

    use vearth_core::frame::ChunkFrame;

    #[test]
    fn regional_typology_classifier_matches_iconic_crossings() {
        // Prague Charles Bridge / Paris Seine historic masonry arch.
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 50.0865_f64.to_radians(),
                lon_rad: 14.4114_f64.to_radians(),
                class: RoadClass::Minor,
                span_m: 48.0,
                water_span_m: 48.0,
                endpoints_bounded: true,
                max_clearance_m: 6.0,
                elev_m: 190.0,
                slope_tan: 0.04,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 1,
            }),
            BridgeTypology::HistoricMasonryArch
        );
        // Glenfinnan / Swiss Alpine tall stone railway viaduct.
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 56.8762_f64.to_radians(),
                lon_rad: (-5.4318_f64).to_radians(),
                class: RoadClass::Rail,
                span_m: 120.0,
                water_span_m: 0.0,
                endpoints_bounded: true,
                max_clearance_m: 26.0,
                elev_m: 40.0,
                slope_tan: 0.25,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 2,
            }),
            BridgeTypology::AlpineStoneViaduct
        );
        // Zermatt high-altitude Alpine footbridge -> TimberMountainBridge.
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 46.0207_f64.to_radians(),
                lon_rad: 7.7491_f64.to_radians(),
                class: RoadClass::Path,
                span_m: 18.0,
                water_span_m: 18.0,
                endpoints_bounded: true,
                max_clearance_m: 5.0,
                elev_m: 1620.0,
                slope_tan: 0.35,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 3,
            }),
            BridgeTypology::TimberMountainBridge
        );
        // Major >380m wide water/gorge highway crossing -> Suspension.
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 37.8199_f64.to_radians(),
                lon_rad: (-122.4783_f64).to_radians(),
                class: RoadClass::Highway,
                span_m: 420.0,
                water_span_m: 420.0,
                endpoints_bounded: true,
                max_clearance_m: 60.0,
                elev_m: 0.0,
                slope_tan: 0.05,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 4,
            }),
            BridgeTypology::Suspension
        );
        // Major 190m high-gorge highway crossing -> CableStayed.
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 44.08_f64.to_radians(),
                lon_rad: 3.02_f64.to_radians(),
                class: RoadClass::Highway,
                span_m: 190.0,
                water_span_m: 0.0,
                endpoints_bounded: true,
                max_clearance_m: 40.0,
                elev_m: 350.0,
                slope_tan: 0.15,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 5,
            }),
            BridgeTypology::CableStayed
        );
        // Dry-land London Victorian railway viaduct must stay HistoricMasonryArch
        // (never Suspension or overhead SteelTruss).
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 51.5063_f64.to_radians(),
                lon_rad: (-0.1093_f64).to_radians(),
                class: RoadClass::Rail,
                span_m: 600.0,
                water_span_m: 0.0,
                endpoints_bounded: true,
                max_clearance_m: 5.0,
                elev_m: 6.0,
                slope_tan: 0.01,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 6,
            }),
            BridgeTypology::HistoricMasonryArch
        );
        // Dry-land urban highway overpass must stay ModernBoxGirder (never Suspension/CableStayed).
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 51.5063_f64.to_radians(),
                lon_rad: (-0.1093_f64).to_radians(),
                class: RoadClass::Highway,
                span_m: 480.0,
                water_span_m: 0.0,
                endpoints_bounded: true,
                max_clearance_m: 5.0,
                elev_m: 6.0,
                slope_tan: 0.01,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 7,
            }),
            BridgeTypology::ModernBoxGirder
        );
        // Tile-clipped highway crossing without bounded endpoints must never invent towers.
        assert_eq!(
            classify(ClassifyInput {
                lat_rad: 51.5085_f64.to_radians(),
                lon_rad: (-0.1176_f64).to_radians(),
                class: RoadClass::Highway,
                span_m: 500.0,
                water_span_m: 420.0,
                endpoints_bounded: false,
                max_clearance_m: 8.0,
                elev_m: 4.0,
                slope_tan: 0.01,
                tagged_structure: None,
                tagged_material: BridgeMaterial::Unknown,
                seed: 8,
            }),
            BridgeTypology::ModernBoxGirder
        );
    }

    #[test]
    fn all_seven_typologies_emit_valid_bounded_3d_geometry() {
        let frame = test_frame(16, 46.59, 7.91);
        let (lat, lon) = frame.column_latlon(0.5, 0.5);
        let projection = GridProj::of(&frame, lat, lon);
        let crossing = FallbackCrossing {
            points: vec![DVec2::new(-36.0, 0.0), DVec2::new(36.0, 0.0)],
            cumulative: vec![0.0, 72.0],
            stations: (0..=18)
                .map(|i| {
                    let s = i as f64 * 4.0;
                    super::super::super::fallback::FallbackStation {
                        s,
                        deck_y: 22.0,
                        ground_y: 8.0,
                    }
                })
                .collect(),
            class: RoadClass::Major,
            width_m: 10.0,
            seed: 42,
            span_start: 0.0,
            span_end: 72.0,
            water_span_m: 72.0,
            water_start: Some(0.0),
            water_end: Some(72.0),
            water_banks_bounded: true,
            has_start_ramp: true,
            has_end_ramp: true,
            mercator_phase_m: 0.0,
        };
        let context = AdminRegionAtlas::bundled().context_at(lat, lon);
        let palette = palette_for(lat, lon, context, BridgeMaterial::Unknown, 42);
        for typology in [
            BridgeTypology::HistoricMasonryArch,
            BridgeTypology::AlpineStoneViaduct,
            BridgeTypology::TimberMountainBridge,
            BridgeTypology::SteelTruss,
            BridgeTypology::CableStayed,
            BridgeTypology::Suspension,
            BridgeTypology::ModernBoxGirder,
        ] {
            let mut emitter = Emitter::new(&frame, &projection, &[]);
            emit_structure(&crossing, typology, palette, &mut emitter, &|_, _| 8.0);
            assert!(!emitter.failed, "{typology:?} failed");
            assert!(
                emitter.mesh.indices.len() >= 36,
                "{typology:?} emitted too few triangles: {}",
                emitter.mesh.indices.len() / 3
            );
            assert!(
                emitter
                    .mesh
                    .vertices
                    .iter()
                    .all(|v| v.pos.iter().all(|c| c.is_finite())),
                "{typology:?} emitted non-finite vertices"
            );
        }
    }
}

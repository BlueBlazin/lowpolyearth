//! Select exactly one catalog entry before resolving a building's appearance.
//!
//! Local studies, named places, subdivisions and countries are alternatives,
//! not mutable finish layers. Source use and scale constrain eligibility;
//! observed roof shape is resolved before the selected entry chooses covering.

use crate::architecture_catalog::ResidentialForm;
use crate::architecture_places::PlaceInfluence;
use crate::architecture_recipes::BuildingArchetype;
use crate::architecture_styles::{ArchitectureStyle, ExpressionClass, ProjectionKind, Roofline};
use crate::material;
use crate::regional_architecture::{
    BuildingDesign, ConstructionSystem, DetailFamily, building_location, construction_for_material,
};
use crate::tall_buildings::TallBuildingShape;
use vearth_data::admin_regions::{AdminRegionAtlas, AdminRegionContext};
use vearth_data::climate::ClimateAtlas;
use vearth_data::settlement::{SettlementAtlas, SettlementClass};
use vearth_data::vectors::{Building, BuildingKind, BuildingLandmarkRole, BuildingUse, RoofShape};

/// Selected catalog identity, available to the same renderer's review gallery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesignSource {
    Local {
        key: &'static str,
        fabric: &'static str,
    },
    Place {
        id: &'static str,
        style: &'static str,
    },
    Subdivision {
        country: &'static str,
        label: &'static str,
    },
    Country {
        country: &'static str,
        label: &'static str,
    },
    Industrial,
    Glazed,
    NonDomestic,
    HistoricTower,
    Highrise,
    Unmapped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedBuildingDesign {
    pub design: BuildingDesign,
    pub source: DesignSource,
    pub archetype: &'static str,
}

/// Geospatial facts can be supplied explicitly by controlled catalog reviews.
/// Production obtains these from the source feature's stable geographic anchor.
#[derive(Clone, Copy, Debug)]
pub struct ArchitectureContext {
    pub location: (f64, f64),
    pub administrative: Option<AdminRegionContext>,
    pub settlement: SettlementClass,
}

impl ArchitectureContext {
    pub fn at(location: (f64, f64)) -> Self {
        Self {
            location,
            administrative: AdminRegionAtlas::bundled().context_at(location.0, location.1),
            settlement: SettlementAtlas::bundled().class_at(location.0, location.1),
        }
    }
}

fn hash(mut state: u64) -> u64 {
    state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^ (state >> 31)
}

/// Detects compact historic stone towers, medieval watchtowers, church
/// campaniles, and civic bell towers (San Gimignano, Bern Münster, Florence,
/// historic Asian temple towers) so they resolve as weathered masonry towers
/// rather than modern glass office skyscrapers.
fn is_historic_tower(
    context: ArchitectureContext,
    building: &Building,
    shape: TallBuildingShape,
) -> bool {
    if building.kind == BuildingKind::RoofOnly
        || matches!(
            building.use_kind,
            BuildingUse::Industrial | BuildingUse::Utility
        )
        || shape.area_m2 <= 4.0
        || shape.area_m2 >= 220.0
        || shape.aspect > 2.4
    {
        return false;
    }
    let span = building.height_m - building.min_height_m;
    if span <= 14.0 {
        return false;
    }
    if matches!(
        building.landmark_role,
        BuildingLandmarkRole::Church | BuildingLandmarkRole::CivicHall
    ) && (20.0..=115.0).contains(&building.height_m)
    {
        return true;
    }
    let lat_deg = context.location.0.to_degrees();
    let lon_deg = context.location.1.to_degrees();
    let in_euro_med = (36.0..=52.0).contains(&lat_deg) && (-5.0..=22.0).contains(&lon_deg);
    if in_euro_med
        && context.settlement != SettlementClass::City
        && shape.area_m2 < 180.0
        && building.height_m > 18.0
        && building.height_m <= 68.0
    {
        return true;
    }
    // Compact historic stone/brick towers inside European & Mediterranean city
    // cores (e.g. Bern, Florence, Siena, Bologna): modern office cores require
    // much larger floorplates (> 350 m²).
    let in_historic_euro_city =
        (36.0..=51.5).contains(&lat_deg) && (-8.0..=22.0).contains(&lon_deg);
    if in_historic_euro_city
        && building.use_kind != BuildingUse::Commercial
        && shape.area_m2 < 160.0
        && (20.0..=98.0).contains(&building.height_m)
    {
        return true;
    }
    let in_historic_asia = (24.0..=42.0).contains(&lat_deg) && (100.0..=142.0).contains(&lon_deg);
    in_historic_asia
        && matches!(
            building.landmark_role,
            BuildingLandmarkRole::Temple | BuildingLandmarkRole::CivicHall
        )
        && (20.0..=75.0).contains(&building.height_m)
}

/// Clamps overly saturated wall and roof colors into weathered mineral/earth
/// architectural chroma while preserving intentional chalk whitewash and
/// Cycladic cobalt domes.
pub(crate) fn clamp_architectural_color(rgb: [u8; 3], mat: u8, preserve_cobalt: bool) -> [u8; 3] {
    let is_wall = material::is_architecture_wall(mat);
    let is_roof = material::is_architecture_roof(mat);
    if (!is_wall && !is_roof) || (preserve_cobalt && is_roof) {
        return rgb;
    }
    let r = f32::from(rgb[0]);
    let g = f32::from(rgb[1]);
    let b = f32::from(rgb[2]);
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let chroma = max_c - min_c;
    if chroma <= 1.0 || max_c <= 1.0 {
        return rgb;
    }
    let cool_hue = b > r + 10.0 || g > r + 10.0;
    let garish_red = r > 175.0 && (r - g) > 85.0;
    let (max_chroma, max_sat) = if is_wall {
        if cool_hue {
            (26.0, 0.22)
        } else if mat == material::BRICK_WALL {
            (70.0, 0.48)
        } else if garish_red {
            (62.0, 0.42)
        } else {
            (68.0, 0.44)
        }
    } else if cool_hue {
        (32.0, 0.26)
    } else {
        (78.0, 0.54)
    };

    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let mid = 0.5 * (max_c + min_c);
    // Blend toward a balanced neutral anchor so dark crimson reds land in
    // weathered brick/oxide tones rather than collapsing toward black.
    let grey = lum * 0.60 + mid * 0.40;
    let sat = chroma / max_c;
    if chroma <= max_chroma && sat <= max_sat {
        return rgb;
    }
    let t_chroma = max_chroma / chroma;
    let sat_denom = (chroma - max_sat * (max_c - grey)).max(1.0e-3);
    let t_sat = (max_sat * grey) / sat_denom;
    let t = t_chroma.min(t_sat).clamp(0.0, 1.0);
    let mut out = [
        (grey + (r - grey) * t).clamp(0.0, 245.0),
        (grey + (g - grey) * t).clamp(0.0, 245.0),
        (grey + (b - grey) * t).clamp(0.0, 245.0),
    ];
    // Keep aged red/European brick in realistic fired-clay range (never neon red).
    if is_wall && mat == material::BRICK_WALL && out[0] > 164.0 && out[0] - out[1] > 28.0 {
        let excess = out[0] - 164.0;
        out[0] = 164.0;
        out[1] = (out[1] + excess * 0.15).min(out[0] - 18.0);
        out[2] = (out[2] + excess * 0.10).min(out[1] - 4.0);
    }
    [
        out[0].round().clamp(0.0, 245.0) as u8,
        out[1].round().clamp(0.0, 245.0) as u8,
        out[2].round().clamp(0.0, 245.0) as u8,
    ]
}

fn clamp_design_chroma(design: &mut BuildingDesign, preserve_cobalt: bool) {
    design.wall = clamp_architectural_color(design.wall, design.wall_material, false);
    design.roof = clamp_architectural_color(design.roof, design.roof_material, preserve_cobalt);
    if !preserve_cobalt {
        design.accent = clamp_architectural_color(design.accent, design.wall_material, false);
    }
}

/// Cycladic / Aegean Islands (Santorini Oia, Mykonos, Paros, Naxos).
fn is_cycladic_aegean(lat_deg: f64, lon_deg: f64) -> bool {
    (35.0..=38.5).contains(&lat_deg) && (23.5..=27.5).contains(&lon_deg)
}

/// Identifies non-skyscraper residential/civic/resort buildings in European,
/// Alpine, Japanese, Rockies, and rural village/town contexts that should
/// prefer pitched (`Gabled` / `Hipped` / `Mansard`) silhouettes over flat slabs
/// when no explicit OSM `roof:shape=flat` is present.
fn prefers_pitched_roof(
    context: ArchitectureContext,
    building: &Building,
    shape: TallBuildingShape,
) -> bool {
    if building.roof_shape.is_some()
        || building.kind == BuildingKind::RoofOnly
        || matches!(
            building.use_kind,
            BuildingUse::Industrial | BuildingUse::Utility
        )
    {
        return false;
    }
    let lat_deg = context.location.0.to_degrees();
    let lon_deg = context.location.1.to_degrees();
    if (lat_deg.abs() < 0.01 && lon_deg.abs() < 0.01) || is_cycladic_aegean(lat_deg, lon_deg) {
        return false;
    }
    let span = building.height_m - building.min_height_m;
    if span < 2.6 || shape.area_m2 <= 12.0 {
        return false;
    }
    let in_europe = (35.5..=71.0).contains(&lat_deg) && (-11.0..=32.0).contains(&lon_deg);
    let in_japan = (30.0..=46.0).contains(&lat_deg) && (128.0..=146.5).contains(&lon_deg);
    let in_mountain_na = (43.0..=62.0).contains(&lat_deg) && (-130.0..=-104.0).contains(&lon_deg);
    let rural_or_town = matches!(
        context.settlement,
        SettlementClass::Rural
            | SettlementClass::Village
            | SettlementClass::Town
            | SettlementClass::Suburban
    );
    // Alpine / Rockies / European historic towns, villages, and grand resort
    // chateaux up to ~8 levels (`<= 34.0 m`, strictly below highrise threshold)
    // across residential, commercial/hotel, civic, and multi-part wings.
    if rural_or_town && (in_europe || in_mountain_na) {
        return building.height_m <= 34.0 && shape.area_m2 <= 12_000.0 && shape.aspect <= 8.0;
    }
    if rural_or_town && in_japan {
        return building.height_m <= 20.0 && shape.area_m2 <= 2_600.0 && shape.aspect <= 5.5;
    }
    // Historic European town centers classified as City: cover
    // low-to-mid-rise perimeter blocks and commercial/civic wings (e.g. Colmar).
    if in_europe
        && building.height_m <= 24.0
        && shape.area_m2 <= 4_500.0
        && shape.aspect <= 6.5
        && matches!(
            building.use_kind,
            BuildingUse::Residential
                | BuildingUse::Civic
                | BuildingUse::Commercial
                | BuildingUse::Unknown
        )
    {
        return true;
    }
    // In Japanese City cores, only low-rise domestic/traditional houses prefer
    // pitched roofs; modern mid-rises (> 11.5 m) and commercial/unknown city
    // blocks default to crisp flat parapet roofs.
    if in_japan
        && building.height_m <= 11.5
        && shape.area_m2 <= 450.0
        && shape.aspect <= 4.0
        && matches!(
            building.use_kind,
            BuildingUse::Residential | BuildingUse::Civic
        )
    {
        return true;
    }
    // Rural/village residential stock in other pitched-roof regions (e.g. NZ, Canada).
    building.height_m <= 18.5
        && shape.area_m2 <= 1_400.0
        && shape.aspect <= 5.5
        && matches!(
            context.settlement,
            SettlementClass::Rural | SettlementClass::Village
        )
        && matches!(
            building.use_kind,
            BuildingUse::Residential | BuildingUse::Civic | BuildingUse::Unknown
        )
        && context.administrative.is_some_and(|admin| {
            matches!(
                admin.country_name,
                "Canada" | "New Zealand" | "United Kingdom" | "Ireland" | "Switzerland" | "Austria"
            )
        })
}

fn preferred_pitched_shape(shape: TallBuildingShape, height_m: f32, state: u64) -> RoofShape {
    // Large resort chateaux, hotels, and perimeter town blocks favour steep
    // mansard or hipped silhouettes; compact houses favour gabled/hipped roofs.
    if shape.area_m2 >= 900.0 || height_m >= 18.0 {
        if hash(state ^ 0x5049_5443_484d) % 100 < 68 {
            RoofShape::Mansard
        } else {
            RoofShape::Hipped
        }
    } else if shape.aspect <= 1.25 && shape.area_m2 >= 180.0 {
        if hash(state ^ 0x5049_5443_4848) % 100 < 72 {
            RoofShape::Hipped
        } else {
            RoofShape::Gabled
        }
    } else if hash(state ^ 0x5049_5443_4847) % 100 < 64 {
        RoofShape::Gabled
    } else {
        RoofShape::Hipped
    }
}

#[derive(Clone, Copy)]
struct Requirements {
    industrial: bool,
    glazed: bool,
    large: bool,
    domestic: bool,
    use_kind: BuildingUse,
    height_m: f32,
    area_m2: f32,
    highrise_height: Option<f32>,
}

impl Requirements {
    fn from_source(building: &Building, shape: TallBuildingShape) -> Self {
        let industrial = matches!(
            building.use_kind,
            BuildingUse::Industrial | BuildingUse::Utility
        );
        let span = building.height_m - building.min_height_m;
        let height = if building.kind.is_part() {
            building.height_m
        } else {
            span
        };
        Self {
            industrial,
            use_kind: building.use_kind,
            height_m: building.height_m,
            area_m2: shape.area_m2,
            highrise_height: (building.kind != BuildingKind::RoofOnly
                && !industrial
                && span >= 2.4
                && height.is_finite()
                && height >= crate::highrise::MIN_HEIGHT_M)
                .then_some(height),
            glazed: !industrial
                && building.height_m >= 60.0
                && building.use_kind == BuildingUse::Commercial,
            large: building.height_m >= 19.0 || shape.area_m2 >= 900.0,
            domestic: matches!(
                building.use_kind,
                BuildingUse::Residential | BuildingUse::Unknown
            ) && building.kind != BuildingKind::RoofOnly,
        }
    }

    fn permits(self, archetype: &BuildingArchetype) -> bool {
        if !archetype
            .applicability
            .permits(self.use_kind, self.height_m, self.area_m2)
            || (self.use_kind == BuildingUse::Residential
                && archetype.facade.is_some_and(|system| !system.residential()))
        {
            return false;
        }
        // Ordinary-stock scope supplies no evidence for a tower envelope.
        // Explicit use/scale admission may describe a high-rise, including an
        // authored non-panel facade; the generic prior is a separate provider.
        if self.highrise_height.is_some() && archetype.applicability.ordinary_stock {
            return false;
        }
        if self.large {
            !matches!(
                archetype.form,
                ResidentialForm::TimberPitch
                    | ResidentialForm::TimberMetal
                    | ResidentialForm::EarthFlat
                    | ResidentialForm::EarthPitch
            )
        } else {
            true
        }
    }

    fn roof(self, building: &Building, suggested: RoofShape) -> RoofShape {
        if let Some(observed) = building.roof_shape {
            return observed;
        }
        if building.kind == BuildingKind::RoofOnly
            && (building.height_m - building.min_height_m < 1.8 || building.height_m > 28.0)
        {
            return RoofShape::Flat;
        }
        if building.use_kind == BuildingUse::Utility {
            return RoofShape::Flat;
        }
        if self.industrial {
            return RoofShape::Gabled;
        }
        if building.height_m >= 28.0 || (self.large && suggested == RoofShape::Skillion) {
            RoofShape::Flat
        } else {
            suggested
        }
    }
}

// An enum makes competing providers mutually exclusive. Resolving one arm
// never calls another provider or writes into a previously resolved design.
enum CatalogChoice {
    Local(crate::regional_finishes::LocalRecipe),
    Place {
        influence: PlaceInfluence,
        infill: bool,
    },
    Archetype {
        archetype: &'static BuildingArchetype,
        source: DesignSource,
    },
    Generic(DesignSource),
    HistoricTower,
    Highrise(crate::highrise::System),
}

enum PlaceRecipe {
    Archetype(&'static BuildingArchetype),
    Legacy,
}

impl CatalogChoice {
    fn select(
        context: ArchitectureContext,
        requirements: Requirements,
        building: &Building,
        shape: TallBuildingShape,
        state: u64,
    ) -> Self {
        if requirements.industrial {
            return Self::Generic(DesignSource::Industrial);
        }
        if is_historic_tower(context, building, shape) {
            return Self::HistoricTower;
        }
        if requirements.domestic && !requirements.large {
            if let Some(recipe) = crate::regional_finishes::recipe_at(context.location, state) {
                return Self::Local(recipe);
            }
        }
        if building.kind != BuildingKind::RoofOnly {
            let admission = (hash(state ^ 0x4c4f_4341_4c53_5459) >> 40) as f32 / 16_777_216.0;
            let selected = crate::architecture_places::select_at(
                context.location.0,
                context.location.1,
                |place| {
                    // A local study owns its identity's geography as well as
                    // its finishes; the superseded broad extent cannot return.
                    if crate::regional_finishes::owns_place(place.source_id, place.style_key)
                        || (place.scope_tier == crate::architecture_places::PlaceScope::City
                            && matches!(
                                context.settlement,
                                SettlementClass::Rural | SettlementClass::Village
                            ))
                        || building.height_m > place.max_height_m
                        || shape.area_m2 > place.max_footprint_m2
                    {
                        return None;
                    }
                    if let Some(profile) =
                        crate::architecture_recipes::for_place(place.source_id, place.style_key)
                    {
                        return profile
                            .archetype(state, |a| requirements.permits(a))
                            .map(PlaceRecipe::Archetype);
                    }
                    if requirements.highrise_height.is_some()
                        || (!requirements.domestic && requirements.large)
                        || (requirements.large
                            && place.style.profile().wall_material.is_some_and(|m| {
                                matches!(
                                    m,
                                    material::TIMBER_WALL
                                        | material::SIDING_WALL
                                        | material::EARTHEN_PLASTER
                                )
                            }))
                    {
                        return None;
                    }
                    Some(PlaceRecipe::Legacy)
                },
                |place| admission < place.strength * place.palette_confidence,
            );
            if let Some((place, archetype)) = selected {
                if let PlaceRecipe::Archetype(archetype) = archetype {
                    return Self::Archetype {
                        archetype,
                        source: DesignSource::Place {
                            id: place.source_id,
                            style: place.style_key,
                        },
                    };
                }
                let infill = (hash(state ^ 0x494e_4649_4c4c_4558) >> 40) as f32 / 16_777_216.0
                    < place.contemporary_infill;
                return Self::Place {
                    influence: place,
                    infill,
                };
            }
        }
        if let Some(admin) = context.administrative {
            for (profile, regional) in [
                (crate::architecture_recipes::for_region(admin), true),
                (
                    crate::architecture_recipes::for_country(admin.country_name),
                    false,
                ),
            ] {
                if let Some(profile) = profile {
                    if let Some(archetype) =
                        profile.archetype(context.settlement, state, |a| requirements.permits(a))
                    {
                        let source = if regional {
                            DesignSource::Subdivision {
                                country: profile.country,
                                label: profile.label,
                            }
                        } else {
                            DesignSource::Country {
                                country: profile.country,
                                label: profile.label,
                            }
                        };
                        return Self::Archetype { archetype, source };
                    }
                }
            }
        }
        if let Some(height) = requirements.highrise_height {
            return Self::Highrise(crate::highrise::fallback_system_for_location(
                building.use_kind,
                height,
                building.seed,
                building.height_m >= 60.0
                    && context.settlement == SettlementClass::City
                    && state % 5 == 0,
                context.location,
            ));
        }
        if requirements.glazed {
            return Self::Generic(DesignSource::Glazed);
        }
        if !requirements.domestic {
            return Self::Generic(DesignSource::NonDomestic);
        }
        Self::Generic(DesignSource::Unmapped)
    }

    fn suggested_roof(&self, state: u64) -> RoofShape {
        match self {
            Self::Local(recipe) => recipe.suggested_roof(state),
            Self::Place { influence, infill } => {
                if *infill {
                    RoofShape::Flat
                } else {
                    influence
                        .style
                        .profile()
                        .inferred_roof
                        .unwrap_or(RoofShape::Gabled)
                }
            }
            Self::Archetype { archetype, .. } => archetype.suggested_roof(state),
            Self::Generic(DesignSource::Industrial) => RoofShape::Gabled,
            Self::Generic(_) => RoofShape::Flat,
            Self::HistoricTower => {
                if hash(state ^ 0x544f_5745_5243) % 100 < 55 {
                    RoofShape::Hipped
                } else {
                    RoofShape::Flat
                }
            }
            Self::Highrise(_) => RoofShape::Flat,
        }
    }

    fn resolve(self, roof: RoofShape, state: u64, location: (f64, f64)) -> ResolvedBuildingDesign {
        let (design, source, archetype) = match self {
            Self::Local(recipe) => (
                recipe.resolve(roof, state),
                DesignSource::Local {
                    key: recipe.key(),
                    fabric: recipe.fabric_name(),
                },
                recipe.fabric_name(),
            ),
            Self::Place { influence, infill } => (
                resolve_place(influence, infill, roof, state),
                DesignSource::Place {
                    id: influence.source_id,
                    style: influence.style_key,
                },
                if infill {
                    "named-place contemporary infill"
                } else {
                    influence.style_key
                },
            ),
            Self::Archetype { archetype, source } => {
                (archetype.resolve(roof, state), source, archetype.name)
            }
            Self::Generic(source) => (
                resolve_generic(source, roof, state, location),
                source,
                match source {
                    DesignSource::Industrial => "industrial envelope",
                    DesignSource::Glazed => "glazed envelope",
                    DesignSource::NonDomestic => "non-domestic mineral envelope",
                    _ => "unspecified envelope",
                },
            ),
            Self::HistoricTower => (
                resolve_historic_tower(roof, state),
                DesignSource::HistoricTower,
                "historic hilltown stone watchtower",
            ),
            Self::Highrise(system) => {
                let profile = system.profile();
                (
                    BuildingDesign {
                        construction: if system.residential() {
                            ConstructionSystem::Concrete
                        } else {
                            ConstructionSystem::Glazed
                        },
                        detail: DetailFamily::Modern,
                        facade: Some(system),
                        wall_material: material::PANEL_WALL,
                        wall: profile.wall,
                        accent: profile.trim,
                        joinery: profile.trim,
                        glass: profile.glass,
                        inferred_roof: roof,
                        roof_material: if roof == RoofShape::Flat {
                            material::FLAT_ROOF
                        } else {
                            material::METAL_ROOF
                        },
                        roof: [139, 149, 152],
                        weathering: 8,
                        ..Default::default()
                    },
                    DesignSource::Highrise,
                    "procedural high-rise envelope",
                )
            }
        };
        ResolvedBuildingDesign {
            design,
            source,
            archetype,
        }
    }
}

fn resolve_place(
    place: PlaceInfluence,
    infill: bool,
    roof: RoofShape,
    state: u64,
) -> BuildingDesign {
    let profile = place.style.profile();
    let colors = place.style.colors(hash(state ^ 0x5041_4c45_5454_4553));
    let wall_material = profile.wall_material.unwrap_or(material::PLASTER_WALL);
    let construction = construction_for_material(wall_material);
    let detail = if infill {
        DetailFamily::Plain
    } else if matches!(
        profile.projection,
        ProjectionKind::TimberBay | ProjectionKind::Gallery
    ) && construction == ConstructionSystem::Timber
    {
        DetailFamily::Timber
    } else if profile.projection == ProjectionKind::Balcony {
        DetailFamily::Balcony
    } else if matches!(profile.roofline, Roofline::DeepEave | Roofline::TieredHip)
        || profile.projection == ProjectionKind::ScreenBay
    {
        DetailFamily::Shaded
    } else if profile.expression == ExpressionClass::Heritage {
        DetailFamily::Classical
    } else {
        DetailFamily::Plain
    };
    BuildingDesign {
        style: if infill {
            ArchitectureStyle::Contemporary
        } else {
            place.style
        },
        expression: if infill {
            0
        } else {
            (place.character_confidence * 255.0).round() as u8
        },
        construction,
        detail,
        wall_material,
        roof_material: if roof == RoofShape::Flat {
            material::FLAT_ROOF
        } else {
            profile.roof_material.unwrap_or(material::ROOF)
        },
        wall: colors.wall,
        accent: colors.trim,
        joinery: colors.joinery,
        glass: colors.glass,
        // A pitched covering's pigment says nothing about an unobserved flat
        // terrace. Legacy place entries without that role use neutral concrete.
        roof: if roof == RoofShape::Flat {
            [145, 145, 140]
        } else {
            colors.roof
        },
        inferred_roof: roof,
        ..Default::default()
    }
}

fn resolve_historic_tower(roof: RoofShape, state: u64) -> BuildingDesign {
    let slot = ((state >> 12) & 3) as usize;
    let wall = [
        [186, 168, 136],
        [176, 155, 124],
        [194, 177, 145],
        [168, 149, 121],
    ][slot];
    let roof_color = if roof == RoofShape::Flat {
        [154, 142, 122]
    } else {
        [[148, 88, 62], [158, 96, 68], [138, 82, 58], [152, 92, 66]][slot]
    };
    BuildingDesign {
        style: ArchitectureStyle::Contemporary,
        expression: 0,
        facade: None,
        construction: ConstructionSystem::Masonry,
        detail: DetailFamily::Classical,
        wall_material: material::WEATHERED_LIMESTONE,
        wall,
        accent: [198, 182, 152],
        joinery: [76, 64, 52],
        glass: [36, 38, 36],
        inferred_roof: roof,
        roof_material: if roof == RoofShape::Flat {
            material::FLAT_ROOF
        } else {
            material::TILE_ROOF
        },
        roof: roof_color,
        weathering: 52 + ((state >> 24) & 31) as u8,
        ..Default::default()
    }
}

fn resolve_generic(
    source: DesignSource,
    roof: RoofShape,
    state: u64,
    location: (f64, f64),
) -> BuildingDesign {
    let pitched_nondomestic = source == DesignSource::NonDomestic && roof != RoofShape::Flat;
    let lat_deg = location.0.to_degrees();
    let lon_deg = location.1.to_degrees();
    let continental_europe = (41.0..=50.5).contains(&lat_deg) && (-4.0..=18.0).contains(&lon_deg);
    let terracotta_europe = pitched_nondomestic && continental_europe && (state & 3) != 0;
    let (construction, detail, wall_material, wall, pitched_material) = match source {
        DesignSource::Industrial => (
            ConstructionSystem::Industrial,
            DetailFamily::Industrial,
            material::PANEL_WALL,
            [180, 184, 181],
            material::METAL_ROOF,
        ),
        DesignSource::NonDomestic if pitched_nondomestic => (
            ConstructionSystem::Masonry,
            DetailFamily::Classical,
            material::STONE_WALL,
            [196, 186, 166],
            if terracotta_europe {
                material::TILE_ROOF
            } else {
                material::SLATE_ROOF
            },
        ),
        DesignSource::NonDomestic => (
            ConstructionSystem::Concrete,
            DetailFamily::Modern,
            material::PANEL_WALL,
            [179, 175, 163],
            material::METAL_ROOF,
        ),
        DesignSource::Glazed => (
            ConstructionSystem::Glazed,
            DetailFamily::Modern,
            material::PANEL_WALL,
            [149, 159, 164],
            material::METAL_ROOF,
        ),
        _ => (
            ConstructionSystem::Rendered,
            DetailFamily::Plain,
            material::PLASTER_WALL,
            [195, 195, 190],
            material::ROOF,
        ),
    };
    let facade = match source {
        DesignSource::Glazed => Some(match state % 4 {
            0 => crate::highrise::System::ClearOffice,
            1 => crate::highrise::System::SilverOffice,
            2 => crate::highrise::System::BronzeOffice,
            _ => crate::highrise::System::HorizontalOffice,
        }),
        DesignSource::NonDomestic if !pitched_nondomestic => {
            Some(crate::highrise::System::StoneOffice)
        }
        _ => None,
    };
    let palette = facade.map(crate::highrise::System::profile);
    let roof_color = if terracotta_europe {
        if state & 1 == 0 {
            [152, 84, 58]
        } else {
            [138, 76, 54]
        }
    } else if pitched_nondomestic {
        if state & 1 == 0 {
            [68, 92, 84]
        } else {
            [82, 90, 94]
        }
    } else {
        [139, 149, 152]
    };
    BuildingDesign {
        construction,
        detail,
        facade,
        wall_material,
        wall: palette.map_or(wall, |p| p.wall),
        glass: palette.map_or([62, 70, 69], |p| p.glass),
        joinery: palette.map_or([72, 78, 70], |p| p.trim),
        inferred_roof: roof,
        roof_material: if roof == RoofShape::Flat {
            material::FLAT_ROOF
        } else {
            pitched_material
        },
        roof: roof_color,
        weathering: 8 + ((state >> 24) & 31) as u8,
        ..Default::default()
    }
}

pub fn building_design(
    building: &Building,
    origin: (f64, f64),
    shape: TallBuildingShape,
) -> BuildingDesign {
    resolve_building_design(
        building,
        ArchitectureContext::at(building_location(building, origin)),
        shape,
    )
    .design
}

/// The sole production resolver; controlled reviews call the same function.
/// After a provider resolves surfaces, only geometric expression and exposure
/// are constrained here. No downstream catalog may repaint the selected result.
pub fn resolve_building_design(
    building: &Building,
    context: ArchitectureContext,
    shape: TallBuildingShape,
) -> ResolvedBuildingDesign {
    let state = hash(building.seed ^ 0x454e_5630_3642_4c44);
    let requirements = Requirements::from_source(building, shape);
    let choice = CatalogChoice::select(context, requirements, building, shape, state);
    let is_historic_tower = matches!(choice, CatalogChoice::HistoricTower);
    let lat_deg = context.location.0.to_degrees();
    let lon_deg = context.location.1.to_degrees();
    let in_japan = (30.0..=46.0).contains(&lat_deg) && (128.0..=146.5).contains(&lon_deg);
    let modern_japan_city = !is_historic_tower
        && in_japan
        && context.settlement == SettlementClass::City
        && building.kind != BuildingKind::RoofOnly
        && !requirements.industrial
        && !matches!(
            choice,
            CatalogChoice::Local(_) | CatalogChoice::Place { .. } | CatalogChoice::Highrise(_)
        )
        && (building.height_m > 11.5
            || matches!(
                building.use_kind,
                BuildingUse::Commercial | BuildingUse::Unknown
            ));
    let mut suggested_roof = choice.suggested_roof(state);
    if modern_japan_city {
        suggested_roof = RoofShape::Flat;
    }
    let pitched_preferred =
        !is_historic_tower && !modern_japan_city && prefers_pitched_roof(context, building, shape);
    if pitched_preferred && suggested_roof == RoofShape::Flat {
        suggested_roof = preferred_pitched_shape(shape, building.height_m, state);
    }
    let roof = if is_historic_tower || pitched_preferred {
        building.roof_shape.unwrap_or(suggested_roof)
    } else {
        requirements.roof(building, suggested_roof)
    };
    let mut resolved = choice.resolve(roof, state, context.location);
    let design = &mut resolved.design;
    design.use_kind = building.use_kind;
    if modern_japan_city {
        let slot = ((state >> 10) & 3) as usize;
        let modern_jp_walls: [[u8; 3]; 4] = [
            [202, 198, 190], // warm architectural ceramic tile
            [182, 186, 190], // crisp anodized gray panel
            [212, 206, 196], // light stone/ceramic tile
            [164, 170, 176], // cool concrete/metal cladding
        ];
        design.wall_material = material::PANEL_WALL;
        design.wall_variant = ((state >> 14) & 1) as u8;
        design.wall = modern_jp_walls[slot];
        design.accent = [214, 214, 212];
        design.joinery = [64, 70, 76];
        design.glass = [74, 98, 114];
        design.detail = DetailFamily::Modern;
        design.construction = if building.use_kind == BuildingUse::Commercial
            || (building.height_m >= 18.0 && (state & 1) == 0)
        {
            ConstructionSystem::Glazed
        } else {
            ConstructionSystem::Concrete
        };
        if design.inferred_roof == RoofShape::Flat {
            design.roof_material = material::FLAT_ROOF;
            design.roof = [138, 144, 148];
        }
    }
    // Lower the commercial/modern mid-rise glazing threshold in global City CBDs
    // (22..36 m) so modern mid-rises resolve with crisp panel/stone/glazed facades
    // rather than beige residential stucco, while preserving reviewed Local/Place
    // neighborhood studies.
    if !is_historic_tower
        && !modern_japan_city
        && context.settlement == SettlementClass::City
        && building.kind != BuildingKind::RoofOnly
        && !requirements.industrial
        && (22.0..crate::highrise::MIN_HEIGHT_M).contains(&building.height_m)
        && !matches!(
            resolved.source,
            DesignSource::Local { .. } | DesignSource::Place { .. } | DesignSource::Highrise
        )
        && (building.use_kind == BuildingUse::Commercial
            || matches!(
                resolved.source,
                DesignSource::NonDomestic | DesignSource::Glazed | DesignSource::Unmapped
            )
            || (building.height_m >= 24.0 && design.wall_material == material::PLASTER_WALL))
    {
        let slot = ((state >> 8) & 3) as usize;
        let use_stone = (state >> 12) % 4 == 0;
        design.construction = ConstructionSystem::Glazed;
        design.detail = DetailFamily::Modern;
        design.wall_material = if use_stone {
            material::STONE_WALL
        } else {
            material::PANEL_WALL
        };
        design.wall_variant = 0;
        design.wall = if use_stone {
            [
                [192, 186, 174],
                [180, 176, 166],
                [198, 192, 180],
                [172, 168, 160],
            ][slot]
        } else {
            [
                [172, 178, 184],
                [158, 166, 172],
                [186, 188, 188],
                [142, 150, 158],
            ][slot]
        };
        design.accent = [206, 208, 210];
        design.joinery = [60, 66, 72];
        design.glass = [72, 98, 114];
    }
    let mut preserve_cobalt = false;
    if !is_historic_tower
        && is_cycladic_aegean(lat_deg, lon_deg)
        && building.kind != BuildingKind::RoofOnly
        && !requirements.industrial
        && building.height_m <= 18.0
    {
        // Cycladic / Aegean Islands (e.g. Santorini Oia): preserve chalk-white
        // stucco walls and whitewashed flat roofs, with occasional cobalt-blue
        // domes/accents on small civic/chapel footprints.
        let is_cycladic_chapel = building.roof_shape == Some(RoofShape::Dome)
            || (building.use_kind == BuildingUse::Civic
                && shape.area_m2 <= 360.0
                && shape.aspect <= 2.4)
            || (building.roof_shape.is_none()
                && shape.area_m2 >= 18.0
                && shape.area_m2 <= 120.0
                && shape.aspect <= 1.55
                && hash(state ^ 0x4359_4344_4f4d) % 100 < 10);
        if is_cycladic_chapel {
            preserve_cobalt = true;
            design.construction = ConstructionSystem::Rendered;
            design.wall_material = material::PLASTER_WALL;
            design.wall = [234, 232, 226];
            design.accent = [234, 232, 226];
            design.joinery = [42, 92, 168];
            design.roof = [42, 92, 168];
            if building.roof_shape.is_none() {
                design.inferred_roof = RoofShape::Dome;
                design.roof_material = material::ROOF;
            } else if building.roof_shape == Some(RoofShape::Dome) {
                design.roof_material = material::ROOF;
            }
        } else {
            if building.roof_shape.is_none() {
                design.inferred_roof = RoofShape::Flat;
                design.roof_material = material::FLAT_ROOF;
            }
            if matches!(
                resolved.source,
                DesignSource::NonDomestic | DesignSource::Unmapped
            ) || design.wall_material != material::PLASTER_WALL
            {
                design.construction = ConstructionSystem::Rendered;
                design.wall_material = material::PLASTER_WALL;
                design.wall = [234, 232, 226];
                design.accent = [234, 232, 226];
                design.joinery = if state & 1 == 0 {
                    [42, 92, 168]
                } else {
                    [76, 122, 176]
                };
            }
            if design.inferred_roof == RoofShape::Flat {
                design.roof_material = material::FLAT_ROOF;
                if design.roof[0] < 210 || design.roof[1] < 205 || design.roof[2] < 195 {
                    design.roof = [234, 232, 226];
                }
            }
        }
    }
    if !is_historic_tower {
        if requirements.large && design.construction == ConstructionSystem::Rendered {
            design.construction = ConstructionSystem::Concrete;
        }
        let max_height = design.style.profile().expression_height_m;
        let span = (building.height_m - building.min_height_m).max(0.0);
        let t = ((building.height_m - max_height) / (max_height * 0.65).max(0.01)).clamp(0.0, 1.0);
        let expression_scale = (1.0 - t * t * (3.0 - 2.0 * t)) * (span / 3.5).clamp(0.0, 1.0);
        design.expression = (f32::from(design.expression) * expression_scale).round() as u8;
        if building.kind == BuildingKind::RoofOnly {
            design.expression = 0;
        }
        if !requirements.domestic && !requirements.industrial {
            if !(resolved.source == DesignSource::NonDomestic
                && design.inferred_roof != RoofShape::Flat)
            {
                design.detail = DetailFamily::Modern;
            }
            if building.use_kind == BuildingUse::Civic {
                design.expression = design.expression.min(76);
            }
        } else if requirements.large && !requirements.industrial && !requirements.glazed {
            design.detail = if state % 5 < 3 {
                DetailFamily::Balcony
            } else {
                DetailFamily::Modern
            };
        }
        if requirements.highrise_height.is_none()
            || (design.expression >= 96
                && design.style.profile().expression != ExpressionClass::Contemporary)
        {
            design.facade = None;
        }
        if let Some(system) = design.facade {
            // The packed system owns one of the existing glass palettes. CPU and
            // GPU share those constants; opaque wall and frame remain authored.
            design.glass = system.profile().glass;
            design.facade_variant = crate::highrise::facade_variant(
                system,
                building.height_m,
                building.seed,
                context.location,
            );
        } else {
            design.facade_variant = 0;
        }
    }
    clamp_design_chroma(design, preserve_cobalt);
    let climate = ClimateAtlas::bundled().annual_surface(context.location.0, context.location.1);
    let exposure = (climate.precipitation_mm_day / 8.0).clamp(0.0, 1.0)
        * climate.relative_humidity.clamp(0.0, 1.0);
    design.weathering = (f32::from(design.weathering) * (0.90 + 0.20 * exposure)).round() as u8;
    resolved
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(seed: u64) -> (Building, TallBuildingShape) {
        (
            Building {
                location_rad: None,
                rings: vec![vec![[-4., -4.], [4., -4.], [4., 4.], [-4., 4.]]],
                height_m: 8.,
                min_height_m: 0.,
                seed,
                kind: BuildingKind::Building,
                roof_shape: None,
                use_kind: BuildingUse::Residential,
                landmark_role: Default::default(),
            },
            TallBuildingShape {
                area_m2: 64.,
                aspect: 1.,
                compactness: 0.78,
                vertex_count: 4,
                fill_ratio: 1.,
            },
        )
    }

    #[test]
    fn unscoped_housing_recipes_cannot_replace_highrise_families() {
        for (lat, lon) in [(-33.8677_f64, 151.211_f64), (40.7545, -73.98)] {
            let context = ArchitectureContext::at((lat.to_radians(), lon.to_radians()));
            let mut seen = [false; 8];
            for seed in 0..128 {
                let (mut building, mut shape) = source(seed);
                building.use_kind = BuildingUse::Unknown;
                building.height_m = 120.0;
                shape.area_m2 = 1600.0;
                let resolved = resolve_building_design(&building, context, shape);
                let system = resolved.design.facade.unwrap();
                seen[system as usize] = true;
                let urban_glazed = context.settlement == SettlementClass::City
                    && hash(seed ^ 0x454e_5630_3642_4c44) % 5 == 0;
                assert_eq!(system.residential(), seed % 4 == 0 && !urban_glazed);
                assert_eq!(resolved.design.wall, system.profile().wall);
                assert_eq!(resolved.design.joinery, system.profile().trim);
                assert_eq!(resolved.design.use_kind, BuildingUse::Unknown);
            }
            assert!(
                seen[..5].iter().all(|v| *v),
                "all office systems remain reachable"
            );
        }
    }

    #[test]
    fn highrise_selection_preserves_source_parts_roofs_and_use() {
        let context =
            ArchitectureContext::at((-33.8677_f64.to_radians(), 151.211_f64.to_radians()));
        for use_kind in [
            BuildingUse::Unknown,
            BuildingUse::Residential,
            BuildingUse::Commercial,
            BuildingUse::Civic,
            BuildingUse::Industrial,
        ] {
            for roof in [
                None,
                Some(RoofShape::Flat),
                Some(RoofShape::Gabled),
                Some(RoofShape::Dome),
            ] {
                for (kind, top, base, tall) in [
                    (BuildingKind::Building, 35.9, 0.0, false),
                    (BuildingKind::Building, 36.0, 0.0, true),
                    (BuildingKind::Building, 120.0, 100.0, false),
                    (BuildingKind::Part, 120.0, 100.0, true),
                    (BuildingKind::Part, 120.0, 119.0, false),
                    (BuildingKind::RoofOnly, 120.0, 100.0, false),
                ] {
                    let (mut building, shape) = source(1);
                    building.use_kind = use_kind;
                    building.kind = kind;
                    building.height_m = top;
                    building.min_height_m = base;
                    building.roof_shape = roof;
                    let resolved = resolve_building_design(&building, context, shape);
                    assert_eq!(
                        resolved.design.facade.is_some(),
                        tall && use_kind != BuildingUse::Industrial
                    );
                    assert_eq!(resolved.design.use_kind, use_kind);
                    if let Some(roof) = roof {
                        assert_eq!(resolved.design.inferred_roof, roof);
                    }
                    if let Some(system) = resolved.design.facade {
                        assert_eq!(resolved.source, DesignSource::Highrise);
                        assert_eq!(resolved.design.wall, system.profile().wall);
                        assert_eq!(resolved.design.joinery, system.profile().trim);
                        if use_kind == BuildingUse::Residential {
                            assert!(system.residential());
                        }
                        if matches!(use_kind, BuildingUse::Commercial | BuildingUse::Civic) {
                            assert!(!system.residential());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn local_recipe_owns_the_entire_result_even_inside_an_alpine_country_and_named_place() {
        let context = ArchitectureContext::at((46.3692_f64.to_radians(), 14.1136_f64.to_radians()));
        for seed in 0..128 {
            let (building, shape) = source(seed);
            let state = hash(seed ^ 0x454e_5630_3642_4c44);
            let local = crate::regional_finishes::recipe_at(context.location, state).unwrap();
            let resolved = resolve_building_design(&building, context, shape);
            assert_eq!(
                resolved.source,
                DesignSource::Local {
                    key: local.key(),
                    fabric: local.fabric_name()
                }
            );
            let mut expected = local.resolve(local.suggested_roof(state), state);
            clamp_design_chroma(&mut expected, false);
            assert_eq!(
                (
                    resolved.design.wall,
                    resolved.design.roof,
                    resolved.design.wall_material,
                    resolved.design.roof_material,
                    resolved.design.wall_variant,
                    resolved.design.roof_variant,
                    resolved.design.style,
                    resolved.design.accent,
                    resolved.design.joinery
                ),
                (
                    expected.wall,
                    expected.roof,
                    expected.wall_material,
                    expected.roof_material,
                    expected.wall_variant,
                    expected.roof_variant,
                    expected.style,
                    expected.accent,
                    expected.joinery
                )
            );
        }
    }

    #[test]
    fn reviewed_named_places_own_finishes_and_respect_observed_roof_shape() {
        for (id, style, lat, lon) in [
            (
                "wikidata:Q1165566",
                "havana-vieja",
                23.1359444_f64,
                -82.3583333_f64,
            ),
            (
                "wikidata:Q9054598",
                "cartagena-balconies",
                10.423166667,
                -75.55158333,
            ),
        ] {
            let context = ArchitectureContext::at((lat.to_radians(), lon.to_radians()));
            let profile = crate::architecture_recipes::for_place(id, style).unwrap();
            let mut selected = 0;
            for seed in 0..128 {
                for roof in [RoofShape::Flat, RoofShape::Gabled] {
                    let (mut building, shape) = source(seed);
                    building.roof_shape = Some(roof);
                    let resolved = resolve_building_design(&building, context, shape);
                    if resolved.source != (DesignSource::Place { id, style }) {
                        continue;
                    }
                    selected += 1;
                    let state = hash(seed ^ 0x454e_5630_3642_4c44);
                    let mut expected = profile
                        .archetype(state, |_| true)
                        .unwrap()
                        .resolve(roof, state);
                    clamp_design_chroma(&mut expected, false);
                    assert_eq!(resolved.design.wall_material, material::PLASTER_WALL);
                    assert_eq!(resolved.design.wall, expected.wall);
                    assert_eq!(resolved.design.roof, expected.roof);
                    assert_eq!(resolved.design.roof_material, expected.roof_material);
                    assert_eq!(resolved.design.inferred_roof, roof);
                    assert_eq!(resolved.design.joinery, expected.joinery);
                }
            }
            assert!(
                selected > 192,
                "the reviewed place must be reached in its core"
            );
        }
    }

    #[test]
    fn london_city_fallback_respects_pimlico_specificity_and_source_scale() {
        let (lat, lon) = (51.4887_f64, -0.1395_f64);
        let district_source = DesignSource::Place {
            id: "wikidata:Q123306",
            style: "london-pimlico",
        };
        let city_source = DesignSource::Place {
            id: "geonames:2643743",
            style: "contemporary",
        };
        let core = ArchitectureContext::at((lat.to_radians(), lon.to_radians()));
        // A point in the district's fading edge must retain a stronger city
        // fallback without letting that city's strength reorder specificity.
        let edge = (1..256)
            .find_map(|step| {
                let t = f64::from(step) / 256.0;
                let location = (
                    (lat + t * (51.48683588655 - lat)).to_radians(),
                    (lon + t * (-0.14494380020 - lon)).to_radians(),
                );
                crate::architecture_places::influences_at(location.0, location.1)
                    .into_iter()
                    .flatten()
                    .any(|p| p.style_key == "london-pimlico" && (0.1..0.3).contains(&p.strength))
                    .then(|| ArchitectureContext::at(location))
            })
            .expect("Pimlico has an inward transition toward the adjacent estate");
        let city =
            crate::architecture_recipes::for_place("geonames:2643743", "contemporary").unwrap();
        let mut core_district = 0;
        let mut edge_district = 0;
        let mut edge_city = 0;
        let mut large_city = 0;
        let mut aggregate_terrace = 0;
        for seed in 0..256 {
            let (mut building, mut shape) = source(seed);
            let resolved = resolve_building_design(&building, core, shape);
            core_district += usize::from(resolved.source == district_source);
            assert_ne!(resolved.source, city_source);
            let resolved = resolve_building_design(&building, edge, shape);
            edge_district += usize::from(resolved.source == district_source);
            edge_city += usize::from(resolved.source == city_source);

            building.height_m = 18.0;
            building.roof_shape = Some(RoofShape::Flat);
            shape.area_m2 = 6000.0;
            let resolved = resolve_building_design(&building, core, shape);
            aggregate_terrace += usize::from(resolved.source == district_source);

            building.height_m = 30.0;
            building.roof_shape = Some(RoofShape::Flat);
            shape.area_m2 = 2000.0;
            let resolved = resolve_building_design(&building, core, shape);
            assert_ne!(resolved.source, district_source);
            if resolved.source == city_source {
                large_city += 1;
                let state = hash(seed ^ 0x454e_5630_3642_4c44);
                let mut expected = city
                    .archetype(state, |_| true)
                    .unwrap()
                    .resolve(RoofShape::Flat, state);
                clamp_design_chroma(&mut expected, false);
                assert_eq!(resolved.design.wall, expected.wall);
                assert_eq!(resolved.design.roof, expected.roof);
                assert_eq!(resolved.design.wall_material, expected.wall_material);
                assert_eq!(resolved.design.inferred_roof, RoofShape::Flat);
            }
        }
        assert!(core_district > 192);
        assert!(edge_district > 0 && edge_city > edge_district);
        assert!(large_city > 192);
        assert!(aggregate_terrace > 192);
    }

    #[test]
    fn city_recipes_exclude_rural_settlements_without_excluding_named_districts() {
        let context =
            ArchitectureContext::at((51.4887_f64.to_radians(), (-0.1395_f64).to_radians()));
        let city_source = DesignSource::Place {
            id: "geonames:2643743",
            style: "contemporary",
        };
        let district_source = DesignSource::Place {
            id: "wikidata:Q123306",
            style: "london-pimlico",
        };
        let influences =
            crate::architecture_places::influences_at(context.location.0, context.location.1);
        for (id, tier) in [
            (
                "geonames:2643743",
                crate::architecture_places::PlaceScope::City,
            ),
            (
                "wikidata:Q123306",
                crate::architecture_places::PlaceScope::District,
            ),
        ] {
            assert!(
                influences
                    .iter()
                    .flatten()
                    .any(|p| p.source_id == id && p.scope_tier == tier)
            );
        }

        for (settlement, city_eligible) in [
            (SettlementClass::City, true),
            (SettlementClass::Town, true),
            (SettlementClass::Suburban, true),
            (SettlementClass::Rural, false),
            (SettlementClass::Village, false),
        ] {
            let context = ArchitectureContext {
                settlement,
                ..context
            };
            let mut city_count = 0;
            let mut district_count = 0;
            for seed in 0..128 {
                let (mut building, mut shape) = source(seed);
                let district = resolve_building_design(&building, context, shape);
                district_count += usize::from(district.source == district_source);

                // The same location and admission seeds reach the city recipe
                // when source height makes the narrower terrace study ineligible.
                building.height_m = 30.0;
                building.roof_shape = Some(RoofShape::Flat);
                shape.area_m2 = 2000.0;
                let city = resolve_building_design(&building, context, shape);
                assert_ne!(city.source, district_source);
                city_count += usize::from(city.source == city_source);
                if !city_eligible {
                    assert!(matches!(
                        city.source,
                        DesignSource::Country { .. } | DesignSource::Subdivision { .. }
                    ));
                }
            }
            assert!(
                district_count > 96,
                "{settlement:?}: named district remains eligible"
            );
            if city_eligible {
                assert!(
                    city_count > 96,
                    "{settlement:?}: city stock remains eligible"
                );
            } else {
                assert_eq!(
                    city_count, 0,
                    "{settlement:?}: city stock must not replace rural stock"
                );
            }
        }
    }

    #[test]
    fn churchill_gardens_slab_uses_city_stock_instead_of_pimlico_terraces() {
        // Historic England's Gilbert House location lies near Pimlico's edge.
        // Its ten-storey source scale exceeds the terrace recipe's actual limit.
        let context = ArchitectureContext::at((
            51.48683588655_f64.to_radians(),
            (-0.14494380020_f64).to_radians(),
        ));
        let mut city_count = 0;
        for seed in 0..128 {
            let (mut building, mut shape) = source(seed);
            building.height_m = 30.0;
            building.roof_shape = Some(RoofShape::Flat);
            shape.area_m2 = 1000.0;
            let resolved = resolve_building_design(&building, context, shape);
            assert_ne!(
                resolved.source,
                DesignSource::Place {
                    id: "wikidata:Q123306",
                    style: "london-pimlico"
                }
            );
            city_count += usize::from(
                resolved.source
                    == DesignSource::Place {
                        id: "geonames:2643743",
                        style: "contemporary",
                    },
            );
            assert_eq!(resolved.design.inferred_roof, RoofShape::Flat);
        }
        assert!(city_count > 96);
    }

    #[test]
    fn mineral_plank_cladding_does_not_turn_a_slab_building_into_a_cottage() {
        let profile = crate::architecture_recipes::REGIONAL_ARCHITECTURE
            .iter()
            .find(|p| p.country == "Canada" && p.names.contains(&"British Columbia"))
            .unwrap();
        let archetype = profile
            .profile
            .urban
            .iter()
            .map(|a| a.value)
            .find(|a| {
                a.form == ResidentialForm::RenderSlab
                    && a.walls
                        .iter()
                        .any(|f| f.value.material == material::SIDING_WALL)
            })
            .unwrap();
        let (mut building, shape) = source(12);
        building.height_m = 24.;
        let requirements = Requirements::from_source(&building, shape);
        assert!(requirements.permits(archetype));
        assert_eq!(
            archetype.resolve(RoofShape::Flat, 12).construction,
            ConstructionSystem::Concrete
        );

        let bahamas = crate::architecture_recipes::for_country("The Bahamas").unwrap();
        let fiber_cement = bahamas
            .urban
            .iter()
            .map(|a| a.value)
            .find(|a| a.name == "Fiber-cement board stock")
            .unwrap();
        assert!(requirements.permits(fiber_cement));
        let design = fiber_cement.resolve(RoofShape::Gabled, 12);
        assert_eq!(design.wall_material, material::SIDING_WALL);
        assert_eq!(design.construction, ConstructionSystem::Rendered);
    }

    #[test]
    fn subdivision_is_selected_instead_of_national_before_any_finishes_are_sampled() {
        for region in crate::architecture_recipes::REGIONAL_ARCHITECTURE {
            let admin = AdminRegionAtlas::bundled()
                .contexts()
                .find(|c| c.country_name == region.country && region.names.contains(&c.name))
                .unwrap();
            let context = ArchitectureContext {
                location: (0., 0.),
                administrative: Some(admin),
                settlement: SettlementClass::Town,
            };
            for seed in 0..16 {
                let (building, shape) = source(seed);
                let resolved = resolve_building_design(&building, context, shape);
                assert_eq!(
                    resolved.source,
                    DesignSource::Subdivision {
                        country: region.country,
                        label: region.profile.label
                    }
                );
                let state = hash(seed ^ 0x454e_5630_3642_4c44);
                let archetype = region
                    .profile
                    .archetype(context.settlement, state, |_| true)
                    .unwrap();
                let roof = archetype.suggested_roof(state);
                let mut expected = archetype.resolve(roof, state);
                clamp_design_chroma(&mut expected, false);
                assert_eq!(resolved.design.wall, expected.wall);
                assert_eq!(resolved.design.roof, expected.roof);
            }
        }
    }

    #[test]
    fn source_constraints_select_compatible_recipe_and_covering_once() {
        for local in crate::regional_finishes::reviewed_finishes() {
            let context = ArchitectureContext::at((
                local.latitude_deg.to_radians(),
                local.longitude_deg.to_radians(),
            ));
            for use_kind in [
                BuildingUse::Residential,
                BuildingUse::Industrial,
                BuildingUse::Commercial,
                BuildingUse::Civic,
            ] {
                for height in [8., 24., 90.] {
                    for observed in [RoofShape::Flat, RoofShape::Gabled, RoofShape::Dome] {
                        let (mut building, shape) = source(3);
                        building.height_m = height;
                        building.use_kind = use_kind;
                        building.roof_shape = Some(observed);
                        let result = resolve_building_design(&building, context, shape);
                        assert_eq!(result.design.inferred_roof, observed);
                        assert_eq!(
                            result.design.roof_material == material::FLAT_ROOF,
                            observed == RoofShape::Flat
                        );
                        if height >= 19. || use_kind != BuildingUse::Residential {
                            assert!(!matches!(result.source, DesignSource::Local { .. }));
                        }
                        if use_kind == BuildingUse::Industrial {
                            assert_eq!(result.source, DesignSource::Industrial);
                            assert_eq!(result.design.wall_material, material::PANEL_WALL);
                        }
                        if height >= 19. {
                            assert!(!matches!(
                                result.design.construction,
                                ConstructionSystem::Timber | ConstructionSystem::Earth
                            ));
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn ordinary_stock_accepts_small_shops_but_not_office_tower_envelopes() {
        let context = ArchitectureContext::at((51.498_f64.to_radians(), (-0.02_f64).to_radians()));
        for seed in 0..128 {
            let (mut building, mut shape) = source(seed);
            building.use_kind = BuildingUse::Commercial;
            let small = resolve_building_design(&building, context, shape);
            assert!(matches!(
                small.source,
                DesignSource::Place { .. } | DesignSource::Country { .. }
            ));
            building.height_m = 45.0;
            shape.area_m2 = 1600.0;
            let large = resolve_building_design(&building, context, shape);
            assert_eq!(large.source, DesignSource::Highrise);
            assert_eq!(
                large.design.facade,
                Some(crate::highrise::fallback_system(
                    BuildingUse::Commercial,
                    45.0,
                    seed,
                    false
                ))
            );
            assert_ne!(large.design.wall_material, material::BRICK_WALL);
            assert_eq!(large.design.use_kind, BuildingUse::Commercial);
            assert_eq!(
                large.design.glass,
                large.design.facade.unwrap().profile().glass
            );
        }
    }

    #[test]
    fn observed_residential_use_survives_geometry_and_seed() {
        let context = ArchitectureContext::at((51.498_f64.to_radians(), (-0.02_f64).to_radians()));
        for use_kind in [BuildingUse::Residential] {
            for seed in 0..128 {
                let (mut building, mut shape) = source(seed);
                building.height_m = 120.0;
                building.use_kind = use_kind;
                shape.area_m2 = 1600.0;
                let resolved = resolve_building_design(&building, context, shape);
                let system = resolved.design.facade.unwrap();
                assert!(
                    system.residential(),
                    "domestic recipe was reclassified downstream"
                );
                assert_eq!(resolved.design.use_kind, use_kind);
                assert_eq!(
                    crate::highrise::resolve(resolved.design, 120.0, !seed),
                    Some(system)
                );
                assert!(!matches!(
                    crate::regional_architecture::tall_style(resolved.design, 120.0, shape, !seed),
                    Some(
                        crate::tall_buildings::TallBuildingStyle::CurtainWall
                            | crate::tall_buildings::TallBuildingStyle::InternationalSlab
                    )
                ));
            }
        }
    }

    #[test]
    fn canary_office_recipe_is_scoped_and_preserves_observed_residential_use() {
        for (lat, lon, office_core) in [
            (51.505_f64, -0.020_f64, true),
            (51.503, -0.013, false), // Wood Wharf mixed-use stock.
            (51.501, -0.020, false), // Marsh Wall housing.
            (51.507, -0.020, false), // North Quay.
        ] {
            let context = ArchitectureContext::at((lat.to_radians(), lon.to_radians()));
            for use_kind in [BuildingUse::Unknown, BuildingUse::Residential] {
                for seed in 0..64 {
                    let (mut building, mut shape) = source(seed);
                    building.height_m = 235.0;
                    building.use_kind = use_kind;
                    shape.area_m2 = 1600.0;
                    let resolved = resolve_building_design(&building, context, shape);
                    let is_office = !resolved.design.facade.unwrap().residential();
                    if use_kind == BuildingUse::Residential {
                        assert!(!is_office);
                        assert_eq!(resolved.source, DesignSource::Highrise);
                    } else if office_core {
                        assert!(is_office);
                        assert!(matches!(resolved.source, DesignSource::Place { .. }));
                    } else {
                        assert_eq!(resolved.source, DesignSource::Highrise);
                    }
                    assert_eq!(resolved.design.use_kind, use_kind);
                }
            }
        }
    }

    #[test]
    fn unmapped_highrises_keep_their_prior_without_relabeling_source_use() {
        let context = ArchitectureContext {
            location: (0.0, 0.0),
            administrative: None,
            settlement: SettlementClass::City,
        };
        for seed in 0..128 {
            let (mut building, mut shape) = source(seed);
            building.height_m = 120.0;
            building.use_kind = BuildingUse::Unknown;
            shape.area_m2 = 1600.0;
            let resolved = resolve_building_design(&building, context, shape);
            assert_eq!(resolved.source, DesignSource::Highrise);
            assert_eq!(
                resolved.design.facade.unwrap().residential(),
                seed % 4 == 0 && hash(seed ^ 0x454e_5630_3642_4c44) % 5 != 0
            );
            assert_eq!(resolved.design.use_kind, BuildingUse::Unknown);
        }
    }

    #[test]
    fn small_shops_can_share_local_timber_stock_without_admitting_tall_timber() {
        let mut archetype = *crate::architecture_recipes::for_country("Norway")
            .unwrap()
            .rural[0]
            .value;
        archetype.form = ResidentialForm::TimberPitch;
        let (mut building, mut shape) = source(0);
        building.use_kind = BuildingUse::Commercial;
        assert!(Requirements::from_source(&building, shape).permits(&archetype));
        building.height_m = 19.0;
        assert!(!Requirements::from_source(&building, shape).permits(&archetype));
        building.height_m = 8.0;
        shape.area_m2 = 900.0;
        assert!(!Requirements::from_source(&building, shape).permits(&archetype));
    }

    #[test]
    fn explicit_facade_admission_respects_source_use_scale_and_material() {
        use crate::architecture_recipes::Applicability;
        let mut archetype = *crate::architecture_recipes::for_country("United Kingdom")
            .unwrap()
            .urban[0]
            .value;
        archetype.form = ResidentialForm::RenderSlab;
        archetype.facade = Some(crate::highrise::System::SilverOffice);
        archetype.applicability = Applicability {
            uses: 1 | 4,
            min_height_m: 36.0,
            max_height_m: 200.0,
            min_area_m2: 400.0,
            max_area_m2: 5000.0,
            ordinary_stock: false,
        };
        let (mut building, mut shape) = source(4);
        building.height_m = 120.0;
        building.use_kind = BuildingUse::Commercial;
        shape.area_m2 = 1600.0;
        let requirements = |b: &Building, s: TallBuildingShape| Requirements::from_source(b, s);
        assert!(requirements(&building, shape).permits(&archetype));
        building.use_kind = BuildingUse::Unknown;
        assert!(requirements(&building, shape).permits(&archetype));
        building.use_kind = BuildingUse::Residential;
        assert!(!requirements(&building, shape).permits(&archetype));
        building.use_kind = BuildingUse::Commercial;
        building.height_m = 250.0;
        assert!(!requirements(&building, shape).permits(&archetype));
        building.height_m = 120.0;
        shape.area_m2 = 8000.0;
        assert!(!requirements(&building, shape).permits(&archetype));
        shape.area_m2 = 1600.0;
        archetype.form = ResidentialForm::TimberPitch;
        assert!(!requirements(&building, shape).permits(&archetype));
    }

    #[test]
    fn european_hilltown_towers_stay_historic_masonry_not_glass_offices() {
        // San Gimignano medieval stone towers (~64 m² footprint, 24..54 m tall).
        let context = ArchitectureContext::at((43.4677_f64.to_radians(), 11.0432_f64.to_radians()));
        for height in [24.0, 38.0, 54.0] {
            for seed in 0..24 {
                let (mut building, shape) = source(seed);
                building.height_m = height;
                building.use_kind = BuildingUse::Unknown;
                let resolved = resolve_building_design(&building, context, shape);
                assert_eq!(resolved.source, DesignSource::HistoricTower);
                assert_eq!(resolved.design.facade, None);
                assert_eq!(resolved.design.construction, ConstructionSystem::Masonry);
                assert_eq!(resolved.design.wall_material, material::WEATHERED_LIMESTONE);
                assert!(matches!(
                    resolved.design.inferred_roof,
                    RoofShape::Hipped | RoofShape::Flat
                ));
            }
        }
    }

    #[test]
    fn european_alpine_japanese_and_rockies_villages_prefer_pitched_roofs_unless_explicit_flat() {
        for (name, lat, lon, height, area, use_kind) in [
            (
                "Colmar",
                48.079_f64,
                7.358_f64,
                13.0_f32,
                160.0_f32,
                BuildingUse::Residential,
            ),
            (
                "Cotswolds",
                51.882,
                -1.785,
                9.5,
                110.0,
                BuildingUse::Residential,
            ),
            (
                "Lauterbrunnen",
                46.593,
                7.909,
                11.0,
                140.0,
                BuildingUse::Residential,
            ),
            (
                "Kyoto",
                35.011,
                135.768,
                10.5,
                96.0,
                BuildingUse::Residential,
            ),
            (
                "Banff Chateau Wing",
                51.418,
                -116.217,
                31.0,
                6500.0,
                BuildingUse::Commercial,
            ),
            (
                "Colmar Foreground Block",
                48.079,
                7.358,
                18.5,
                2200.0,
                BuildingUse::Commercial,
            ),
        ] {
            let context = ArchitectureContext::at((lat.to_radians(), lon.to_radians()));
            for seed in 0..32 {
                let (mut building, mut shape) = source(seed);
                building.height_m = height;
                building.use_kind = use_kind;
                shape.area_m2 = area;
                let resolved = resolve_building_design(&building, context, shape);
                assert_ne!(
                    resolved.design.inferred_roof,
                    RoofShape::Flat,
                    "{name} seed {seed} should prefer a pitched roof when OSM roof:shape is unset"
                );
                // Explicit OSM `roof:shape=flat` remains authoritative.
                building.roof_shape = Some(RoofShape::Flat);
                let explicit = resolve_building_design(&building, context, shape);
                assert_eq!(explicit.design.inferred_roof, RoofShape::Flat);
            }
        }
    }

    #[test]
    fn cycladic_santorini_keeps_whitewashed_flat_roofs_and_cobalt_civic_domes() {
        let context = ArchitectureContext::at((36.4618_f64.to_radians(), 25.3753_f64.to_radians()));
        let mut flat_white_houses = 0;
        let mut blue_chapels = 0;
        for seed in 0..64 {
            let (mut house, mut shape) = source(seed);
            house.height_m = 7.0;
            house.use_kind = BuildingUse::Residential;
            shape.area_m2 = 160.0;
            let resolved = resolve_building_design(&house, context, shape);
            assert_eq!(resolved.design.inferred_roof, RoofShape::Flat);
            assert_eq!(resolved.design.roof_material, material::FLAT_ROOF);
            assert_eq!(resolved.design.wall_material, material::PLASTER_WALL);
            assert!(resolved.design.roof[0] >= 210 && resolved.design.roof[2] >= 195);
            flat_white_houses += 1;

            let (mut hotel, mut hotel_shape) = source(seed);
            hotel.height_m = 10.0;
            hotel.use_kind = BuildingUse::Commercial;
            hotel_shape.area_m2 = 950.0;
            let resolved_hotel = resolve_building_design(&hotel, context, hotel_shape);
            assert_eq!(resolved_hotel.design.inferred_roof, RoofShape::Flat);
            assert_eq!(resolved_hotel.design.wall, [234, 232, 226]);
            assert_eq!(resolved_hotel.design.roof, [234, 232, 226]);

            let (mut church, mut church_shape) = source(seed);
            church.height_m = 9.0;
            church.use_kind = BuildingUse::Civic;
            church_shape.area_m2 = 90.0;
            let resolved_church = resolve_building_design(&church, context, church_shape);
            assert_eq!(resolved_church.design.inferred_roof, RoofShape::Dome);
            assert_eq!(resolved_church.design.wall, [234, 232, 226]);
            assert_eq!(resolved_church.design.roof, [42, 92, 168]);
            blue_chapels += 1;
        }
        assert_eq!(flat_white_houses, 64);
        assert_eq!(blue_chapels, 64);
    }

    #[test]
    fn architectural_chroma_clamps_neon_red_and_bright_teal_while_preserving_whitewash_and_cobalt()
    {
        // Garish neon red [210, 35, 30] becomes weathered brick chroma.
        let brick = clamp_architectural_color([210, 35, 30], material::BRICK_WALL, false);
        assert!((120..=164).contains(&brick[0]), "brick={brick:?}");
        assert!(brick[1] >= 64 && brick[2] >= 58, "brick={brick:?}");
        assert!(brick[0] > brick[1] && brick[1] >= brick[2]);

        // Bright Netherlands teal panel [70, 147, 149] becomes muted slate/zinc.
        let teal = clamp_architectural_color([70, 147, 149], material::PANEL_WALL, false);
        let teal_chroma = teal.into_iter().max().unwrap() - teal.into_iter().min().unwrap();
        assert!(teal_chroma <= 28, "teal={teal:?} chroma={teal_chroma}");

        // Intentional chalk whitewash and Cycladic cobalt domes remain intact.
        assert_eq!(
            clamp_architectural_color([234, 232, 226], material::PLASTER_WALL, false),
            [234, 232, 226]
        );
        assert_eq!(
            clamp_architectural_color([42, 92, 168], material::ROOF, true),
            [42, 92, 168]
        );

        // Amsterdam canal district resolves with zero neon-red or bright-teal facades.
        let ams = ArchitectureContext::at((52.3702_f64.to_radians(), 4.8952_f64.to_radians()));
        for seed in 0..128 {
            let (mut b, shape) = source(seed);
            b.height_m = 13.0;
            let resolved = resolve_building_design(&b, ams, shape);
            let w = resolved.design.wall;
            let max_c = w.into_iter().max().unwrap();
            let min_c = w.into_iter().min().unwrap();
            assert!(
                !(w[0] > 180 && w[1] < 60),
                "Amsterdam seed {seed} produced neon red wall {w:?}"
            );
            assert!(
                !(w[1] > w[0] + 30 && w[2] > w[0] + 30),
                "Amsterdam seed {seed} produced bright teal wall {w:?}"
            );
            assert!(max_c - min_c <= 72, "Amsterdam seed {seed} wall {w:?}");
        }
    }

    #[test]
    fn bern_and_florence_historic_towers_resolve_as_masonry_not_glass_skyscrapers() {
        for (name, lat, lon, height, area, role) in [
            (
                "Bern Muenster Tower",
                46.9472_f64,
                7.4514_f64,
                96.0_f32,
                165.0_f32,
                BuildingLandmarkRole::Church,
            ),
            (
                "Florence Medieval Tower",
                43.7696_f64,
                11.2558_f64,
                48.0_f32,
                96.0_f32,
                BuildingLandmarkRole::None,
            ),
            (
                "Palazzo Vecchio Tower",
                43.7693_f64,
                11.2562_f64,
                94.0_f32,
                110.0_f32,
                BuildingLandmarkRole::CivicHall,
            ),
        ] {
            let context = ArchitectureContext::at((lat.to_radians(), lon.to_radians()));
            let (mut b, mut shape) = source(7);
            b.height_m = height;
            b.use_kind = BuildingUse::Civic;
            b.landmark_role = role;
            shape.area_m2 = area;
            let resolved = resolve_building_design(&b, context, shape);
            assert_eq!(
                resolved.source,
                DesignSource::HistoricTower,
                "{name} must resolve as HistoricTower"
            );
            assert_eq!(
                resolved.design.facade, None,
                "{name} must not get glass highrise facade"
            );
            assert_eq!(resolved.design.construction, ConstructionSystem::Masonry);
        }
    }

    #[test]
    fn modern_japanese_city_midrises_use_flat_parapet_roofs_and_panel_cladding() {
        for (name, lat, lon) in [
            ("Tokyo Shinjuku", 35.6938_f64, 139.7010_f64),
            ("Osaka Umeda", 34.7025_f64, 135.4960_f64),
        ] {
            let context = ArchitectureContext::at((lat.to_radians(), lon.to_radians()));
            assert_eq!(context.settlement, SettlementClass::City);
            for seed in 0..32_u64 {
                for (height, use_kind) in [
                    (18.0_f32, BuildingUse::Unknown),
                    (14.0_f32, BuildingUse::Commercial),
                    (22.0_f32, BuildingUse::Residential),
                ] {
                    let (mut b, mut shape) = source(seed);
                    b.height_m = height;
                    b.use_kind = use_kind;
                    shape.area_m2 = 420.0;
                    let resolved = resolve_building_design(&b, context, shape);
                    assert_eq!(
                        resolved.design.inferred_roof,
                        RoofShape::Flat,
                        "{name} height {height} {use_kind:?} seed {seed} must default to flat parapet roof"
                    );
                    assert_eq!(resolved.design.roof_material, material::FLAT_ROOF);
                    assert_eq!(resolved.design.wall_material, material::PANEL_WALL);
                }
            }
        }
    }

    #[test]
    fn global_cbd_midrises_resolve_with_modern_glazed_cladding() {
        let context =
            ArchitectureContext::at((40.7527_f64.to_radians(), (-73.9772_f64).to_radians()));
        for seed in 0..32_u64 {
            let (mut b, mut shape) = source(seed);
            b.height_m = 28.0;
            b.use_kind = BuildingUse::Commercial;
            shape.area_m2 = 1200.0;
            let resolved = resolve_building_design(&b, context, shape);
            assert_eq!(resolved.design.construction, ConstructionSystem::Glazed);
            assert_eq!(resolved.design.detail, DetailFamily::Modern);
            assert!(matches!(
                resolved.design.wall_material,
                material::PANEL_WALL | material::STONE_WALL
            ));
        }
    }
}

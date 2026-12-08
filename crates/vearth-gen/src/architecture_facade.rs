//! Shared structural detail for regional architectural fallbacks.
//!
//! These rules fit existing walls, openings and roofs. They do not establish
//! building footprints, storeys, historic identities or terrain elevations.

/// Metric components fitted to the source envelope. These are construction
/// details, not permission to replace a mapped building with a catalogue model.
#[derive(Clone, Copy, Debug)]
pub struct ProductionFacadeProfile {
    pub reveal_m: f64,
    pub frame_m: f64,
    pub sill_m: f64,
    pub shade_m: f64,
    pub cornice_m: f64,
    pub eave_m: f64,
    pub coping_m: f64,
    pub fascia_m: f64,
}

pub fn production_detail_profile(
    design: &crate::regional_architecture::BuildingDesign,
) -> ProductionFacadeProfile {
    use crate::regional_architecture::DetailFamily::*;
    let (reveal_m, frame_m, sill_m, shade_m, cornice_m, eave_m, coping_m, fascia_m) =
        match design.detail {
            Plain => (0.10, 0.055, 0.14, 0.0, 0.12, 0.30, 0.12, 0.13),
            Classical => (0.18, 0.10, 0.24, 0.0, 0.30, 0.34, 0.17, 0.17),
            Timber => (0.13, 0.09, 0.19, 0.0, 0.16, 0.44, 0.12, 0.18),
            Shaded => (0.21, 0.065, 0.23, 0.55, 0.19, 0.45, 0.15, 0.17),
            Balcony => (0.17, 0.065, 0.21, 0.0, 0.22, 0.34, 0.18, 0.16),
            Modern => (0.07, 0.04, 0.11, 0.0, 0.11, 0.26, 0.12, 0.11),
            Industrial => (0.08, 0.045, 0.13, 0.22, 0.10, 0.28, 0.11, 0.11),
        };
    ProductionFacadeProfile {
        reveal_m,
        frame_m,
        sill_m,
        shade_m,
        cornice_m,
        eave_m,
        coping_m,
        fascia_m,
    }
}

/// Roof pitch for an inferred covering; measured roof geometry bypasses this
/// prior and reported height still caps every roof surface.
pub fn production_hip_pitch(design: &crate::regional_architecture::BuildingDesign) -> f32 {
    use crate::regional_architecture::{ConstructionSystem, DetailFamily};
    if design.expression >= 96
        && design.style == crate::architecture_styles::ArchitectureStyle::ShirakawaOgimachi
    {
        return 1.35;
    }
    if design.construction == ConstructionSystem::Earth {
        return 0.32;
    }
    match design.detail {
        DetailFamily::Timber => 0.65,
        DetailFamily::Shaded => 0.50,
        DetailFamily::Modern | DetailFamily::Industrial => 0.40,
        DetailFamily::Plain => 0.45,
        DetailFamily::Classical | DetailFamily::Balcony => 0.55,
    }
}

/// Whether a ground-storey street elevation qualifies for a recessed/canopied
/// shopfront or arcade treatment.
pub fn has_shopfront_arcade(
    design: &crate::regional_architecture::BuildingDesign,
    use_kind: vearth_data::vectors::BuildingUse,
    settlement: vearth_data::settlement::SettlementClass,
    eave_height_m: f64,
    bay_width_m: f32,
) -> bool {
    use crate::regional_architecture::DetailFamily;
    use vearth_data::settlement::SettlementClass;
    use vearth_data::vectors::BuildingUse;

    if matches!(use_kind, BuildingUse::Industrial | BuildingUse::Utility)
        || design.detail == DetailFamily::Industrial
    {
        return false;
    }
    if matches!(use_kind, BuildingUse::Commercial | BuildingUse::Civic) {
        return eave_height_m >= 3.2 && bay_width_m >= 2.0;
    }
    matches!(settlement, SettlementClass::City | SettlementClass::Town)
        && use_kind == BuildingUse::Unknown
        && eave_height_m >= 5.5
        && bay_width_m >= 2.2
}

/// Regional dressed-stone plinth material and RGB tint for hillside retaining
/// bases and grounded domestic/classical walls.
pub fn plinth_stone_material(
    design: &crate::regional_architecture::BuildingDesign,
    location_rad: Option<[f64; 2]>,
) -> (u8, [u8; 3]) {
    use crate::material::{STONE_WALL, WEATHERED_LIMESTONE};
    use crate::regional_architecture::ConstructionSystem;

    if let Some([lat_rad, lon_rad]) = location_rad {
        let lat_deg = lat_rad.to_degrees();
        let lon_deg = lon_rad.to_degrees();
        // Aegean / Cycladic volcanic basalt & dressed limestone (Santorini).
        if (35.0..=38.2).contains(&lat_deg) && (23.5..=27.0).contains(&lon_deg) {
            return (WEATHERED_LIMESTONE, [126, 118, 108]);
        }
        // Nordic, Japanese, and Rocky Mountain cool granite foundations.
        if lat_deg >= 57.5
            || ((24.0..=46.5).contains(&lat_deg) && (122.0..=148.0).contains(&lon_deg))
            || ((43.0..=56.0).contains(&lat_deg) && (-126.0..=-104.0).contains(&lon_deg))
        {
            return (STONE_WALL, [118, 122, 126]);
        }
        // European, Alpine, Tuscan, Cotswolds, and Adriatic warm ashlar limestone.
        if (34.0..=54.5).contains(&lat_deg) && (-10.0..=30.0).contains(&lon_deg) {
            return (WEATHERED_LIMESTONE, [148, 140, 126]);
        }
    }
    if design.construction == ConstructionSystem::Masonry {
        (WEATHERED_LIMESTONE, [142, 136, 124])
    } else {
        (STONE_WALL, [132, 130, 124])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_construction_components_fit_a_shallow_source_envelope() {
        use crate::regional_architecture::{BuildingDesign, DetailFamily};
        for family in [
            DetailFamily::Plain,
            DetailFamily::Classical,
            DetailFamily::Timber,
            DetailFamily::Shaded,
            DetailFamily::Balcony,
            DetailFamily::Modern,
            DetailFamily::Industrial,
        ] {
            let profile = production_detail_profile(&BuildingDesign {
                detail: family,
                ..Default::default()
            });
            assert!((0.04..=0.25).contains(&profile.reveal_m));
            assert!(profile.sill_m >= profile.reveal_m);
            assert!(profile.eave_m <= 0.5 && profile.shade_m <= 0.6);
        }
        let modern = production_detail_profile(&BuildingDesign {
            detail: DetailFamily::Modern,
            ..Default::default()
        });
        let shaded = production_detail_profile(&BuildingDesign {
            detail: DetailFamily::Shaded,
            ..Default::default()
        });
        assert!(shaded.reveal_m > modern.reveal_m * 2.0);
        assert!(shaded.shade_m > shaded.reveal_m);
    }
}

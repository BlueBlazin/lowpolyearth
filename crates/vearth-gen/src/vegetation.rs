//! Provider-free regional vegetation profiles, filmic foliage palettes, and
//! global ecological cover model.
//!
//! Compiled woodland communities map geographic, climatic, and topographic
//! contexts to compatible canopy forms without fetching runtime species data.
//! Profiles describe morphology, calibrated linear reflectance, and biome
//! affinities shared identically between 3D near trees and distant impostors.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TreeProfileId {
    EnglishOak,
    EuropeanBeech,
    SugarMaple,
    SilverBirch,
    Aspen,
    WeepingWillow,
    LondonPlane,
    Elm,
    ColumnarPoplar,
    HorseChestnut,
    NorwaySpruce,
    SilverFir,
    ScotsPine,
    StonePine,
    EuropeanLarch,
    Cedar,
    Redwood,
    ItalianCypress,
    Banyan,
    Kapok,
    RainforestEmergent,
    TropicalBroadleaf,
    RainforestUnderstory,
    TropicalDry,
    Mahogany,
    TropicalFig,
    UmbrellaAcacia,
    SavannaThorn,
    Olive,
    HolmOak,
    CorkOak,
    Mesquite,
    Baobab,
    RiverRedGum,
    OpenEucalyptus,
    Paperbark,
    Pohutukawa,
    NorfolkIslandPine,
    CoconutPalm,
    DatePalm,
    FanPalm,
    RoyalPalm,
    RedMangrove,
    Orchard,
    FloweringOrnamental,
    StreetColumnar,
    PlantationConifer,
    ParkRound,
}

pub const TREE_PROFILE_COUNT: usize = 48;

/// Runtime seasonal response retained in the voxel material id. Numeric
/// values are part of the compact foliage-material mapping; append rather
/// than reorder once released.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FoliageSeasonClass {
    EvergreenNeedle,
    EvergreenBroadleaf,
    DeciduousYellow,
    DeciduousOrange,
    DeciduousRed,
    DeciduousConifer,
    DroughtDeciduous,
    SpringFlowering,
    OrchardFlowering,
    TropicalBroadleaf,
    Palm,
}

pub const FOLIAGE_SEASON_CLASS_COUNT: u8 = 11;

/// Wind response for shading-only v1 foliage motion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FoliageMotionClass {
    Stiff,
    Broadleaf,
    Flexible,
    Frond,
}

pub const FOLIAGE_MOTION_CLASS_COUNT: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FoliageTraits {
    pub season: FoliageSeasonClass,
    pub motion: FoliageMotionClass,
}

impl TreeProfileId {
    /// Exhaustive by construction: adding a profile fails compilation until
    /// its seasonal and wind behavior is selected deliberately.
    pub const fn foliage_traits(self) -> FoliageTraits {
        use FoliageMotionClass as Motion;
        use FoliageSeasonClass as Season;
        use TreeProfileId::*;

        let (season, motion) = match self {
            EnglishOak => (Season::DeciduousOrange, Motion::Broadleaf),
            EuropeanBeech => (Season::DeciduousYellow, Motion::Broadleaf),
            SugarMaple => (Season::DeciduousRed, Motion::Broadleaf),
            SilverBirch | Aspen => (Season::DeciduousYellow, Motion::Flexible),
            WeepingWillow => (Season::DeciduousYellow, Motion::Flexible),
            LondonPlane => (Season::DeciduousOrange, Motion::Broadleaf),
            Elm => (Season::DeciduousYellow, Motion::Broadleaf),
            ColumnarPoplar => (Season::DeciduousYellow, Motion::Flexible),
            HorseChestnut => (Season::DeciduousOrange, Motion::Broadleaf),
            NorwaySpruce | SilverFir | ScotsPine | StonePine | Cedar | Redwood | ItalianCypress
            | NorfolkIslandPine | PlantationConifer => (Season::EvergreenNeedle, Motion::Stiff),
            EuropeanLarch => (Season::DeciduousConifer, Motion::Flexible),
            Banyan | Mahogany => (Season::TropicalBroadleaf, Motion::Broadleaf),
            Kapok | RainforestUnderstory | TropicalFig | RedMangrove => {
                (Season::TropicalBroadleaf, Motion::Flexible)
            }
            RainforestEmergent | TropicalBroadleaf => {
                (Season::TropicalBroadleaf, Motion::Broadleaf)
            }
            TropicalDry => (Season::DroughtDeciduous, Motion::Flexible),
            UmbrellaAcacia | SavannaThorn | Mesquite | Baobab => {
                (Season::DroughtDeciduous, Motion::Stiff)
            }
            Olive | HolmOak | CorkOak => (Season::EvergreenBroadleaf, Motion::Stiff),
            RiverRedGum | OpenEucalyptus | Paperbark => {
                (Season::EvergreenBroadleaf, Motion::Flexible)
            }
            Pohutukawa => (Season::SpringFlowering, Motion::Broadleaf),
            CoconutPalm | DatePalm | FanPalm | RoyalPalm => (Season::Palm, Motion::Frond),
            Orchard => (Season::OrchardFlowering, Motion::Broadleaf),
            FloweringOrnamental => (Season::SpringFlowering, Motion::Flexible),
            StreetColumnar => (Season::DeciduousYellow, Motion::Stiff),
            ParkRound => (Season::DeciduousOrange, Motion::Broadleaf),
        };
        FoliageTraits { season, motion }
    }
}

/// Filmic linear-RGB foliage reflectance and silhouette classification.
/// Calibrated to muted natural chlorophyll values (no neon greens) and shared
/// across 3D near trees and distant GPU impostors.
#[derive(Clone, Copy, Debug)]
pub struct FoliagePalette {
    /// Linear dark shadow core leaf reflectance.
    pub col_a: [f32; 3],
    /// Linear warm sunlit tip leaf reflectance.
    pub col_b: [f32; 3],
    /// Linear bark and twig reflectance.
    pub bark: [f32; 3],
    /// Linear autumn shadow core reflectance (ochre/russet/crimson).
    pub autumn_a: [f32; 3],
    /// Linear autumn sunlit tip reflectance.
    pub autumn_b: [f32; 3],
    /// Per-instance probability of autumn turn (0.0 for evergreens, 0.80..0.95 deciduous/larch).
    pub autumn_prob: f32,
    /// Analytic far-impostor silhouette family:
    /// 0 = spire, 1 = round, 2 = spindle, 3 = mound/scrub, 4 = palm.
    pub silhouette_group: u8,
}

const fn pal(
    col_a: [f32; 3],
    col_b: [f32; 3],
    bark: [f32; 3],
    autumn_a: [f32; 3],
    autumn_b: [f32; 3],
    autumn_prob: f32,
    silhouette_group: u8,
) -> FoliagePalette {
    FoliagePalette {
        col_a,
        col_b,
        bark,
        autumn_a,
        autumn_b,
        autumn_prob,
        silhouette_group,
    }
}

/// Calibrated filmic linear foliage palette for a tree profile.
pub const fn foliage_palette(id: TreeProfileId) -> FoliagePalette {
    use TreeProfileId::*;

    // Shared calibrated anchors in linear RGB.
    const SPRUCE_A: [f32; 3] = [0.012, 0.026, 0.016];
    const SPRUCE_B: [f32; 3] = [0.036, 0.058, 0.026];
    const SPRUCE_BARK: [f32; 3] = [0.070, 0.052, 0.038];

    const PINE_A: [f32; 3] = [0.018, 0.035, 0.022];
    const PINE_B: [f32; 3] = [0.052, 0.074, 0.032];
    const PINE_BARK: [f32; 3] = [0.160, 0.088, 0.042];

    const CEDAR_A: [f32; 3] = [0.014, 0.030, 0.018];
    const CEDAR_B: [f32; 3] = [0.042, 0.064, 0.028];
    const CEDAR_BARK: [f32; 3] = [0.095, 0.056, 0.036];

    const OAK_A: [f32; 3] = [0.024, 0.044, 0.010];
    const OAK_B: [f32; 3] = [0.076, 0.104, 0.020];
    const OAK_BARK: [f32; 3] = [0.085, 0.064, 0.044];
    const OAK_AUTUMN_A: [f32; 3] = [0.150, 0.052, 0.010];
    const OAK_AUTUMN_B: [f32; 3] = [0.275, 0.118, 0.016];

    const MAPLE_AUTUMN_A: [f32; 3] = [0.145, 0.022, 0.008];
    const MAPLE_AUTUMN_B: [f32; 3] = [0.285, 0.048, 0.012];

    const BIRCH_A: [f32; 3] = [0.036, 0.056, 0.014];
    const BIRCH_B: [f32; 3] = [0.108, 0.128, 0.026];
    const GOLD_AUTUMN_A: [f32; 3] = [0.165, 0.095, 0.012];
    const GOLD_AUTUMN_B: [f32; 3] = [0.295, 0.178, 0.018];

    const MED_A: [f32; 3] = [0.018, 0.030, 0.017];
    const MED_B: [f32; 3] = [0.058, 0.072, 0.038];
    const MED_BARK: [f32; 3] = [0.092, 0.070, 0.050];

    const TROP_A: [f32; 3] = [0.014, 0.036, 0.011];
    const TROP_B: [f32; 3] = [0.048, 0.084, 0.018];
    const TROP_BARK: [f32; 3] = [0.084, 0.064, 0.046];

    const ARID_A: [f32; 3] = [0.032, 0.042, 0.018];
    const ARID_B: [f32; 3] = [0.088, 0.094, 0.038];
    const ARID_BARK: [f32; 3] = [0.095, 0.068, 0.045];

    const EUC_A: [f32; 3] = [0.020, 0.034, 0.020];
    const EUC_B: [f32; 3] = [0.062, 0.082, 0.042];
    const EUC_BARK: [f32; 3] = [0.260, 0.232, 0.184];

    const PALM_A: [f32; 3] = [0.022, 0.046, 0.012];
    const PALM_B: [f32; 3] = [0.072, 0.102, 0.022];
    const PALM_BARK: [f32; 3] = [0.125, 0.086, 0.052];

    match id {
        NorwaySpruce | SilverFir | PlantationConifer | NorfolkIslandPine => {
            pal(SPRUCE_A, SPRUCE_B, SPRUCE_BARK, SPRUCE_A, SPRUCE_B, 0.0, 0)
        }
        Redwood => pal(
            SPRUCE_A,
            SPRUCE_B,
            [0.135, 0.052, 0.032],
            SPRUCE_A,
            SPRUCE_B,
            0.0,
            0,
        ),
        Cedar => pal(CEDAR_A, CEDAR_B, CEDAR_BARK, CEDAR_A, CEDAR_B, 0.0, 0),
        EuropeanLarch => pal(
            BIRCH_A,
            BIRCH_B,
            [0.105, 0.064, 0.038],
            GOLD_AUTUMN_A,
            GOLD_AUTUMN_B,
            0.92,
            0,
        ),
        ScotsPine => pal(PINE_A, PINE_B, PINE_BARK, PINE_A, PINE_B, 0.0, 1),
        StonePine => pal(
            PINE_A,
            PINE_B,
            [0.115, 0.068, 0.042],
            PINE_A,
            PINE_B,
            0.0,
            3,
        ),
        EnglishOak | LondonPlane | HorseChestnut | ParkRound => {
            pal(OAK_A, OAK_B, OAK_BARK, OAK_AUTUMN_A, OAK_AUTUMN_B, 0.84, 1)
        }
        EuropeanBeech | Elm | WeepingWillow => pal(
            OAK_A,
            OAK_B,
            [0.102, 0.080, 0.058],
            OAK_AUTUMN_A,
            GOLD_AUTUMN_B,
            0.88,
            1,
        ),
        SugarMaple => pal(
            OAK_A,
            OAK_B,
            OAK_BARK,
            MAPLE_AUTUMN_A,
            MAPLE_AUTUMN_B,
            0.95,
            1,
        ),
        SilverBirch => pal(
            BIRCH_A,
            BIRCH_B,
            [0.420, 0.400, 0.355],
            GOLD_AUTUMN_A,
            GOLD_AUTUMN_B,
            0.92,
            2,
        ),
        Aspen => pal(
            BIRCH_A,
            BIRCH_B,
            [0.280, 0.275, 0.220],
            GOLD_AUTUMN_A,
            GOLD_AUTUMN_B,
            0.92,
            2,
        ),
        ColumnarPoplar | StreetColumnar => pal(
            OAK_A,
            OAK_B,
            [0.105, 0.084, 0.060],
            GOLD_AUTUMN_A,
            GOLD_AUTUMN_B,
            0.84,
            2,
        ),
        ItalianCypress => pal(MED_A, MED_B, MED_BARK, MED_A, MED_B, 0.0, 2),
        HolmOak | CorkOak => pal(MED_A, MED_B, MED_BARK, MED_A, MED_B, 0.0, 1),
        Olive => pal(MED_A, MED_B, [0.112, 0.090, 0.064], MED_A, MED_B, 0.0, 3),
        Orchard | FloweringOrnamental => {
            pal(OAK_A, OAK_B, OAK_BARK, OAK_AUTUMN_A, OAK_AUTUMN_B, 0.82, 3)
        }
        TropicalBroadleaf | RainforestUnderstory | RainforestEmergent | Kapok | Mahogany
        | TropicalFig | Banyan | RedMangrove => {
            pal(TROP_A, TROP_B, TROP_BARK, TROP_A, TROP_B, 0.0, 1)
        }
        TropicalDry => pal(
            ARID_A,
            ARID_B,
            ARID_BARK,
            [0.145, 0.098, 0.028],
            [0.255, 0.185, 0.052],
            0.22,
            1,
        ),
        UmbrellaAcacia | SavannaThorn | Mesquite => pal(
            ARID_A,
            ARID_B,
            ARID_BARK,
            [0.145, 0.098, 0.028],
            [0.255, 0.185, 0.052],
            0.0,
            3,
        ),
        Baobab => pal(
            ARID_A,
            ARID_B,
            [0.168, 0.132, 0.095],
            ARID_A,
            ARID_B,
            0.0,
            1,
        ),
        RiverRedGum | OpenEucalyptus | Paperbark => {
            pal(EUC_A, EUC_B, EUC_BARK, EUC_A, EUC_B, 0.0, 1)
        }
        Pohutukawa => pal(MED_A, MED_B, MED_BARK, MED_A, MED_B, 0.0, 1),
        CoconutPalm | DatePalm | FanPalm | RoyalPalm => {
            pal(PALM_A, PALM_B, PALM_BARK, PALM_A, PALM_B, 0.0, 4)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CrownGrammar {
    Round,
    Spreading,
    Columnar,
    Weeping,
    Cone,
    Pine,
    Umbrella,
    Open,
    Emergent,
    Palm,
    Baobab,
    Rooted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootStyle {
    None,
    Banyan,
    Mangrove,
}

#[derive(Clone, Copy, Debug)]
pub struct TreeProfile {
    pub id: TreeProfileId,
    pub name: &'static str,
    pub grammar: CrownGrammar,
    pub height_m: [f32; 2],
    /// Crown radius as a fraction of total height.
    pub radius_ratio: [f32; 2],
    /// Lowest ordinary foliage as a fraction of total height.
    pub crown_base: f32,
    /// Trunk radius as a fraction of total height, clamped by the stamper.
    pub trunk_ratio: f32,
    /// Probability-like hint used to open gaps in the crown.
    pub openness: f32,
    pub bark: [u8; 3],
    pub leaves: [u8; 3],
    /// Persistent rendering behavior encoded into stamped crown materials.
    pub foliage: FoliageTraits,
    pub root_style: RootStyle,
    /// Grammar-specific variant used by feather/fan palms and conifer tiers.
    pub variant: u8,
}

#[allow(clippy::too_many_arguments)]
const fn profile(
    id: TreeProfileId,
    name: &'static str,
    grammar: CrownGrammar,
    height_m: [f32; 2],
    radius_ratio: [f32; 2],
    crown_base: f32,
    trunk_ratio: f32,
    openness: f32,
    bark: [u8; 3],
    leaves: [u8; 3],
    root_style: Option<RootStyle>,
    variant: u8,
) -> TreeProfile {
    TreeProfile {
        id,
        name,
        grammar,
        height_m,
        radius_ratio,
        crown_base,
        trunk_ratio,
        openness,
        bark,
        leaves,
        foliage: id.foliage_traits(),
        root_style: match root_style {
            Some(style) => style,
            None => RootStyle::None,
        },
        variant,
    }
}

use CrownGrammar::*;
use TreeProfileId::*;

/// Forty-eight calibrated tree profiles over twelve procedural grammars.
/// Dimensions reflect realistic natural forest heights and crown proportions;
/// sRGB anchors stay harmonious with `foliage_palette` linear reflectance.
pub const TREE_PROFILES: [TreeProfile; TREE_PROFILE_COUNT] = [
    profile(
        EnglishOak,
        "english-oak",
        Spreading,
        [7.5, 15.0],
        [0.34, 0.44],
        0.30,
        0.052,
        0.12,
        [82, 71, 59],
        [63, 77, 34],
        None,
        0,
    ),
    profile(
        EuropeanBeech,
        "european-beech",
        Round,
        [7.5, 15.0],
        [0.32, 0.42],
        0.34,
        0.044,
        0.08,
        [90, 79, 68],
        [62, 76, 35],
        None,
        0,
    ),
    profile(
        SugarMaple,
        "sugar-maple",
        Round,
        [7.5, 15.0],
        [0.32, 0.42],
        0.36,
        0.044,
        0.10,
        [82, 70, 58],
        [64, 78, 34],
        None,
        1,
    ),
    profile(
        SilverBirch,
        "silver-birch",
        Round,
        [6.5, 13.0],
        [0.17, 0.24],
        0.36,
        0.025,
        0.26,
        [174, 170, 161],
        [76, 86, 39],
        None,
        2,
    ),
    profile(
        Aspen,
        "aspen",
        Round,
        [6.5, 13.0],
        [0.17, 0.24],
        0.38,
        0.026,
        0.22,
        [144, 143, 129],
        [76, 86, 39],
        None,
        3,
    ),
    profile(
        WeepingWillow,
        "weeping-willow",
        Weeping,
        [7.5, 14.5],
        [0.34, 0.44],
        0.28,
        0.048,
        0.10,
        [86, 74, 58],
        [68, 80, 36],
        None,
        0,
    ),
    profile(
        LondonPlane,
        "london-plane",
        Spreading,
        [7.5, 15.0],
        [0.32, 0.43],
        0.36,
        0.048,
        0.14,
        [114, 104, 84],
        [63, 77, 35],
        None,
        1,
    ),
    profile(
        Elm,
        "elm",
        Spreading,
        [7.5, 15.0],
        [0.32, 0.44],
        0.34,
        0.045,
        0.14,
        [86, 74, 60],
        [61, 76, 34],
        None,
        2,
    ),
    profile(
        ColumnarPoplar,
        "columnar-poplar",
        Columnar,
        [8.0, 16.0],
        [0.10, 0.16],
        0.22,
        0.026,
        0.08,
        [92, 81, 68],
        [65, 79, 36],
        None,
        0,
    ),
    profile(
        HorseChestnut,
        "horse-chestnut",
        Round,
        [7.5, 14.5],
        [0.32, 0.42],
        0.34,
        0.046,
        0.08,
        [82, 70, 58],
        [60, 74, 34],
        None,
        4,
    ),
    profile(
        NorwaySpruce,
        "norway-spruce",
        Cone,
        [10.5, 20.5],
        [0.24, 0.32],
        0.14,
        0.032,
        0.08,
        [75, 65, 55],
        [43, 58, 40],
        None,
        0,
    ),
    profile(
        SilverFir,
        "silver-fir",
        Cone,
        [10.5, 20.5],
        [0.24, 0.32],
        0.16,
        0.032,
        0.10,
        [76, 67, 58],
        [44, 59, 41],
        None,
        1,
    ),
    profile(
        ScotsPine,
        "scots-pine",
        Pine,
        [11.0, 22.0],
        [0.26, 0.36],
        0.50,
        0.034,
        0.26,
        [112, 84, 58],
        [53, 66, 46],
        None,
        0,
    ),
    profile(
        StonePine,
        "stone-pine",
        Umbrella,
        [8.0, 16.0],
        [0.22, 0.30],
        0.56,
        0.036,
        0.18,
        [95, 74, 57],
        [52, 65, 45],
        None,
        1,
    ),
    profile(
        EuropeanLarch,
        "european-larch",
        Cone,
        [8.0, 16.5],
        [0.18, 0.24],
        0.20,
        0.030,
        0.18,
        [92, 72, 55],
        [74, 85, 39],
        None,
        2,
    ),
    profile(
        Cedar,
        "cedar",
        Cone,
        [11.0, 22.0],
        [0.24, 0.32],
        0.16,
        0.036,
        0.14,
        [87, 67, 54],
        [47, 61, 42],
        None,
        1,
    ),
    profile(
        Redwood,
        "redwood",
        Cone,
        [18.0, 32.0],
        [0.11, 0.16],
        0.20,
        0.038,
        0.16,
        [103, 64, 50],
        [43, 58, 40],
        None,
        3,
    ),
    profile(
        ItalianCypress,
        "italian-cypress",
        Columnar,
        [7.0, 14.5],
        [0.06, 0.10],
        0.08,
        0.026,
        0.04,
        [86, 74, 62],
        [53, 63, 45],
        None,
        1,
    ),
    profile(
        Banyan,
        "banyan",
        Rooted,
        [10.0, 18.5],
        [0.38, 0.48],
        0.30,
        0.056,
        0.12,
        [82, 71, 60],
        [50, 69, 33],
        Some(RootStyle::Banyan),
        0,
    ),
    profile(
        Kapok,
        "kapok",
        Emergent,
        [17.0, 27.0],
        [0.26, 0.36],
        0.62,
        0.048,
        0.20,
        [118, 108, 92],
        [50, 69, 33],
        None,
        0,
    ),
    profile(
        RainforestEmergent,
        "rainforest-emergent",
        Emergent,
        [17.0, 27.0],
        [0.26, 0.36],
        0.60,
        0.043,
        0.18,
        [88, 72, 58],
        [49, 68, 32],
        None,
        1,
    ),
    profile(
        TropicalBroadleaf,
        "tropical-broadleaf",
        Round,
        [10.0, 20.0],
        [0.34, 0.45],
        0.34,
        0.046,
        0.10,
        [82, 70, 58],
        [50, 69, 33],
        None,
        5,
    ),
    profile(
        RainforestUnderstory,
        "rainforest-understory",
        Round,
        [5.0, 11.0],
        [0.32, 0.44],
        0.24,
        0.044,
        0.16,
        [80, 68, 56],
        [52, 72, 34],
        None,
        6,
    ),
    profile(
        TropicalDry,
        "tropical-dry",
        Open,
        [6.0, 13.0],
        [0.32, 0.44],
        0.40,
        0.045,
        0.30,
        [88, 73, 58],
        [69, 74, 47],
        None,
        0,
    ),
    profile(
        Mahogany,
        "mahogany",
        Emergent,
        [10.0, 20.0],
        [0.34, 0.45],
        0.48,
        0.046,
        0.16,
        [96, 68, 52],
        [49, 68, 32],
        None,
        2,
    ),
    profile(
        TropicalFig,
        "tropical-fig",
        Spreading,
        [10.0, 20.0],
        [0.34, 0.45],
        0.32,
        0.052,
        0.12,
        [84, 71, 58],
        [50, 69, 33],
        None,
        3,
    ),
    profile(
        UmbrellaAcacia,
        "umbrella-acacia",
        Umbrella,
        [4.5, 9.0],
        [0.38, 0.52],
        0.52,
        0.045,
        0.22,
        [84, 70, 56],
        [69, 74, 47],
        None,
        0,
    ),
    profile(
        SavannaThorn,
        "savanna-thorn",
        Umbrella,
        [4.0, 8.5],
        [0.34, 0.48],
        0.46,
        0.040,
        0.32,
        [84, 68, 55],
        [70, 75, 48],
        None,
        2,
    ),
    profile(
        Olive,
        "olive",
        Umbrella,
        [4.0, 8.5],
        [0.34, 0.46],
        0.30,
        0.062,
        0.22,
        [94, 83, 70],
        [56, 64, 47],
        None,
        3,
    ),
    profile(
        HolmOak,
        "holm-oak",
        Spreading,
        [7.0, 14.0],
        [0.32, 0.44],
        0.30,
        0.052,
        0.12,
        [84, 72, 60],
        [54, 63, 45],
        None,
        4,
    ),
    profile(
        CorkOak,
        "cork-oak",
        Spreading,
        [7.0, 13.5],
        [0.34, 0.44],
        0.32,
        0.064,
        0.16,
        [90, 73, 58],
        [56, 65, 46],
        None,
        5,
    ),
    profile(
        Mesquite,
        "mesquite",
        Umbrella,
        [4.0, 8.5],
        [0.36, 0.50],
        0.36,
        0.050,
        0.36,
        [86, 70, 56],
        [69, 74, 47],
        None,
        4,
    ),
    profile(
        TreeProfileId::Baobab,
        "baobab",
        CrownGrammar::Baobab,
        [8.0, 16.0],
        [0.30, 0.42],
        0.62,
        0.140,
        0.38,
        [114, 101, 86],
        [68, 73, 46],
        None,
        0,
    ),
    profile(
        RiverRedGum,
        "river-red-gum",
        Open,
        [9.0, 18.0],
        [0.28, 0.38],
        0.40,
        0.052,
        0.28,
        [140, 132, 118],
        [57, 68, 50],
        None,
        1,
    ),
    profile(
        OpenEucalyptus,
        "open-eucalyptus",
        Open,
        [8.0, 16.0],
        [0.26, 0.38],
        0.44,
        0.043,
        0.34,
        [136, 128, 115],
        [57, 68, 50],
        None,
        2,
    ),
    profile(
        Paperbark,
        "paperbark",
        Open,
        [6.5, 13.0],
        [0.26, 0.36],
        0.34,
        0.056,
        0.26,
        [156, 150, 136],
        [56, 67, 49],
        None,
        3,
    ),
    profile(
        Pohutukawa,
        "pohutukawa",
        Spreading,
        [6.5, 13.5],
        [0.34, 0.44],
        0.28,
        0.056,
        0.16,
        [86, 72, 60],
        [54, 63, 45],
        None,
        6,
    ),
    profile(
        NorfolkIslandPine,
        "norfolk-island-pine",
        Cone,
        [10.0, 20.0],
        [0.16, 0.23],
        0.20,
        0.032,
        0.18,
        [82, 68, 56],
        [44, 59, 41],
        None,
        4,
    ),
    profile(
        CoconutPalm,
        "coconut-palm",
        Palm,
        [6.5, 14.0],
        [0.22, 0.30],
        0.78,
        0.022,
        0.44,
        [99, 82, 64],
        [61, 77, 36],
        None,
        0,
    ),
    profile(
        DatePalm,
        "date-palm",
        Palm,
        [6.5, 13.5],
        [0.22, 0.30],
        0.76,
        0.030,
        0.28,
        [98, 81, 63],
        [60, 76, 36],
        None,
        1,
    ),
    profile(
        FanPalm,
        "fan-palm",
        Palm,
        [6.5, 13.5],
        [0.22, 0.30],
        0.76,
        0.028,
        0.20,
        [98, 81, 63],
        [61, 77, 36],
        None,
        2,
    ),
    profile(
        RoyalPalm,
        "royal-palm",
        Palm,
        [7.5, 14.0],
        [0.22, 0.30],
        0.80,
        0.025,
        0.24,
        [124, 118, 106],
        [60, 76, 36],
        None,
        3,
    ),
    profile(
        RedMangrove,
        "red-mangrove",
        Rooted,
        [4.5, 9.0],
        [0.32, 0.44],
        0.38,
        0.055,
        0.12,
        [88, 66, 54],
        [50, 69, 33],
        Some(RootStyle::Mangrove),
        1,
    ),
    profile(
        Orchard,
        "orchard",
        Round,
        [4.0, 8.0],
        [0.32, 0.44],
        0.28,
        0.058,
        0.10,
        [86, 70, 56],
        [63, 77, 35],
        None,
        7,
    ),
    profile(
        FloweringOrnamental,
        "flowering-ornamental",
        Round,
        [4.0, 8.5],
        [0.30, 0.42],
        0.30,
        0.048,
        0.16,
        [88, 72, 58],
        [64, 78, 36],
        None,
        8,
    ),
    profile(
        StreetColumnar,
        "street-columnar",
        Columnar,
        [7.0, 14.0],
        [0.12, 0.18],
        0.22,
        0.030,
        0.08,
        [92, 80, 66],
        [64, 78, 35],
        None,
        2,
    ),
    profile(
        PlantationConifer,
        "plantation-conifer",
        Cone,
        [7.5, 16.5],
        [0.18, 0.24],
        0.16,
        0.031,
        0.06,
        [76, 65, 55],
        [43, 58, 40],
        None,
        5,
    ),
    profile(
        ParkRound,
        "park-round",
        Round,
        [7.0, 14.0],
        [0.32, 0.42],
        0.34,
        0.046,
        0.08,
        [84, 70, 58],
        [63, 77, 34],
        None,
        9,
    ),
];

#[inline]
pub fn tree_profile(id: TreeProfileId) -> &'static TreeProfile {
    &TREE_PROFILES[id as usize]
}

/// Deterministic sRGB tree colour for both streamed and object-local trees.
pub fn tree_color(
    id: TreeProfileId,
    trunk: bool,
    tree_shade: f32,
    detail: f32,
    height_frac: f32,
) -> [u8; 3] {
    let profile = tree_profile(id);
    let detail = detail.clamp(0.0, 1.0);
    let height = height_frac.clamp(0.0, 1.0);
    let blend = |a: [f32; 3], b: [f32; 3], t: f32| {
        let t = t.clamp(0.0, 1.0);
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    let to_u8 = |color: [f32; 3]| color.map(|channel| channel.round().clamp(0.0, 255.0) as u8);

    if trunk {
        let base = profile.bark.map(f32::from);
        let value = 0.78 + tree_shade * 0.14 + detail * 0.20 + height * 0.035;
        let mut color = base.map(|channel| channel * value);
        if detail < 0.22 {
            color = blend(color, [42.0, 34.0, 27.0], (0.22 - detail) * 0.65);
        } else if detail > 0.78 {
            color = blend(color, [154.0, 132.0, 102.0], (detail - 0.78) * 0.42);
        }
        return to_u8(color);
    }

    let base = profile.leaves.map(f32::from);
    let value = 0.74 + tree_shade * 0.14 + detail * 0.22 + height * 0.08;
    let hue = detail - 0.5;
    to_u8([
        base[0] * value * (1.0 - hue * 0.10),
        base[1] * value * (1.0 + hue * 0.12),
        base[2] * value * (1.0 - hue * 0.08),
    ])
}

#[derive(Clone, Copy, Debug)]
pub struct TreeEnvironment {
    pub lat_deg: f32,
    pub lon_deg: f32,
    pub temp_c: f32,
    pub arid: f32,
    pub elevation_m: f32,
    pub near_water: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteKind {
    Boreal,
    Alpine,
    EuropeanMontane,
    EuropeanSubalpine,
    TemperateEurope,
    TemperateNorthAmericaEast,
    TemperateNorthAmericaWest,
    TemperateEastAsia,
    TemperateGlobal,
    Mediterranean,
    TropicalAmericas,
    TropicalAfrica,
    TropicalAsia,
    AfricanSavanna,
    AustralianDry,
    AustralianTropical,
    AustralianTemperate,
    NewZealand,
    AridGlobal,
}

#[derive(Clone, Copy)]
struct WeightedProfile(TreeProfileId, u8);

const BOREAL: &[WeightedProfile] = &[
    WeightedProfile(NorwaySpruce, 55),
    WeightedProfile(SilverFir, 20),
    WeightedProfile(ScotsPine, 15),
    WeightedProfile(SilverBirch, 5),
    WeightedProfile(Aspen, 5),
];
const BOREAL_NA: &[WeightedProfile] = &[
    WeightedProfile(NorwaySpruce, 55),
    WeightedProfile(SilverFir, 20),
    WeightedProfile(ScotsPine, 15),
    WeightedProfile(Aspen, 10),
];
const BOREAL_EUR: &[WeightedProfile] = &[
    WeightedProfile(NorwaySpruce, 55),
    WeightedProfile(SilverFir, 20),
    WeightedProfile(ScotsPine, 15),
    WeightedProfile(SilverBirch, 10),
];
const BOREAL_SIBERIA: &[WeightedProfile] = &[
    WeightedProfile(EuropeanLarch, 45),
    WeightedProfile(NorwaySpruce, 30),
    WeightedProfile(ScotsPine, 20),
    WeightedProfile(SilverBirch, 5),
];
const ALPINE: &[WeightedProfile] = &[
    WeightedProfile(NorwaySpruce, 50),
    WeightedProfile(SilverFir, 20),
    WeightedProfile(EuropeanLarch, 18),
    WeightedProfile(ScotsPine, 12),
];
const ALPINE_NA_WEST: &[WeightedProfile] = &[
    WeightedProfile(NorwaySpruce, 45),
    WeightedProfile(SilverFir, 30),
    WeightedProfile(ScotsPine, 25),
];
const EUROPEAN_VALLEY_MIXED: &[WeightedProfile] = &[
    WeightedProfile(EuropeanBeech, 28),
    WeightedProfile(NorwaySpruce, 28),
    WeightedProfile(SilverFir, 16),
    WeightedProfile(EnglishOak, 16),
    WeightedProfile(SilverBirch, 12),
];
const EUROPEAN_MONTANE: &[WeightedProfile] = &[
    WeightedProfile(NorwaySpruce, 55),
    WeightedProfile(SilverFir, 25),
    WeightedProfile(EuropeanLarch, 20),
];
const EUROPEAN_SUBALPINE: &[WeightedProfile] = &[
    WeightedProfile(NorwaySpruce, 60),
    WeightedProfile(EuropeanLarch, 28),
    WeightedProfile(SilverFir, 12),
];
const EUROPE: &[WeightedProfile] = &[
    WeightedProfile(EnglishOak, 45),
    WeightedProfile(EuropeanBeech, 35),
    WeightedProfile(SilverBirch, 12),
    WeightedProfile(Elm, 8),
];
const NA_EAST: &[WeightedProfile] = &[
    WeightedProfile(SugarMaple, 32),
    WeightedProfile(EnglishOak, 28),
    WeightedProfile(EuropeanBeech, 14),
    WeightedProfile(ScotsPine, 14),
    WeightedProfile(SilverFir, 12),
];
const NA_WEST: &[WeightedProfile] = &[
    WeightedProfile(ScotsPine, 40),
    WeightedProfile(SilverFir, 30),
    WeightedProfile(Cedar, 20),
    WeightedProfile(EnglishOak, 6),
    WeightedProfile(Aspen, 4),
];
const NA_WEST_REDWOOD: &[WeightedProfile] = &[
    WeightedProfile(Redwood, 42),
    WeightedProfile(SilverFir, 30),
    WeightedProfile(Cedar, 28),
];
const SW_US_RIM: &[WeightedProfile] = &[
    WeightedProfile(ScotsPine, 45),
    WeightedProfile(Olive, 30),
    WeightedProfile(Mesquite, 25),
];
const EAST_ASIA: &[WeightedProfile] = &[
    WeightedProfile(SugarMaple, 38),
    WeightedProfile(EuropeanBeech, 24),
    WeightedProfile(EnglishOak, 16),
    WeightedProfile(Cedar, 15),
    WeightedProfile(ScotsPine, 7),
];
const SUBTROPICAL_CHINA: &[WeightedProfile] = &[
    WeightedProfile(TropicalBroadleaf, 52),
    WeightedProfile(RainforestUnderstory, 34),
    WeightedProfile(ScotsPine, 14),
];
const SUBTROPICAL_CHINA_RIDGE: &[WeightedProfile] = &[
    WeightedProfile(ScotsPine, 45),
    WeightedProfile(TropicalBroadleaf, 35),
    WeightedProfile(RainforestUnderstory, 20),
];
const TEMPERATE_GLOBAL: &[WeightedProfile] = &[
    WeightedProfile(EnglishOak, 32),
    WeightedProfile(EuropeanBeech, 26),
    WeightedProfile(SilverBirch, 14),
    WeightedProfile(ScotsPine, 16),
    WeightedProfile(SilverFir, 12),
];
const MEDITERRANEAN: &[WeightedProfile] = &[
    WeightedProfile(HolmOak, 34),
    WeightedProfile(StonePine, 26),
    WeightedProfile(Olive, 22),
    WeightedProfile(ItalianCypress, 18),
];
const MEDITERRANEAN_IBERIA: &[WeightedProfile] = &[
    WeightedProfile(CorkOak, 32),
    WeightedProfile(HolmOak, 30),
    WeightedProfile(StonePine, 20),
    WeightedProfile(Olive, 18),
];
const TROPICAL_AMERICAS: &[WeightedProfile] = &[
    WeightedProfile(TropicalBroadleaf, 38),
    WeightedProfile(RainforestUnderstory, 24),
    WeightedProfile(Mahogany, 18),
    WeightedProfile(RainforestEmergent, 12),
    WeightedProfile(Kapok, 8),
];
const ANDEAN_CLOUD: &[WeightedProfile] = &[
    WeightedProfile(TropicalBroadleaf, 55),
    WeightedProfile(RainforestUnderstory, 45),
];
const TROPICAL_ISLAND_COAST: &[WeightedProfile] = &[
    WeightedProfile(CoconutPalm, 70),
    WeightedProfile(TropicalFig, 30),
];
const TROPICAL_ISLAND_MID: &[WeightedProfile] = &[
    WeightedProfile(TropicalBroadleaf, 50),
    WeightedProfile(RainforestUnderstory, 35),
    WeightedProfile(CoconutPalm, 15),
];
const TROPICAL_MANGROVE: &[WeightedProfile] = &[
    WeightedProfile(RedMangrove, 76),
    WeightedProfile(TropicalFig, 12),
    WeightedProfile(CoconutPalm, 12),
];
const SUBTROPICAL_SWAMP: &[WeightedProfile] = &[
    WeightedProfile(WeepingWillow, 44),
    WeightedProfile(ItalianCypress, 28),
    WeightedProfile(ColumnarPoplar, 14),
    WeightedProfile(Paperbark, 14),
];
const TEMPERATE_WETLAND: &[WeightedProfile] = &[
    WeightedProfile(WeepingWillow, 48),
    WeightedProfile(SilverBirch, 22),
    WeightedProfile(ColumnarPoplar, 18),
    WeightedProfile(Aspen, 12),
];
const SAKURA_GROVE: &[WeightedProfile] = &[
    WeightedProfile(FloweringOrnamental, 78),
    WeightedProfile(SugarMaple, 12),
    WeightedProfile(Cedar, 10),
];
const TROPICAL_AFRICA: &[WeightedProfile] = &[
    WeightedProfile(TropicalBroadleaf, 36),
    WeightedProfile(RainforestUnderstory, 24),
    WeightedProfile(Mahogany, 16),
    WeightedProfile(TropicalFig, 14),
    WeightedProfile(RainforestEmergent, 10),
];
const TROPICAL_ASIA: &[WeightedProfile] = &[
    WeightedProfile(TropicalBroadleaf, 34),
    WeightedProfile(RainforestUnderstory, 22),
    WeightedProfile(TropicalFig, 16),
    WeightedProfile(Banyan, 10),
    WeightedProfile(RainforestEmergent, 10),
    WeightedProfile(Mahogany, 8),
];
const AFRICAN_SAVANNA: &[WeightedProfile] = &[
    WeightedProfile(UmbrellaAcacia, 36),
    WeightedProfile(SavannaThorn, 28),
    WeightedProfile(TropicalDry, 18),
    WeightedProfile(TreeProfileId::Baobab, 10),
    WeightedProfile(Mesquite, 8),
];
const AUSTRALIAN_DRY: &[WeightedProfile] = &[
    WeightedProfile(OpenEucalyptus, 42),
    WeightedProfile(RiverRedGum, 24),
    WeightedProfile(UmbrellaAcacia, 16),
    WeightedProfile(SavannaThorn, 10),
    WeightedProfile(Paperbark, 8),
];
const AUSTRALIAN_TROPICAL: &[WeightedProfile] = &[
    WeightedProfile(Paperbark, 26),
    WeightedProfile(RiverRedGum, 24),
    WeightedProfile(OpenEucalyptus, 22),
    WeightedProfile(TropicalBroadleaf, 16),
    WeightedProfile(RainforestUnderstory, 12),
];
const AUSTRALIAN_TEMPERATE: &[WeightedProfile] = &[
    WeightedProfile(OpenEucalyptus, 46),
    WeightedProfile(RiverRedGum, 34),
    WeightedProfile(Paperbark, 12),
    WeightedProfile(NorfolkIslandPine, 8),
];
const AUSTRALIAN_RIPARIAN: &[WeightedProfile] = &[
    WeightedProfile(RiverRedGum, 64),
    WeightedProfile(Paperbark, 36),
];
const NEW_ZEALAND_SOUTH: &[WeightedProfile] = &[
    WeightedProfile(HolmOak, 30),
    WeightedProfile(EuropeanBeech, 25),
    WeightedProfile(SilverFir, 25),
    WeightedProfile(Cedar, 20),
];
const NEW_ZEALAND_NORTH: &[WeightedProfile] = &[
    WeightedProfile(Pohutukawa, 30),
    WeightedProfile(HolmOak, 25),
    WeightedProfile(SilverFir, 25),
    WeightedProfile(Cedar, 20),
];
const PATAGONIA_BEECH: &[WeightedProfile] = &[WeightedProfile(EuropeanBeech, 100)];
const ARID_GLOBAL: &[WeightedProfile] = &[
    WeightedProfile(Mesquite, 34),
    WeightedProfile(SavannaThorn, 24),
    WeightedProfile(UmbrellaAcacia, 18),
    WeightedProfile(Olive, 14),
    WeightedProfile(TropicalDry, 10),
];
const MANAGED_COOL: &[WeightedProfile] = &[
    WeightedProfile(LondonPlane, 18),
    WeightedProfile(StreetColumnar, 14),
    WeightedProfile(ParkRound, 18),
    WeightedProfile(FloweringOrnamental, 14),
    WeightedProfile(Orchard, 9),
    WeightedProfile(HorseChestnut, 10),
    WeightedProfile(WeepingWillow, 7),
    WeightedProfile(ColumnarPoplar, 5),
    WeightedProfile(PlantationConifer, 5),
];
const MANAGED_WARM: &[WeightedProfile] = &[
    WeightedProfile(ParkRound, 18),
    WeightedProfile(FloweringOrnamental, 14),
    WeightedProfile(StreetColumnar, 10),
    WeightedProfile(Orchard, 10),
    WeightedProfile(FanPalm, 10),
    WeightedProfile(DatePalm, 10),
    WeightedProfile(RoyalPalm, 10),
    WeightedProfile(Olive, 8),
    WeightedProfile(TropicalFig, 10),
];

#[inline]
fn longitude(lon: f32) -> f32 {
    (lon + 180.0).rem_euclid(360.0) - 180.0
}

#[inline]
pub(crate) fn smooth_ramp(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn unit(seed: u64) -> f32 {
    ((splitmix(seed) >> 40) as f32) / (1u32 << 24) as f32
}

fn sphere_dir(lat_deg: f32, lon_deg: f32) -> [f64; 3] {
    let lat = f64::from(lat_deg).to_radians();
    let lon = f64::from(longitude(lon_deg)).to_radians();
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

/// Seamless 3D unit-sphere value noise in `[0, 1]` with zero longitude or
/// cube-face seams. `scale` is cycles per Earth radius (`6_371_000 / wavelength_m`).
fn sphere_noise(lat_deg: f32, lon_deg: f32, scale: f64, salt: u64) -> f32 {
    let dir = sphere_dir(lat_deg, lon_deg);
    let point = dir.map(|p| p * scale);
    let base = point.map(|p| p.floor() as i64);
    let blend = std::array::from_fn::<_, 3, _>(|axis| {
        let f = point[axis] - base[axis] as f64;
        f * f * (3.0 - 2.0 * f)
    });
    let mut result = 0.0_f64;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let offset = [dx, dy, dz];
                let mut seed = salt;
                let mut weight = 1.0;
                for axis in 0..3 {
                    seed = splitmix(seed ^ (base[axis] + offset[axis]) as u64);
                    weight *= if offset[axis] == 0 {
                        1.0 - blend[axis]
                    } else {
                        blend[axis]
                    };
                }
                result += weight * f64::from(unit(seed));
            }
        }
    }
    result as f32
}

/// Smooth ~45 m stand-age undulation in `[0, 1]` for coherent canopy height waves.
pub fn stand_age_noise(lat_deg: f32, lon_deg: f32) -> f32 {
    sphere_noise(lat_deg, lon_deg, 141_578.0, 0x5354_414e_4441_4745)
}

/// Smooth ~120 m stand-species noise in `[0, 1]` for multi-species woodland pockets.
fn stand_species_noise(lat_deg: f32, lon_deg: f32) -> f32 {
    sphere_noise(lat_deg, lon_deg, 53_092.0, 0x5350_4543_4945_5331)
}

/// Global physical alpine and arctic treeline elevation in metres, undulated by
/// `±200 m` via continuous unit-sphere noise so treeline contours bend organically
/// across ridges and valleys.
pub fn treeline_elevation_m(lat_deg: f32, lon_deg: f32) -> f32 {
    let lon = longitude(lon_deg);
    let base = (4600.0 - 52.0 * (lat_deg.abs() - 15.0).max(0.0)).clamp(300.0, 4800.0);
    let undulation = (sphere_noise(lat_deg, lon_deg, 4_200.0, 0x5452_4545_4c49_4e45) - 0.5) * 400.0;
    let mut treeline = (base + undulation).clamp(300.0, 4800.0);
    // Patagonian southern beech is confined to sheltered valleys below ~1050 m.
    if lat_deg < -38.0 && (-76.0..=-66.0).contains(&lon) {
        treeline = treeline.min(1050.0 + undulation * 0.25);
    }
    treeline
}

/// Global ecological tree cover factor in `[0, 1]`.
///
/// Combines a global aridity gate (zero desert trees where `arid > 0.80` unless
/// oasis), physical alpine/arctic treeline gate, strict slope cliff gate, and
/// continuous 3D unit-sphere stand-clumping noise (`~220 m` macro + `~55 m` meso)
/// with a sharp ecotone threshold for unmapped wild terrain.
#[allow(clippy::too_many_arguments)]
pub fn forest_cover(
    lat_deg: f32,
    lon_deg: f32,
    elev_m: f32,
    temp_c: f32,
    arid: f32,
    slope_tan: f32,
    near_water: bool,
    is_mapped_forest: bool,
    is_mapped_scrub: bool,
) -> f32 {
    // 1. Global Aridity Gate: hyper-arid deserts (Sahara, Erg Chebbi) -> 0.0.
    let arid_factor = if near_water {
        1.0
    } else {
        smooth_ramp(0.80, 0.54, arid)
    };
    if arid_factor <= 0.001 {
        return 0.0;
    }

    // 2. Global Physical Alpine & Arctic Treeline Gate.
    // Mapped OSM forests (`Forest | RegionalForest`) reflect observed woodland,
    // so only cut off extreme permanent glaciers/icecaps (`temp_c < -8.5 C` or
    // `elev_m > treeline + 200 m`).
    let treeline_elev_m = treeline_elevation_m(lat_deg, lon_deg);
    let thermal_factor = if is_mapped_forest {
        smooth_ramp(-8.5, -6.5, temp_c)
            * smooth_ramp(treeline_elev_m + 200.0, treeline_elev_m - 220.0, elev_m)
    } else {
        smooth_ramp(-5.8, -0.8, temp_c)
            * smooth_ramp(treeline_elev_m + 160.0, treeline_elev_m - 300.0, elev_m)
    };
    if thermal_factor <= 0.001 {
        return 0.0;
    }

    // 3. Slope Cliff Gate: mapped OSM alpine/fjord/karst forests hold steep slopes
    //    up to `slope_tan = 1.45` (~55 deg), shedding only near-vertical rock walls
    //    (> 60 deg); unmapped wild & arid rims stay stricter.
    let slope_factor = if is_mapped_forest {
        smooth_ramp(1.80, 1.25, slope_tan.max(0.0))
    } else {
        let arid_slope = smooth_ramp(0.45, 0.72, arid);
        let slope_hi = 0.85 + (0.55 - 0.85) * arid_slope;
        let slope_lo = 0.42 + (0.30 - 0.42) * arid_slope;
        smooth_ramp(slope_hi, slope_lo, slope_tan.max(0.0))
    };
    if slope_factor <= 0.001 {
        return 0.0;
    }

    // Mapped OSM forests are continuous real woodland — do not punch arbitrary
    // `stand_macro` noise holes into them.
    if is_mapped_forest {
        return (arid_factor * thermal_factor * slope_factor).clamp(0.0, 1.0);
    }

    // 4. Continuous 3D Unit-Sphere Stand Clumping (~220 m macro + ~55 m meso).
    let stand_macro = sphere_noise(lat_deg, lon_deg, 28_959.0, 0x5354_414e_444d_4143);
    let stand_meso = sphere_noise(lat_deg, lon_deg, 115_836.0, 0x5354_414e_444d_4553);

    if is_mapped_scrub {
        let patchy = smooth_ramp(0.36, 0.70, stand_macro) * 0.65;
        return (patchy * arid_factor * thermal_factor * slope_factor).clamp(0.0, 1.0);
    }

    // Unmapped wild land: emit coherent sweeping stands on humid mountain slopes
    // while holding a sharp ecotone threshold on flatter/drier land to avoid
    // isolated polka-dot speckles on bare mountains.
    if arid_factor <= 0.30 || thermal_factor <= 0.25 || slope_factor <= 0.20 {
        return 0.0;
    }
    let humid_slope = arid < 0.45 && (0.08..=0.78).contains(&slope_tan);
    let grove_lo = if humid_slope { 0.24 } else { 0.44 };
    let grove_hi = if humid_slope { 0.50 } else { 0.70 };
    let raw_grove = smooth_ramp(grove_lo, grove_hi, stand_macro * 0.72 + stand_meso * 0.28);
    let grove = if humid_slope {
        0.24 + 0.76 * raw_grove
    } else {
        raw_grove
    };
    let final_cover = grove * arid_factor * thermal_factor * slope_factor;
    let cutoff = if humid_slope { 0.14 } else { 0.24 };
    if final_cover < cutoff {
        0.0
    } else {
        smooth_ramp(cutoff, 0.66, final_cover)
    }
}

/// Climate-inferred woodland tree cover in `[0, 1]` for unmapped humid/temperate
/// slopes (`slope_tan in [0.09, 0.78]`).
///
/// Produces continuous, sweeping hillside forest canopies wherever OSM omits
/// `natural=wood` (e.g. Kanazawa, Queenstown, Bern, Innsbruck, Dolomites,
/// Rockies, Norway) while keeping flat valleys/cities (`slope_tan < 0.09`),
/// steep cliffs (`slope_tan > 0.78`), arid deserts/canyons, and above-treeline
/// alpine slopes at strictly `0.0`.
#[allow(clippy::too_many_arguments)]
pub fn inferred_hillside_forest_cover(
    lat_deg: f32,
    lon_deg: f32,
    elev_m: f32,
    temp_c: f32,
    arid: f32,
    precipitation_mm_day: f32,
    relative_humidity: f32,
    slope_tan: f32,
) -> f32 {
    if !(0.09..=0.78).contains(&slope_tan) || elev_m <= 2.0 {
        return 0.0;
    }
    // Compensate for 1-degree WorldClim coastal ocean-mask cells where land
    // precipitation drops below `0.05` despite high maritime humidity (e.g.
    // coastal Japan, NZ fjords), while keeping real dry-land deserts/canyons strict.
    let ocean_precip_dropout = precipitation_mm_day < 0.05 && relative_humidity >= 0.62;
    let shoreline_precip_blend =
        !ocean_precip_dropout && precipitation_mm_day < 0.25 && relative_humidity >= 0.64;
    let effective_arid = if ocean_precip_dropout {
        (1.0 - relative_humidity).clamp(0.0, 0.35)
    } else if shoreline_precip_blend {
        arid.min((1.0 - relative_humidity + 0.14).clamp(0.0, 0.52))
    } else {
        arid
    };
    let effective_precip = if ocean_precip_dropout {
        2.8
    } else {
        precipitation_mm_day
    };
    // Maritime fog-belt / Mediterranean coastal slopes (e.g. Big Sur, coastal
    // California, Mediterranean headlands) hold patchy oak/cypress/redwood
    // groves in humid canyons even during dry summer months (`humid >= 0.60`),
    // while dry-land deserts & arid canyons (`humid < 0.58` or `arid >= 0.62`) stay 0.
    let coastal_fog_grove = shoreline_precip_blend
        || (relative_humidity >= 0.60 && effective_arid < 0.62 && effective_precip < 1.5);
    if !coastal_fog_grove
        && (effective_arid >= 0.50
            || (effective_precip < 1.5 && (relative_humidity < 0.58 || effective_arid >= 0.42)))
    {
        return 0.0;
    }
    let precip_w = smooth_ramp(1.4, 2.5, effective_precip);
    let humid_w = smooth_ramp(0.56, 0.70, relative_humidity);
    let arid_w = if coastal_fog_grove {
        smooth_ramp(0.62, 0.34, effective_arid) * 0.68
    } else {
        smooth_ramp(0.50, 0.28, effective_arid)
    };
    let moisture_factor = precip_w.max(humid_w) * arid_w;
    if moisture_factor <= 0.01 {
        return 0.0;
    }
    let treeline_elev_m = treeline_elevation_m(lat_deg, lon_deg);
    let thermal_factor = smooth_ramp(-3.5, 2.5, temp_c)
        * smooth_ramp(treeline_elev_m + 60.0, treeline_elev_m - 260.0, elev_m);
    if thermal_factor <= 0.01 {
        return 0.0;
    }
    let slope_factor = smooth_ramp(0.09, 0.16, slope_tan) * smooth_ramp(0.78, 0.56, slope_tan);
    if slope_factor <= 0.01 {
        return 0.0;
    }
    let stand_macro = sphere_noise(lat_deg, lon_deg, 28_959.0, 0x5354_414e_444d_4143);
    let stand_meso = sphere_noise(lat_deg, lon_deg, 115_836.0, 0x5354_414e_444d_4553);
    let stand_wave = stand_macro * 0.70 + stand_meso * 0.30;
    // Humid mountain slopes carry velvety continuous forest carpets with
    // organic density undulation; drier coastal/Mediterranean foothills hold
    // patchy ravine/canyon woodland groves separated by open grassy bluffs.
    let (glade_lo, glade_hi, continuity_floor) = if coastal_fog_grove {
        (0.46, 0.68, 0.0)
    } else {
        let lo = 0.34 - 0.14 * moisture_factor;
        (lo, lo + 0.24, 0.35 * moisture_factor)
    };
    let grove =
        continuity_floor + (1.0 - continuity_floor) * smooth_ramp(glade_lo, glade_hi, stand_wave);
    let raw = grove * moisture_factor * thermal_factor * slope_factor;
    if raw < 0.14 {
        0.0
    } else {
        (smooth_ramp(0.14, 0.56, raw) * 0.94).clamp(0.0, 0.94)
    }
}

/// Climate-inferred low-stature 3D shrub, coastal chaparral, moorland heath,
/// and subalpine krummholz cover in `[0, 1]`.
///
/// Forms organic clumped bush mats on open non-desert hillsides, coastal
/// bluffs, Mediterranean slopes, moors, and subalpine transition zones up to
/// `treeline_elev_m + 320 m`. Returns strictly `0.0` on flat land
/// (`slope_tan < 0.06`), water/shorelines (`elev_m <= 2.0`), sheer cliffs
/// (`slope_tan > 0.85`), hyper-arid deserts (`arid >= 0.72 && humidity < 0.42`),
/// and arctic/nival ice (`temp_c < -5.0` or `elev_m > treeline + 320 m`).
#[allow(clippy::too_many_arguments)]
pub fn inferred_shrub_chaparral_cover(
    lat_deg: f32,
    lon_deg: f32,
    elev_m: f32,
    temp_c: f32,
    arid: f32,
    precipitation_mm_day: f32,
    relative_humidity: f32,
    slope_tan: f32,
) -> f32 {
    if !(0.06..=0.85).contains(&slope_tan) || elev_m <= 2.0 || temp_c < -5.0 {
        return 0.0;
    }
    let ocean_precip_dropout = precipitation_mm_day < 0.35 && relative_humidity >= 0.62;
    let effective_arid = if ocean_precip_dropout {
        arid.min((1.0 - relative_humidity).clamp(0.0, 0.48))
    } else {
        arid
    };
    let effective_precip = if ocean_precip_dropout {
        precipitation_mm_day.max(1.35 * smooth_ramp(0.60, 0.78, relative_humidity))
    } else {
        precipitation_mm_day
    };
    if (effective_arid >= 0.72 && relative_humidity < 0.42) || effective_arid >= 0.85 {
        return 0.0;
    }

    let treeline_elev_m = treeline_elevation_m(lat_deg, lon_deg);
    if elev_m > treeline_elev_m + 320.0 {
        return 0.0;
    }

    let rain_w =
        smooth_ramp(0.35, 1.85, effective_precip) * smooth_ramp(0.74, 0.36, effective_arid);
    let maritime_fog =
        smooth_ramp(0.45, 0.68, relative_humidity) * smooth_ramp(0.84, 0.44, effective_arid);
    let moisture_factor = rain_w.max(maritime_fog * 0.92).clamp(0.0, 1.0);
    if moisture_factor <= 0.01 {
        return 0.0;
    }

    let thermal_factor = smooth_ramp(-5.0, -0.5, temp_c)
        * smooth_ramp(treeline_elev_m + 320.0, treeline_elev_m - 60.0, elev_m);
    if thermal_factor <= 0.01 {
        return 0.0;
    }

    let slope_factor = smooth_ramp(0.06, 0.14, slope_tan) * smooth_ramp(0.85, 0.62, slope_tan);
    if slope_factor <= 0.01 {
        return 0.0;
    }

    // Multi-scale seamless 3D unit-sphere clumping (~165 m coastal chaparral
    // sweeps, ~46 m hillside shrub cushions, ~19 m dense thicket cores) so
    // hillsides alternate organically between bush mats and open grass glades.
    let patch_macro = sphere_noise(lat_deg, lon_deg, 38_500.0, 0x5348_5255_424d_4143);
    let patch_meso = sphere_noise(lat_deg, lon_deg, 138_000.0, 0x5348_5255_424d_4553);
    let patch_micro = sphere_noise(lat_deg, lon_deg, 340_000.0, 0x5348_5255_424d_4943);
    let clump_wave = patch_macro * 0.50 + patch_meso * 0.34 + patch_micro * 0.16;

    let krummholz_t = smooth_ramp(treeline_elev_m - 220.0, treeline_elev_m + 80.0, elev_m);
    let mat_lo = 0.42 + 0.05 * krummholz_t;
    let mat_hi = 0.68 + 0.05 * krummholz_t;
    let clump = smooth_ramp(mat_lo, mat_hi, clump_wave);

    let raw = clump * moisture_factor * thermal_factor * slope_factor;
    if raw < 0.14 {
        0.0
    } else {
        (smooth_ramp(0.14, 0.60, raw) * 0.86).clamp(0.0, 0.86)
    }
}

const SHRUB_KRUMMHOLZ: &[WeightedProfile] = &[
    WeightedProfile(StonePine, 40),
    WeightedProfile(Olive, 35),
    WeightedProfile(Orchard, 25),
];
const SHRUB_TROPICAL: &[WeightedProfile] = &[
    WeightedProfile(RainforestUnderstory, 55),
    WeightedProfile(Orchard, 25),
    WeightedProfile(Olive, 20),
];
const SHRUB_SEMI_ARID: &[WeightedProfile] = &[
    WeightedProfile(Olive, 42),
    WeightedProfile(Mesquite, 28),
    WeightedProfile(SavannaThorn, 18),
    WeightedProfile(HolmOak, 12),
];
const SHRUB_COASTAL_CHAPARRAL: &[WeightedProfile] = &[
    WeightedProfile(Olive, 42),
    WeightedProfile(Orchard, 32),
    WeightedProfile(HolmOak, 14),
    WeightedProfile(StonePine, 12),
];

/// Selects a compact, wide-crowned bushy profile (`silhouette_group == 3`
/// mound/scrub or low spreading canopy) suited to coastal chaparral,
/// Mediterranean maquis, moorland heath, or subalpine krummholz.
pub fn select_shrub_profile(
    env: TreeEnvironment,
    candidate_seed: u64,
    stand_seed: u64,
) -> TreeProfileId {
    let treeline = treeline_elevation_m(env.lat_deg, env.lon_deg);
    let items = if env.elevation_m > treeline - 220.0 || env.temp_c < 4.5 {
        SHRUB_KRUMMHOLZ
    } else if env.temp_c >= 19.0 && env.arid < 0.48 {
        SHRUB_TROPICAL
    } else if env.arid >= 0.48 {
        SHRUB_SEMI_ARID
    } else {
        SHRUB_COASTAL_CHAPARRAL
    };
    let stand_raw = stand_species_noise(env.lat_deg, env.lon_deg);
    let stand_draw = ((stand_raw - 0.5) * 1.65 + 0.5).clamp(0.0, 0.999_999);
    let draw = if unit(candidate_seed ^ 0x5348_5255_4250_524f) < 0.70 {
        stand_draw
    } else {
        unit(stand_seed ^ candidate_seed ^ 0x5348_5255_424d_4958)
    };
    choose_weighted(items, draw)
}

/// Compact low-stature shrub height in `[2.2, 5.5] m` for coastal chaparral,
/// hillside bushes, and windswept alpine krummholz cushions.
pub fn shrub_height_m(
    profile: TreeProfileId,
    env: TreeEnvironment,
    slope_tan: f32,
    seed: u64,
) -> f32 {
    let treeline = treeline_elevation_m(env.lat_deg, env.lon_deg);
    let krummholz = smooth_ramp(treeline - 240.0, treeline + 140.0, env.elevation_m);
    let slope_stunt = 1.0 - 0.22 * smooth_ramp(0.32, 0.80, slope_tan.max(0.0));
    let clump_age = 0.86 + 0.28 * stand_age_noise(env.lat_deg, env.lon_deg);
    let r = unit(seed ^ 0x5348_5255_425f_4854);
    let base = 2.25 + 3.05 * r.powf(1.25);
    let krummholz_scale = 1.0 - 0.28 * krummholz;
    // Keep tall-canonical evergreen profiles (`StonePine`, `HolmOak`) above
    // their 0.35 mesh scale clamp while staying strictly compact (`<= 5.5 m`).
    let min_h = match profile {
        StonePine => 3.4,
        HolmOak => 3.0,
        _ => 2.2,
    };
    (base * clump_age * slope_stunt * krummholz_scale).clamp(min_h, 5.5)
}

/// Continuous 4-stage forest-edge density & stature ramp on warped signed
/// distance `s_forest` (`+` inside mapped forest, `-` outside, metres):
/// - `< -14 m`: `(0.0, 1.0)` (open meadow)
/// - `[-14, -2 m]`: pioneer skirt, density `0.04..0.22`, stature `0.52..0.72`
/// - `[-2, +22 m]`: forest mantle, density `0.22..0.92`, stature `0.72..0.98`
/// - `> +22 m`: deep canopy, density `0.95`, stature `1.00..1.14`
pub fn forest_ecotone_ramp(s_forest: f32) -> (f32, f32) {
    if s_forest < -14.0 {
        (0.0, 1.0)
    } else if s_forest < -2.0 {
        let t = ((s_forest + 14.0) / 12.0).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        (0.04 + 0.18 * s, 0.52 + 0.20 * s)
    } else if s_forest < 22.0 {
        let t = ((s_forest + 2.0) / 24.0).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        (0.22 + 0.70 * s, 0.72 + 0.26 * s)
    } else {
        let t = ((s_forest - 22.0) / 14.0).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        (0.95, 1.00 + 0.14 * s)
    }
}

/// Coastal fringe stand admission density behind humid beaches (`s_sand in
/// [-32, -3 m]` and `arid < 0.65`), keeping arid deserts at strictly 0.0.
pub fn coastal_fringe_density(s_sand: f32, arid: f32, elev_m: f32) -> f32 {
    if arid >= 0.65 || elev_m <= 1.2 || !(-32.0..=-3.0).contains(&s_sand) {
        return 0.0;
    }
    let band = smooth_ramp(-32.0, -16.0, s_sand) * smooth_ramp(-3.0, -8.0, s_sand);
    let humid = smooth_ramp(0.65, 0.35, arid);
    let elev_gate = smooth_ramp(1.2, 2.5, elev_m) * smooth_ramp(48.0, 18.0, elev_m);
    (0.68 * band * humid * elev_gate).clamp(0.0, 0.75)
}

/// Global natural tree survival factor from climate, aridity, and physical treeline.
pub fn natural_tree_density_factor(env: TreeEnvironment) -> f32 {
    let arid_factor = if env.near_water {
        1.0
    } else {
        smooth_ramp(0.80, 0.54, env.arid)
    };
    let treeline = treeline_elevation_m(env.lat_deg, env.lon_deg);
    let thermal_factor = smooth_ramp(-5.8, -0.8, env.temp_c)
        * smooth_ramp(treeline + 160.0, treeline - 300.0, env.elevation_m);
    (arid_factor * thermal_factor).clamp(0.0, 1.0)
}

fn european_mountain_region(lat: f32, lon: f32) -> bool {
    (43.0..=49.5).contains(&lat) && (4.0..=18.0).contains(&lon)
}

fn is_tropical_oceanic_island(lat: f32, lon: f32) -> bool {
    if lat.abs() >= 24.0 {
        return false;
    }
    let pacific = lon < -112.0 || lon > 148.0;
    let caribbean = (10.0..=24.0).contains(&lat) && (-86.0..=-58.0).contains(&lon);
    let indian_ocean = (-24.0..=8.0).contains(&lat) && (42.0..=95.0).contains(&lon);
    pacific || caribbean || indian_ocean
}

fn woodland_habitat(env: TreeEnvironment) -> f32 {
    sphere_noise(env.lat_deg, env.lon_deg, 160.0, 0x574f_4f44_4c41_4e44) * 0.85
        + sphere_noise(env.lat_deg, env.lon_deg, 640.0, 0x4841_4249_5441_545f) * 0.15
}

/// Broad compiled geographic palette refined by climate and altitude.
pub fn palette_kind(env: TreeEnvironment) -> PaletteKind {
    let lat = env.lat_deg;
    let lon = longitude(env.lon_deg);
    let ecotone_elev = if env.elevation_m > 300.0 {
        env.elevation_m + (woodland_habitat(env) - 0.5) * 260.0
    } else {
        env.elevation_m
    };

    if european_mountain_region(lat, lon) && ecotone_elev >= 650.0 && env.temp_c < 14.0 {
        return if ecotone_elev >= 1_550.0 {
            PaletteKind::EuropeanSubalpine
        } else {
            PaletteKind::EuropeanMontane
        };
    }
    if ecotone_elev > 2_000.0 && env.temp_c < 12.0 && lat.abs() > 22.0 {
        return PaletteKind::Alpine;
    }
    if env.temp_c < 2.5 || lat.abs() > 61.0 {
        return PaletteKind::Boreal;
    }

    let australia = (-45.0..=-10.0).contains(&lat) && (110.0..=155.0).contains(&lon);
    let new_zealand = (-49.0..=-32.0).contains(&lat) && (164.0..=180.0).contains(&lon);
    let africa = (-36.0..=38.0).contains(&lat) && (-20.0..=53.0).contains(&lon);
    let europe = (35.0..=72.0).contains(&lat) && (-12.0..=45.0).contains(&lon);
    let north_america = (15.0..=72.0).contains(&lat) && (-170.0..=-50.0).contains(&lon);
    let south_america = (-56.0..=14.0).contains(&lat) && (-84.0..=-34.0).contains(&lon);
    let east_asia = (20.0..=58.0).contains(&lat) && (100.0..=150.0).contains(&lon);
    let tropical_asia = (-11.0..=25.0).contains(&lat) && (60.0..=150.0).contains(&lon);

    if australia {
        return if env.temp_c > 22.0 && lat > -25.0 && env.arid < 0.48 {
            PaletteKind::AustralianTropical
        } else if env.arid > 0.48 {
            PaletteKind::AustralianDry
        } else {
            PaletteKind::AustralianTemperate
        };
    }
    if new_zealand {
        return PaletteKind::NewZealand;
    }
    if env.arid > 0.70 && env.temp_c > 10.0 {
        return if africa {
            PaletteKind::AfricanSavanna
        } else {
            PaletteKind::AridGlobal
        };
    }
    if env.temp_c > 19.0 && lat.abs() < 30.0 {
        return if south_america {
            PaletteKind::TropicalAmericas
        } else if africa {
            PaletteKind::TropicalAfrica
        } else if tropical_asia || lon > 45.0 {
            PaletteKind::TropicalAsia
        } else {
            PaletteKind::TropicalAmericas
        };
    }
    if europe && env.temp_c > 9.0 && (env.arid > 0.34 || lat < 44.0) {
        return PaletteKind::Mediterranean;
    }
    if europe {
        return PaletteKind::TemperateEurope;
    }
    if north_america {
        return if lon < -105.0 {
            PaletteKind::TemperateNorthAmericaWest
        } else {
            PaletteKind::TemperateNorthAmericaEast
        };
    }
    if east_asia {
        return PaletteKind::TemperateEastAsia;
    }
    PaletteKind::TemperateGlobal
}

fn palette(kind: PaletteKind) -> &'static [WeightedProfile] {
    match kind {
        PaletteKind::Boreal => BOREAL,
        PaletteKind::Alpine => ALPINE,
        PaletteKind::EuropeanMontane => EUROPEAN_MONTANE,
        PaletteKind::EuropeanSubalpine => EUROPEAN_SUBALPINE,
        PaletteKind::TemperateEurope => EUROPE,
        PaletteKind::TemperateNorthAmericaEast => NA_EAST,
        PaletteKind::TemperateNorthAmericaWest => NA_WEST,
        PaletteKind::TemperateEastAsia => EAST_ASIA,
        PaletteKind::TemperateGlobal => TEMPERATE_GLOBAL,
        PaletteKind::Mediterranean => MEDITERRANEAN,
        PaletteKind::TropicalAmericas => TROPICAL_AMERICAS,
        PaletteKind::TropicalAfrica => TROPICAL_AFRICA,
        PaletteKind::TropicalAsia => TROPICAL_ASIA,
        PaletteKind::AfricanSavanna => AFRICAN_SAVANNA,
        PaletteKind::AustralianDry => AUSTRALIAN_DRY,
        PaletteKind::AustralianTropical => AUSTRALIAN_TROPICAL,
        PaletteKind::AustralianTemperate => AUSTRALIAN_TEMPERATE,
        PaletteKind::NewZealand => NEW_ZEALAND_SOUTH,
        PaletteKind::AridGlobal => ARID_GLOBAL,
    }
}

fn choose_weighted(items: &[WeightedProfile], draw: f32) -> TreeProfileId {
    let total: u32 = items.iter().map(|item| item.1 as u32).sum();
    let mut ticket = (draw.clamp(0.0, 0.999_999) * total as f32) as u32;
    for item in items {
        if ticket < item.1 as u32 {
            return item.0;
        }
        ticket -= item.1 as u32;
    }
    items.last().expect("tree palette is non-empty").0
}

/// Curated cherry-blossom destinations whose spring flowering clouds dominate
/// both natural woodland hillsides and managed park groves.
const SAKURA_GROVES: &[(f32, f32, f32)] = &[
    // Mt. Yoshino (Yoshinoyama)
    (34.365, 135.862, 2_800.0),
    // Kyoto Philosopher's Path & Maruyama Park
    (35.015, 135.785, 1_250.0),
    // Kyoto Arashiyama
    (35.013, 135.675, 1_400.0),
    // Hirosaki Castle Park
    (40.608, 140.464, 950.0),
    // Tokyo Meguro River
    (35.644, 139.699, 950.0),
    // Tokyo Ueno Park
    (35.714, 139.774, 850.0),
    // Washington, DC Tidal Basin
    (38.885, -77.039, 1_100.0),
];

fn in_sakura_grove(lat_deg: f32, lon_deg: f32) -> bool {
    let lon = longitude(lon_deg);
    let cos_lat = lat_deg.to_radians().cos().abs().max(0.05);
    SAKURA_GROVES.iter().any(|&(glat, glon, radius_m)| {
        let dn = (lat_deg - glat) * 111_195.0;
        let dlon = (lon - glon + 180.0).rem_euclid(360.0) - 180.0;
        let de = dlon * 111_195.0 * cos_lat;
        de * de + dn * dn <= radius_m * radius_m
    })
}

/// Ecologically authentic multi-species community for natural stands.
fn natural_species_mix(env: TreeEnvironment) -> &'static [WeightedProfile] {
    let lat = env.lat_deg;
    let lon = longitude(env.lon_deg);

    // Tropical & subtropical coastal mangroves (`|lat| < 29°`, `elev < 5 m`,
    // `temp_c > 19°C`, near water/coastal marsh): arched stilt-root RedMangrove.
    if env.near_water
        && lat.abs() < 29.0
        && env.elevation_m < 5.0
        && env.temp_c > 19.0
        && env.arid < 0.72
    {
        return TROPICAL_MANGROVE;
    }

    // Patagonia (Torres del Paine / Fitz Roy): stunted Nothofagus beech ONLY, zero NorwaySpruce.
    if lat < -38.0 && (-76.0..=-66.0).contains(&lon) {
        return PATAGONIA_BEECH;
    }

    // Andean Cloud Forest (Machu Picchu): compact TropicalBroadleaf + RainforestUnderstory.
    if lat.abs() < 20.0 && (-82.0..=-65.0).contains(&lon) && env.elevation_m > 1200.0 {
        return ANDEAN_CLOUD;
    }

    // Tropical Oceanic Islands (Bora Bora, Pacific/Indian/Caribbean).
    if is_tropical_oceanic_island(lat, lon) && env.temp_c > 16.0 && env.arid < 0.55 {
        if env.elevation_m < 40.0 {
            return TROPICAL_ISLAND_COAST;
        } else if env.elevation_m < 380.0 {
            return TROPICAL_ISLAND_MID;
        } else {
            return ANDEAN_CLOUD;
        }
    }

    // New Zealand South Island temperate rainforest (Milford Sound): dark mossy evergreen mix.
    if (-49.0..=-40.0).contains(&lat) && (165.0..=175.0).contains(&lon) {
        return NEW_ZEALAND_SOUTH;
    }
    if (-40.0..=-32.0).contains(&lat) && (170.0..=180.0).contains(&lon) {
        return NEW_ZEALAND_NORTH;
    }

    // Semi-arid SW US plateaus (Grand Canyon rim): stunted Olive/Mesquite/ScotsPine.
    if (31.0..=40.0).contains(&lat)
        && (-117.0..=-104.0).contains(&lon)
        && (0.45..=0.78).contains(&env.arid)
        && env.elevation_m > 1200.0
    {
        return SW_US_RIM;
    }

    // Alpine & Central European mountains (Hallstatt, Black Forest).
    if european_mountain_region(lat, lon) && env.elevation_m >= 350.0 {
        if env.elevation_m < 950.0 {
            return EUROPEAN_VALLEY_MIXED;
        } else if env.elevation_m < 1550.0 {
            return EUROPEAN_MONTANE;
        } else {
            return EUROPEAN_SUBALPINE;
        }
    }

    // Subtropical China karst (Guilin).
    if (19.0..=30.0).contains(&lat) && (100.0..=123.0).contains(&lon) && env.arid < 0.48 {
        return if env.elevation_m > 320.0 {
            SUBTROPICAL_CHINA_RIDGE
        } else {
            SUBTROPICAL_CHINA
        };
    }

    // Rockies (Banff, Montana, Colorado): boreal-montane spruce/fir/pine + valley aspen.
    if (36.0..=60.0).contains(&lat) && (-120.0..=-103.0).contains(&lon) && env.elevation_m > 950.0 {
        return if env.elevation_m < 1350.0 {
            BOREAL_NA
        } else {
            ALPINE_NA_WEST
        };
    }

    // Western NA Sierra/PNW (Yosemite, Cascades, Coast Redwoods).
    if (32.0..=56.0).contains(&lat) && (-130.0..=-114.0).contains(&lon) {
        if (36.0..=42.5).contains(&lat)
            && (-125.0..=-122.5).contains(&lon)
            && env.elevation_m < 750.0
        {
            return NA_WEST_REDWOOD;
        }
        return NA_WEST;
    }

    match palette_kind(env) {
        PaletteKind::Boreal => {
            if (-170.0..=-50.0).contains(&lon) {
                BOREAL_NA
            } else if lon > 65.0 {
                BOREAL_SIBERIA
            } else {
                BOREAL_EUR
            }
        }
        PaletteKind::Alpine => {
            if lon < -50.0 {
                ALPINE_NA_WEST
            } else {
                ALPINE
            }
        }
        PaletteKind::EuropeanMontane => EUROPEAN_MONTANE,
        PaletteKind::EuropeanSubalpine => EUROPEAN_SUBALPINE,
        PaletteKind::TemperateEurope => EUROPE,
        PaletteKind::TemperateNorthAmericaEast => NA_EAST,
        PaletteKind::TemperateNorthAmericaWest => NA_WEST,
        PaletteKind::TemperateEastAsia => EAST_ASIA,
        PaletteKind::Mediterranean => {
            if lon < 0.0 {
                MEDITERRANEAN_IBERIA
            } else {
                MEDITERRANEAN
            }
        }
        PaletteKind::TropicalAmericas => {
            if env.arid > 0.42 {
                ARID_GLOBAL
            } else {
                TROPICAL_AMERICAS
            }
        }
        PaletteKind::TropicalAfrica => {
            if env.arid > 0.42 {
                AFRICAN_SAVANNA
            } else {
                TROPICAL_AFRICA
            }
        }
        PaletteKind::TropicalAsia => {
            if env.arid > 0.42 {
                ARID_GLOBAL
            } else {
                TROPICAL_ASIA
            }
        }
        PaletteKind::AfricanSavanna => AFRICAN_SAVANNA,
        PaletteKind::AustralianDry => {
            if env.near_water {
                AUSTRALIAN_RIPARIAN
            } else {
                AUSTRALIAN_DRY
            }
        }
        PaletteKind::AustralianTropical => {
            if env.near_water {
                AUSTRALIAN_RIPARIAN
            } else {
                AUSTRALIAN_TROPICAL
            }
        }
        PaletteKind::AustralianTemperate => {
            if env.near_water {
                AUSTRALIAN_RIPARIAN
            } else {
                AUSTRALIAN_TEMPERATE
            }
        }
        PaletteKind::NewZealand => NEW_ZEALAND_SOUTH,
        PaletteKind::AridGlobal => ARID_GLOBAL,
        PaletteKind::TemperateGlobal => TEMPERATE_GLOBAL,
    }
}

const MANAGED_GROVE_SHARE: f32 = 0.84;
const MANAGED_PALETTE_SHARE: f32 = 0.58;

/// Selects wetland & marsh-margin tree profiles: arched stilt-root
/// `RedMangrove` in tropical/subtropical coastal wetlands (`|lat| < 29°`,
/// `elev < 5 m`, `temp_c > 19.0`) and `WeepingWillow` / narrow-crowned swamp
/// trees along temperate and subtropical inland wetlands.
pub fn select_wetland_profile(
    env: TreeEnvironment,
    candidate_seed: u64,
    stand_seed: u64,
) -> TreeProfileId {
    let items = if env.lat_deg.abs() < 29.0
        && env.elevation_m < 5.0
        && env.temp_c > 19.0
        && env.arid < 0.72
    {
        TROPICAL_MANGROVE
    } else if env.temp_c > 17.0 && env.lat_deg.abs() < 35.0 {
        SUBTROPICAL_SWAMP
    } else {
        TEMPERATE_WETLAND
    };
    let stand_raw = stand_species_noise(env.lat_deg, env.lon_deg);
    let stand_draw = ((stand_raw - 0.5) * 1.65 + 0.5).clamp(0.0, 0.999_999);
    let draw = if unit(candidate_seed ^ 0x5745_544c_414e_4431) < 0.70 {
        stand_draw
    } else {
        unit(stand_seed ^ candidate_seed ^ 0x5745_544c_414e_4432)
    };
    choose_weighted(items, draw)
}

/// Select a stable visual profile. Natural forests use continuous 120 m
/// stand-species noise blended with per-tree variation over regional
/// multi-species communities; managed groves use local stand seeds and
/// ornamental/urban palettes.
pub fn select_profile(
    env: TreeEnvironment,
    managed: bool,
    candidate_seed: u64,
    stand_seed: u64,
) -> TreeProfileId {
    if env.elevation_m < 1_100.0 && in_sakura_grove(env.lat_deg, env.lon_deg) {
        let stand_raw = stand_species_noise(env.lat_deg, env.lon_deg);
        let draw = if unit(candidate_seed ^ 0x5341_4b55_5241_3031) < 0.72 {
            unit(candidate_seed ^ 0x5341_4b55_5241_3032)
        } else {
            ((stand_raw - 0.5) * 1.65 + 0.5).clamp(0.0, 0.999_999)
        };
        return choose_weighted(SAKURA_GROVE, draw);
    }

    if !managed {
        let mix = natural_species_mix(env);
        let stand_raw = stand_species_noise(env.lat_deg, env.lon_deg);
        // Stretch central value-noise distribution toward uniform [0, 1] so
        // every species in the community receives its intended stand share.
        let stand_draw = ((stand_raw - 0.5) * 1.65 + 0.5).clamp(0.0, 0.999_999);
        let tree_mix = unit(candidate_seed ^ 0x5350_4543_4945_5332);
        let draw = if tree_mix < 0.72 {
            stand_draw
        } else {
            unit(candidate_seed ^ 0x5350_4543_4945_5333)
        };
        return choose_weighted(mix, draw);
    }

    let base = palette(palette_kind(env));
    let managed_palette = if env.temp_c < 13.0 {
        MANAGED_COOL
    } else {
        MANAGED_WARM
    };
    let shared = unit(candidate_seed ^ 0x5354_414e_444d_4958) < MANAGED_GROVE_SHARE;
    let selection_seed = if shared { stand_seed } else { candidate_seed };
    let items = if unit(selection_seed ^ 0x004d_414e_4147_4544) < MANAGED_PALETTE_SHARE {
        managed_palette
    } else {
        base
    };
    let draw = if shared {
        unit(stand_seed ^ 0x5354_414e_4450_524f)
    } else {
        unit(candidate_seed ^ 0x5452_4545_5052_4f46)
    };
    choose_weighted(items, draw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn env(lat: f32, lon: f32, temp: f32, arid: f32) -> TreeEnvironment {
        TreeEnvironment {
            lat_deg: lat,
            lon_deg: lon,
            temp_c: temp,
            arid,
            elevation_m: 20.0,
            near_water: false,
        }
    }

    #[test]
    fn profile_table_is_complete_and_index_aligned() {
        assert_eq!(TREE_PROFILES.len(), TREE_PROFILE_COUNT);
        let mut names = HashSet::new();
        for (index, profile) in TREE_PROFILES.iter().enumerate() {
            assert_eq!(profile.id as usize, index);
            assert!(names.insert(profile.name), "duplicate {}", profile.name);
            assert!(profile.height_m[0] > 0.0 && profile.height_m[1] >= profile.height_m[0]);
            assert!(
                profile.radius_ratio[0] > 0.0 && profile.radius_ratio[1] >= profile.radius_ratio[0]
            );
            let p = foliage_palette(profile.id);
            assert!(p.silhouette_group <= 4);
            assert!(p.autumn_prob >= 0.0 && p.autumn_prob <= 0.98);
            for ch in p.col_a.into_iter().chain(p.col_b).chain(p.bark) {
                assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
            }
            // No hyper-saturated neon greens (`G/R > 2.8`).
            assert!(
                p.col_b[1] / p.col_b[0].max(1e-4) <= 2.2,
                "{}: col_b G/R too saturated",
                profile.name
            );
        }
        assert_eq!(tree_profile(Cedar).grammar, CrownGrammar::Cone);
        assert_eq!(tree_profile(ScotsPine).grammar, CrownGrammar::Pine);
    }

    #[test]
    fn every_profile_has_explicit_round_tripping_foliage_traits() {
        let mut semantic_materials = HashSet::new();
        for profile in TREE_PROFILES {
            assert_eq!(profile.foliage, profile.id.foliage_traits());
            let material = crate::material::foliage(profile.foliage);
            assert!(crate::material::is_foliage(material));
            assert_eq!(
                crate::material::foliage_traits(material),
                Some(profile.foliage)
            );
            semantic_materials.insert(material);
        }
        assert!(semantic_materials.len() > 12);
        assert_eq!(
            EuropeanLarch.foliage_traits().season,
            FoliageSeasonClass::DeciduousConifer
        );
        assert_eq!(
            NorwaySpruce.foliage_traits().season,
            FoliageSeasonClass::EvergreenNeedle
        );
        assert_eq!(
            CoconutPalm.foliage_traits().motion,
            FoliageMotionClass::Frond
        );
    }

    #[test]
    fn global_catalog_preserves_all_profiles() {
        let palettes = [
            BOREAL,
            BOREAL_NA,
            BOREAL_EUR,
            BOREAL_SIBERIA,
            ALPINE,
            ALPINE_NA_WEST,
            EUROPEAN_VALLEY_MIXED,
            EUROPEAN_MONTANE,
            EUROPEAN_SUBALPINE,
            EUROPE,
            NA_EAST,
            NA_WEST,
            NA_WEST_REDWOOD,
            SW_US_RIM,
            EAST_ASIA,
            SUBTROPICAL_CHINA,
            SUBTROPICAL_CHINA_RIDGE,
            TEMPERATE_GLOBAL,
            MEDITERRANEAN,
            MEDITERRANEAN_IBERIA,
            TROPICAL_AMERICAS,
            ANDEAN_CLOUD,
            TROPICAL_ISLAND_COAST,
            TROPICAL_ISLAND_MID,
            TROPICAL_MANGROVE,
            SUBTROPICAL_SWAMP,
            TEMPERATE_WETLAND,
            SAKURA_GROVE,
            TROPICAL_AFRICA,
            TROPICAL_ASIA,
            AFRICAN_SAVANNA,
            AUSTRALIAN_DRY,
            AUSTRALIAN_TROPICAL,
            AUSTRALIAN_TEMPERATE,
            AUSTRALIAN_RIPARIAN,
            NEW_ZEALAND_SOUTH,
            NEW_ZEALAND_NORTH,
            PATAGONIA_BEECH,
            ARID_GLOBAL,
            MANAGED_COOL,
            MANAGED_WARM,
        ];
        let reachable: HashSet<_> = palettes
            .into_iter()
            .flat_map(|items| items.iter().map(|item| item.0))
            .collect();
        assert_eq!(reachable.len(), TREE_PROFILE_COUNT);
    }

    #[test]
    fn global_forest_cover_enforces_desert_treeline_and_cliff_gates() {
        // Hyper-arid Sahara (Erg Chebbi): zero trees unless oasis.
        assert_eq!(
            forest_cover(31.15, -3.98, 720.0, 22.0, 0.88, 0.05, false, false, false),
            0.0
        );
        assert_eq!(
            forest_cover(31.15, -3.98, 720.0, 22.0, 0.88, 0.05, false, true, false),
            0.0
        );
        assert!(forest_cover(31.15, -3.98, 720.0, 22.0, 0.88, 0.05, true, true, false) > 0.7);

        // Mapped alpine/fjord/karst forests hold steep slopes up to 55 deg (slope_tan = 1.45),
        // while near-vertical rock walls shed trees.
        assert!(forest_cover(47.56, 13.65, 650.0, 9.0, 0.12, 0.85, false, true, false) > 0.9);
        assert!(forest_cover(47.56, 13.65, 650.0, 9.0, 0.12, 1.45, false, true, false) > 0.5);
        assert_eq!(
            forest_cover(47.56, 13.65, 650.0, 9.0, 0.12, 1.85, false, true, false),
            0.0
        );
        // Unmapped arid canyon rims stay clean on moderate cliffs.
        assert_eq!(
            forest_cover(
                36.10, -112.11, 1800.0, 14.0, 0.74, 0.60, false, false, false
            ),
            0.0
        );

        // Banff (51.4 N) at Lake Louise (1750..2150 m, cold boreal/Rockies air down to -6.5 C)
        // stays densely forested; extreme permanent icecaps (< -8.5 C) cut off.
        assert!(forest_cover(51.42, -116.21, 1750.0, 0.5, 0.15, 0.25, false, true, false) > 0.95);
        assert!(forest_cover(51.42, -116.21, 1950.0, -6.5, 0.15, 0.45, false, true, false) > 0.9);
        assert_eq!(
            forest_cover(51.42, -116.21, 1950.0, -9.0, 0.15, 0.25, false, true, false),
            0.0
        );

        // Alpine treeline: Swiss Alps lush at 1200 m, zero on Matterhorn snowfields >= 3350 m.
        assert!(forest_cover(46.5, 8.0, 1200.0, 8.0, 0.12, 0.20, false, true, false) > 0.7);
        assert_eq!(
            forest_cover(46.0, 7.66, 3350.0, -2.5, 0.12, 0.20, false, true, false),
            0.0
        );

        // Patagonia: zero trees above 1200 m.
        assert_eq!(
            forest_cover(-50.94, -73.0, 1300.0, 4.0, 0.20, 0.15, false, true, false),
            0.0
        );
    }

    #[test]
    fn regional_biomes_select_ecologically_authentic_species() {
        // Kyoto: Cryptomeria Cedar + SugarMaple + EuropeanBeech + ScotsPine.
        let kyoto = env(35.01, 135.77, 14.0, 0.18);
        let kyoto_set: HashSet<_> = (0..256)
            .map(|s| select_profile(kyoto, false, s, 1))
            .collect();
        assert!(kyoto_set.contains(&Cedar));
        assert!(kyoto_set.contains(&SugarMaple));

        // Bora Bora coast: CoconutPalm + TropicalFig.
        let bora = TreeEnvironment {
            lat_deg: -16.50,
            lon_deg: -151.74,
            temp_c: 26.0,
            arid: 0.15,
            elevation_m: 12.0,
            near_water: true,
        };
        let bora_set: HashSet<_> = (0..256)
            .map(|s| select_profile(bora, false, s, 1))
            .collect();
        assert!(bora_set.contains(&CoconutPalm));
        assert!(
            bora_set
                .iter()
                .all(|p| matches!(p, CoconutPalm | TropicalFig))
        );

        // Milford Sound (NZ South Island): dark mossy HolmOak/EuropeanBeech/SilverFir/Cedar.
        let milford = env(-44.67, 167.92, 10.0, 0.08);
        let milford_set: HashSet<_> = (0..256)
            .map(|s| select_profile(milford, false, s, 1))
            .collect();
        assert!(
            milford_set
                .iter()
                .all(|p| matches!(p, HolmOak | EuropeanBeech | SilverFir | Cedar))
        );

        // Patagonia: Nothofagus beech ONLY, never NorwaySpruce.
        let patagonia = TreeEnvironment {
            lat_deg: -50.94,
            lon_deg: -73.0,
            temp_c: 7.0,
            arid: 0.22,
            elevation_m: 350.0,
            near_water: false,
        };
        for s in 0..128 {
            assert_eq!(select_profile(patagonia, false, s, 1), EuropeanBeech);
        }

        // Machu Picchu (Andean cloud forest): compact broadleaf/understory, no giant emergents.
        let machu = TreeEnvironment {
            lat_deg: -13.16,
            lon_deg: -72.54,
            temp_c: 15.0,
            arid: 0.18,
            elevation_m: 2430.0,
            near_water: false,
        };
        for s in 0..128 {
            let p = select_profile(machu, false, s, 1);
            assert!(matches!(p, TropicalBroadleaf | RainforestUnderstory));
        }

        // Australian riparian: RiverRedGum + Paperbark.
        let mut sydney = env(-33.86, 151.21, 18.0, 0.20);
        sydney.near_water = true;
        let aus_set: HashSet<_> = (0..256)
            .map(|s| select_profile(sydney, false, s, 11))
            .collect();
        assert!(aus_set.contains(&RiverRedGum));
        assert!(aus_set.contains(&Paperbark));
        assert!(aus_set.iter().all(|p| matches!(p, RiverRedGum | Paperbark)));

        // Tropical coastal wetland margin: arched stilt-root RedMangrove dominates
        // across a shoreline transect (120 m stand noise + per-tree mix).
        let mangrove_count = (0..128u64)
            .filter(|&s| {
                let e = TreeEnvironment {
                    lat_deg: 25.35 + (s as f32) * 0.0004,
                    lon_deg: -80.90 + (s as f32) * 0.0003,
                    temp_c: 24.5,
                    arid: 0.20,
                    elevation_m: 1.5,
                    near_water: true,
                };
                select_profile(e, false, s, 7) == RedMangrove
            })
            .count();
        assert!(
            mangrove_count > 64,
            "tropical coastal wetland must select RedMangrove, got {mangrove_count}/128"
        );
        let wetland_mangrove = (0..128u64)
            .filter(|&s| {
                let e = TreeEnvironment {
                    lat_deg: 25.35 + (s as f32) * 0.0004,
                    lon_deg: -80.90 + (s as f32) * 0.0003,
                    temp_c: 24.5,
                    arid: 0.20,
                    elevation_m: 1.5,
                    near_water: true,
                };
                select_wetland_profile(e, s, 7) == RedMangrove
            })
            .count();
        assert!(wetland_mangrove > 64);

        // Temperate inland wetland: WeepingWillow & narrow-crowned swamp trees.
        let camargue = TreeEnvironment {
            lat_deg: 43.52,
            lon_deg: 4.55,
            temp_c: 15.0,
            arid: 0.35,
            elevation_m: 2.0,
            near_water: true,
        };
        let swamp_set: HashSet<_> = (0..128)
            .map(|s| select_wetland_profile(camargue, s, 3))
            .collect();
        assert!(swamp_set.contains(&WeepingWillow));

        // Curated Sakura groves: Mt. Yoshino & DC Tidal Basin erupt in FloweringOrnamental.
        for (name, lat, lon, managed) in [
            ("Mt. Yoshino", 34.365, 135.862, false),
            ("Kyoto Maruyama", 35.015, 135.785, true),
            ("Arashiyama", 35.013, 135.675, false),
            ("Hirosaki Castle", 40.608, 140.464, true),
            ("Meguro River", 35.644, 139.699, true),
            ("Ueno Park", 35.714, 139.774, true),
            ("DC Tidal Basin", 38.885, -77.039, true),
        ] {
            let e = TreeEnvironment {
                lat_deg: lat,
                lon_deg: lon,
                temp_c: 14.0,
                arid: 0.18,
                elevation_m: 45.0,
                near_water: false,
            };
            let sakura_count = (0..128)
                .filter(|&s| select_profile(e, managed, s, 1) == FloweringOrnamental)
                .count();
            assert!(
                sakura_count >= 70,
                "{name} must strongly weight FloweringOrnamental, got {sakura_count}/128"
            );
        }
    }

    #[test]
    fn sphere_noise_is_seamless_across_antimeridian() {
        for lat in [-45.0, 0.0, 46.5, 65.0] {
            let west = sphere_noise(lat, -180.0, 28_959.0, 0x5354_414e_444d_4143);
            let east = sphere_noise(lat, 180.0, 28_959.0, 0x5354_414e_444d_4143);
            assert!((west - east).abs() < 1e-6);
        }
    }

    #[test]
    fn forest_ecotone_ramp_and_coastal_fringe_are_monotonic_and_desert_safe() {
        assert_eq!(forest_ecotone_ramp(-20.0), (0.0, 1.0));
        let (d_pioneer, h_pioneer) = forest_ecotone_ramp(-8.0);
        let (d_mantle, h_mantle) = forest_ecotone_ramp(10.0);
        let (d_deep, h_deep) = forest_ecotone_ramp(30.0);
        assert!((0.04..=0.22).contains(&d_pioneer) && (0.52..=0.72).contains(&h_pioneer));
        assert!(d_mantle > d_pioneer && h_mantle > h_pioneer);
        assert!((d_deep - 0.95).abs() < 1e-4 && h_deep > 1.0);

        // Humid tropical coast (Moorea/Bora Bora) admits coastal palm fringe;
        // Sahara desert (`arid = 0.88`) stays strictly 0.0.
        assert!(coastal_fringe_density(-15.0, 0.18, 4.0) > 0.35);
        assert_eq!(coastal_fringe_density(-15.0, 0.88, 4.0), 0.0);
        assert_eq!(coastal_fringe_density(2.0, 0.18, 4.0), 0.0);
    }

    #[test]
    fn inferred_hillside_forest_cover_forested_on_humid_slopes_and_zero_on_flats_deserts_treeline()
    {
        // Kanazawa & Queenstown humid slopes produce clumped forest stands across a hillside transect.
        for (name, lat0, lon0, elev, temp, arid, precip, humid) in [
            (
                "Kanazawa", 36.56_f32, 136.66_f32, 240.0, 14.0, 0.14, 6.2, 0.76,
            ),
            ("Queenstown", -45.03, 168.66, 520.0, 9.5, 0.18, 3.2, 0.72),
            ("Innsbruck", 47.27, 11.40, 950.0, 7.5, 0.16, 2.8, 0.70),
        ] {
            let mut max_cover = 0.0_f32;
            for step in 0..40 {
                let c = inferred_hillside_forest_cover(
                    lat0 + step as f32 * 0.0008,
                    lon0 + step as f32 * 0.0005,
                    elev,
                    temp,
                    arid,
                    precip,
                    humid,
                    0.28,
                );
                max_cover = max_cover.max(c);
            }
            assert!(
                max_cover > 0.45,
                "{name} humid unmapped hillside should form clumped woodland canopy, max={max_cover}"
            );
            // Flat valley floor (< 0.09) and steep rock cliff (> 0.72) stay strictly 0.0.
            assert_eq!(
                inferred_hillside_forest_cover(lat0, lon0, elev, temp, arid, precip, humid, 0.04),
                0.0
            );
            assert_eq!(
                inferred_hillside_forest_cover(lat0, lon0, elev, temp, arid, precip, humid, 0.82),
                0.0
            );
        }

        // Arid desert/canyon & above-treeline alpine peak stay strictly 0.0.
        assert_eq!(
            inferred_hillside_forest_cover(37.59, -112.19, 2200.0, 10.0, 0.68, 0.9, 0.42, 0.30),
            0.0
        );
        assert_eq!(
            inferred_hillside_forest_cover(46.0, 7.66, 3400.0, -2.5, 0.15, 3.5, 0.75, 0.30),
            0.0
        );

        // Coastal WorldClim ocean-mask precip dropout (`precip < 0.05 && humid >= 0.62`,
        // e.g. coastal Kanazawa) recovers continuous hillside forest cover while arid
        // dry-land desert with low humidity stays strictly 0.0.
        let dropout_cover =
            inferred_hillside_forest_cover(36.56, 136.66, 240.0, 14.0, 0.86, 0.03, 0.64, 0.28);
        assert!(
            dropout_cover > 0.45,
            "coastal precip-dropout humid hillside should stay forested, got {dropout_cover}"
        );
        assert_eq!(
            inferred_hillside_forest_cover(31.15, -3.98, 720.0, 22.0, 0.88, 0.02, 0.28, 0.28),
            0.0
        );
    }

    #[test]
    fn inferred_shrub_chaparral_cover_clumps_on_bluffs_moors_krummholz_and_gates_extremes() {
        // Big Sur coastal chaparral, Mediterranean bluffs, UK moors, and
        // Dolomites subalpine krummholz above treeline form clumped mats with
        // open grassy gaps (not uniform polka-dot grids).
        for (name, lat0, lon0, elev, temp, arid, precip, humid, slope) in [
            (
                "Big Sur chaparral",
                36.37_f32,
                -121.90_f32,
                180.0,
                14.5,
                0.54,
                1.0,
                0.74,
                0.34,
            ),
            (
                "Mediterranean bluff",
                40.63,
                14.60,
                220.0,
                16.5,
                0.48,
                1.4,
                0.66,
                0.36,
            ),
            (
                "Scottish moor",
                56.65,
                -5.00,
                420.0,
                7.0,
                0.14,
                4.2,
                0.80,
                0.24,
            ),
            (
                "Dolomites krummholz",
                46.55,
                12.14,
                3020.0,
                -1.2,
                0.18,
                3.1,
                0.74,
                0.32,
            ),
        ] {
            let mut max_cover = 0.0_f32;
            let mut zero_count = 0usize;
            for step in 0..48 {
                let c = inferred_shrub_chaparral_cover(
                    lat0 + step as f32 * 0.0007,
                    lon0 + step as f32 * 0.0005,
                    elev,
                    temp,
                    arid,
                    precip,
                    humid,
                    slope,
                );
                max_cover = max_cover.max(c);
                if c == 0.0 {
                    zero_count += 1;
                }
            }
            assert!(
                max_cover > 0.35,
                "{name} should form clumped 3D shrub mats, max={max_cover}"
            );
            assert!(
                zero_count > 4,
                "{name} should preserve open glades between shrub mats, zeros={zero_count}"
            );

            // Flat ground (< 0.06) and sheer cliffs (> 0.85) stay strictly 0.0.
            assert_eq!(
                inferred_shrub_chaparral_cover(lat0, lon0, elev, temp, arid, precip, humid, 0.03),
                0.0
            );
            assert_eq!(
                inferred_shrub_chaparral_cover(lat0, lon0, elev, temp, arid, precip, humid, 0.90),
                0.0
            );
        }

        // Hyper-arid Sahara desert, arctic/nival ice (< -5 C), and peaks > treeline + 350 m stay 0.0.
        assert_eq!(
            inferred_shrub_chaparral_cover(31.15, -3.98, 720.0, 22.0, 0.88, 0.02, 0.28, 0.30),
            0.0
        );
        assert_eq!(
            inferred_shrub_chaparral_cover(46.0, 7.66, 2600.0, -5.5, 0.15, 3.5, 0.75, 0.30),
            0.0
        );
        let treeline = treeline_elevation_m(46.0, 7.66);
        assert_eq!(
            inferred_shrub_chaparral_cover(
                46.0,
                7.66,
                treeline + 360.0,
                -1.0,
                0.15,
                3.5,
                0.75,
                0.30
            ),
            0.0
        );

        // Selected shrub profiles stay compact (2.2..=5.5 m) across climates.
        for e in [
            TreeEnvironment {
                lat_deg: 36.37,
                lon_deg: -121.90,
                temp_c: 14.5,
                arid: 0.54,
                elevation_m: 180.0,
                near_water: false,
            },
            TreeEnvironment {
                lat_deg: 46.55,
                lon_deg: 12.14,
                temp_c: -1.0,
                arid: 0.18,
                elevation_m: 3020.0,
                near_water: false,
            },
        ] {
            for seed in 0..64u64 {
                let p = select_shrub_profile(e, seed, seed ^ 17);
                let h = shrub_height_m(p, e, 0.32, seed);
                assert!(
                    (2.2..=5.5).contains(&h),
                    "shrub height must stay compact 2.2..=5.5 m, got {h} for {p:?}"
                );
            }
        }
    }
}

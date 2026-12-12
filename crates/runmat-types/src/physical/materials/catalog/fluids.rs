//! Fluids: liquid coolants whose properties change with temperature, tabulated against it.
//!
//! Every value is copied from the SI tables of one manufacturer's engineering guide for an
//! inhibited ethylene glycol heat transfer fluid (95.4 % by weight ethylene glycol plus corrosion
//! inhibitors): Tables 11 (density), 15 (viscosity), 19 (thermal conductivity) and 23 (specific
//! heat) of Form No. 180-01190-0208, February 2008 ([`citations`](super::super::citations)).
//! Concentrations are volume percent ethylene glycol, as the tables give them; the 0 % column is
//! water. The rows here run from -35 C to 100 C (the tables continue to 120 C) and the columns
//! from 0 % to 60 % (the tables continue to 90 %).
//!
//! A blank cell is one the guide leaves blank because the solution is frozen at that temperature.
//! Two cells are blank for another reason: the guide prints the 40 % specific heat at 20 C and at
//! 50 C with an unreadable last digit ("3.46:" and "3.56:"), so the library doesn't hold them and
//! interpolates across them from 15 C to 25 C and from 45 C to 55 C.
use super::super::citations as c;
use super::super::fluid::{Fluid, FluidColumn, FluidTables, PropertyTable, FLUID_ROWS};

/// The rows' temperatures, C.
pub const TEMPERATURES_C: [f64; FLUID_ROWS] = [
    -35.0, -30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0,
    40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0,
];

const N: Option<f64> = None;
const fn v(value: f64) -> Option<f64> {
    Some(value)
}

// Columns: 0 %, 10 %, 20 %, 30 %, 40 %, 50 %, 60 % by volume ethylene glycol.
const DENSITY_KG_M3: PropertyTable = [
    /*  -35 C */ [N, N, N, N, N, N, v(1105.8)],
    /*  -30 C */ [N, N, N, N, N, v(1090.3), v(1104.8)],
    /*  -25 C */ [N, N, N, N, v(1074.2), v(1089.2), v(1103.6)],
    /*  -20 C */ [N, N, N, N, v(1073.2), v(1088.1), v(1102.3)],
    /*  -15 C */ [N, N, N, v(1056.6), v(1072.1), v(1086.8), v(1100.9)],
    /*  -10 C */ [N, N, N, v(1055.5), v(1070.8), v(1085.4), v(1099.3)],
    /*   -5 C */ [N, N, v(1038.0), v(1054.3), v(1069.5), v(1083.9), v(1097.7)],
    /*    0 C */
    [
        N,
        v(1019.9),
        v(1036.8),
        v(1053.0),
        v(1068.0),
        v(1082.3),
        v(1095.9),
    ],
    /*    5 C */
    [
        v(1006.7),
        v(1018.7),
        v(1035.5),
        v(1051.5),
        v(1066.4),
        v(1080.5),
        v(1094.0),
    ],
    /*   10 C */
    [
        v(1004.3),
        v(1017.4),
        v(1034.1),
        v(1049.9),
        v(1064.7),
        v(1078.7),
        v(1091.9),
    ],
    /*   15 C */
    [
        v(1001.9),
        v(1016.0),
        v(1032.5),
        v(1048.2),
        v(1062.8),
        v(1076.7),
        v(1089.8),
    ],
    /*   20 C */
    [
        v(999.4),
        v(1014.5),
        v(1030.9),
        v(1046.4),
        v(1060.9),
        v(1074.5),
        v(1087.5),
    ],
    /*   25 C */
    [
        v(996.9),
        v(1012.8),
        v(1029.1),
        v(1044.5),
        v(1058.8),
        v(1072.3),
        v(1085.1),
    ],
    /*   30 C */
    [
        v(994.3),
        v(1011.0),
        v(1027.2),
        v(1042.4),
        v(1056.6),
        v(1069.9),
        v(1082.6),
    ],
    /*   35 C */
    [
        v(991.7),
        v(1009.2),
        v(1025.1),
        v(1040.2),
        v(1054.2),
        v(1067.5),
        v(1079.9),
    ],
    /*   40 C */
    [
        v(989.0),
        v(1007.1),
        v(1023.0),
        v(1037.9),
        v(1051.8),
        v(1064.9),
        v(1077.2),
    ],
    /*   45 C */
    [
        v(986.3),
        v(1005.0),
        v(1020.7),
        v(1035.5),
        v(1049.2),
        v(1062.1),
        v(1074.3),
    ],
    /*   50 C */
    [
        v(983.5),
        v(1002.7),
        v(1018.3),
        v(1033.0),
        v(1046.5),
        v(1059.3),
        v(1071.3),
    ],
    /*   55 C */
    [
        v(980.7),
        v(1000.3),
        v(1015.8),
        v(1030.3),
        v(1043.7),
        v(1056.3),
        v(1068.1),
    ],
    /*   60 C */
    [
        v(977.8),
        v(997.8),
        v(1013.1),
        v(1027.5),
        v(1040.8),
        v(1053.2),
        v(1064.9),
    ],
    /*   65 C */
    [
        v(974.9),
        v(995.2),
        v(1010.4),
        v(1024.6),
        v(1037.7),
        v(1050.0),
        v(1061.5),
    ],
    /*   70 C */
    [
        v(971.9),
        v(992.5),
        v(1007.5),
        v(1021.6),
        v(1034.5),
        v(1046.7),
        v(1058.0),
    ],
    /*   75 C */
    [
        v(968.8),
        v(989.6),
        v(1004.5),
        v(1018.4),
        v(1031.2),
        v(1043.2),
        v(1054.4),
    ],
    /*   80 C */
    [
        v(965.7),
        v(986.6),
        v(1001.3),
        v(1015.1),
        v(1027.8),
        v(1039.6),
        v(1050.7),
    ],
    /*   85 C */
    [
        v(962.6),
        v(983.5),
        v(998.1),
        v(1011.7),
        v(1024.3),
        v(1035.9),
        v(1046.8),
    ],
    /*   90 C */
    [
        v(959.3),
        v(980.3),
        v(994.7),
        v(1008.2),
        v(1020.6),
        v(1032.1),
        v(1042.8),
    ],
    /*   95 C */
    [
        v(956.0),
        v(976.9),
        v(991.2),
        v(1004.6),
        v(1016.8),
        v(1028.2),
        v(1038.7),
    ],
    /*  100 C */
    [
        v(952.6),
        v(973.4),
        v(987.6),
        v(1000.8),
        v(1012.9),
        v(1024.1),
        v(1034.5),
    ],
];
const VISCOSITY_MPA_S: PropertyTable = [
    /*  -35 C */ [N, N, N, N, N, N, v(93.44)],
    /*  -30 C */ [N, N, N, N, N, v(43.98), v(65.25)],
    /*  -25 C */ [N, N, N, N, v(22.01), v(30.50), v(46.75)],
    /*  -20 C */ [N, N, N, N, v(15.75), v(22.07), v(34.28)],
    /*  -15 C */ [N, N, N, v(7.77), v(11.74), v(16.53), v(25.69)],
    /*  -10 C */ [N, N, N, v(6.19), v(9.06), v(12.74), v(19.62)],
    /*   -5 C */ [N, N, v(3.65), v(5.03), v(7.18), v(10.05), v(15.25)],
    /*    0 C */ [N, v(2.08), v(3.02), v(4.15), v(5.83), v(8.09), v(12.05)],
    /*    5 C */
    [
        v(1.51),
        v(1.79),
        v(2.54),
        v(3.48),
        v(4.82),
        v(6.63),
        v(9.66),
    ],
    /*   10 C */
    [
        v(1.30),
        v(1.56),
        v(2.18),
        v(2.95),
        v(4.04),
        v(5.50),
        v(7.85),
    ],
    /*   15 C */
    [
        v(1.14),
        v(1.37),
        v(1.89),
        v(2.53),
        v(3.44),
        v(4.63),
        v(6.46),
    ],
    /*   20 C */
    [
        v(1.00),
        v(1.21),
        v(1.65),
        v(2.20),
        v(2.96),
        v(3.94),
        v(5.38),
    ],
    /*   25 C */
    [
        v(0.89),
        v(1.08),
        v(1.46),
        v(1.92),
        v(2.57),
        v(3.39),
        v(4.52),
    ],
    /*   30 C */
    [
        v(0.79),
        v(0.97),
        v(1.30),
        v(1.69),
        v(2.26),
        v(2.94),
        v(3.84),
    ],
    /*   35 C */
    [
        v(0.72),
        v(0.88),
        v(1.17),
        v(1.50),
        v(1.99),
        v(2.56),
        v(3.29),
    ],
    /*   40 C */
    [
        v(0.65),
        v(0.80),
        v(1.06),
        v(1.34),
        v(1.77),
        v(2.26),
        v(2.84),
    ],
    /*   45 C */
    [
        v(0.59),
        v(0.73),
        v(0.96),
        v(1.21),
        v(1.59),
        v(2.00),
        v(2.47),
    ],
    /*   50 C */
    [
        v(0.54),
        v(0.67),
        v(0.88),
        v(1.09),
        v(1.43),
        v(1.78),
        v(2.16),
    ],
    /*   55 C */
    [
        v(0.50),
        v(0.62),
        v(0.81),
        v(0.99),
        v(1.29),
        v(1.59),
        v(1.91),
    ],
    /*   60 C */
    [
        v(0.46),
        v(0.57),
        v(0.74),
        v(0.90),
        v(1.17),
        v(1.43),
        v(1.69),
    ],
    /*   65 C */
    [
        v(0.43),
        v(0.53),
        v(0.69),
        v(0.83),
        v(1.06),
        v(1.29),
        v(1.51),
    ],
    /*   70 C */
    [
        v(0.40),
        v(0.50),
        v(0.64),
        v(0.76),
        v(0.97),
        v(1.17),
        v(1.35),
    ],
    /*   75 C */
    [
        v(0.37),
        v(0.47),
        v(0.59),
        v(0.70),
        v(0.89),
        v(1.07),
        v(1.22),
    ],
    /*   80 C */
    [
        v(0.35),
        v(0.44),
        v(0.55),
        v(0.65),
        v(0.82),
        v(0.98),
        v(1.10),
    ],
    /*   85 C */
    [
        v(0.33),
        v(0.41),
        v(0.52),
        v(0.60),
        v(0.76),
        v(0.89),
        v(1.00),
    ],
    /*   90 C */
    [
        v(0.31),
        v(0.39),
        v(0.49),
        v(0.56),
        v(0.70),
        v(0.82),
        v(0.92),
    ],
    /*   95 C */
    [
        v(0.29),
        v(0.37),
        v(0.46),
        v(0.52),
        v(0.65),
        v(0.76),
        v(0.84),
    ],
    /*  100 C */
    [
        v(0.28),
        v(0.35),
        v(0.43),
        v(0.49),
        v(0.60),
        v(0.70),
        v(0.77),
    ],
];
const CONDUCTIVITY_W_MK: PropertyTable = [
    /*  -35 C */ [N, N, N, N, N, N, v(0.300)],
    /*  -30 C */ [N, N, N, N, N, v(0.328), v(0.303)],
    /*  -25 C */ [N, N, N, N, v(0.361), v(0.332), v(0.306)],
    /*  -20 C */ [N, N, N, N, v(0.366), v(0.336), v(0.310)],
    /*  -15 C */ [N, N, N, v(0.405), v(0.371), v(0.340), v(0.313)],
    /*  -10 C */ [N, N, N, v(0.411), v(0.376), v(0.344), v(0.316)],
    /*   -5 C */ [N, N, v(0.458), v(0.417), v(0.381), v(0.348), v(0.319)],
    /*    0 C */
    [
        N,
        v(0.512),
        v(0.466),
        v(0.423),
        v(0.386),
        v(0.352),
        v(0.322),
    ],
    /*    5 C */
    [
        v(0.572),
        v(0.520),
        v(0.472),
        v(0.429),
        v(0.391),
        v(0.356),
        v(0.325),
    ],
    /*   10 C */
    [
        v(0.582),
        v(0.528),
        v(0.479),
        v(0.435),
        v(0.395),
        v(0.360),
        v(0.328),
    ],
    /*   15 C */
    [
        v(0.591),
        v(0.535),
        v(0.486),
        v(0.440),
        v(0.400),
        v(0.363),
        v(0.331),
    ],
    /*   20 C */
    [
        v(0.599),
        v(0.543),
        v(0.492),
        v(0.445),
        v(0.404),
        v(0.367),
        v(0.334),
    ],
    /*   25 C */
    [
        v(0.608),
        v(0.550),
        v(0.498),
        v(0.450),
        v(0.408),
        v(0.370),
        v(0.336),
    ],
    /*   30 C */
    [
        v(0.615),
        v(0.556),
        v(0.503),
        v(0.455),
        v(0.412),
        v(0.373),
        v(0.338),
    ],
    /*   35 C */
    [
        v(0.623),
        v(0.563),
        v(0.509),
        v(0.459),
        v(0.415),
        v(0.376),
        v(0.341),
    ],
    /*   40 C */
    [
        v(0.630),
        v(0.569),
        v(0.514),
        v(0.463),
        v(0.419),
        v(0.378),
        v(0.343),
    ],
    /*   45 C */
    [
        v(0.636),
        v(0.574),
        v(0.518),
        v(0.467),
        v(0.422),
        v(0.381),
        v(0.345),
    ],
    /*   50 C */
    [
        v(0.642),
        v(0.579),
        v(0.523),
        v(0.471),
        v(0.425),
        v(0.383),
        v(0.347),
    ],
    /*   55 C */
    [
        v(0.648),
        v(0.584),
        v(0.527),
        v(0.474),
        v(0.427),
        v(0.385),
        v(0.348),
    ],
    /*   60 C */
    [
        v(0.653),
        v(0.588),
        v(0.530),
        v(0.477),
        v(0.430),
        v(0.387),
        v(0.350),
    ],
    /*   65 C */
    [
        v(0.657),
        v(0.592),
        v(0.534),
        v(0.480),
        v(0.432),
        v(0.389),
        v(0.351),
    ],
    /*   70 C */
    [
        v(0.662),
        v(0.596),
        v(0.537),
        v(0.483),
        v(0.434),
        v(0.391),
        v(0.352),
    ],
    /*   75 C */
    [
        v(0.666),
        v(0.599),
        v(0.539),
        v(0.485),
        v(0.436),
        v(0.392),
        v(0.354),
    ],
    /*   80 C */
    [
        v(0.669),
        v(0.602),
        v(0.542),
        v(0.487),
        v(0.438),
        v(0.394),
        v(0.355),
    ],
    /*   85 C */
    [
        v(0.672),
        v(0.605),
        v(0.544),
        v(0.489),
        v(0.439),
        v(0.395),
        v(0.355),
    ],
    /*   90 C */
    [
        v(0.675),
        v(0.607),
        v(0.546),
        v(0.490),
        v(0.440),
        v(0.396),
        v(0.356),
    ],
    /*   95 C */
    [
        v(0.677),
        v(0.609),
        v(0.548),
        v(0.491),
        v(0.441),
        v(0.396),
        v(0.357),
    ],
    /*  100 C */
    [
        v(0.679),
        v(0.610),
        v(0.549),
        v(0.493),
        v(0.442),
        v(0.397),
        v(0.357),
    ],
];
const SPECIFIC_HEAT_KJ_KGK: PropertyTable = [
    /*  -35 C */ [N, N, N, N, N, N, v(2.845)],
    /*  -30 C */ [N, N, N, N, N, v(3.089), v(2.867)],
    /*  -25 C */ [N, N, N, N, v(3.319), v(3.108), v(2.889)],
    /*  -20 C */ [N, N, N, N, v(3.335), v(3.128), v(2.911)],
    /*  -15 C */ [N, N, N, v(3.548), v(3.352), v(3.147), v(2.933)],
    /*  -10 C */ [N, N, N, v(3.562), v(3.369), v(3.166), v(2.954)],
    /*   -5 C */ [N, N, v(3.759), v(3.576), v(3.386), v(3.185), v(2.976)],
    /*    0 C */
    [
        N,
        v(3.939),
        v(3.771),
        v(3.590),
        v(3.403),
        v(3.205),
        v(2.998),
    ],
    /*    5 C */
    [
        v(4.229),
        v(3.947),
        v(3.782),
        v(3.604),
        v(3.419),
        v(3.224),
        v(3.020),
    ],
    /*   10 C */
    [
        v(4.195),
        v(3.956),
        v(3.794),
        v(3.619),
        v(3.436),
        v(3.243),
        v(3.042),
    ],
    /*   15 C */
    [
        v(4.168),
        v(3.965),
        v(3.805),
        v(3.633),
        v(3.453),
        v(3.263),
        v(3.063),
    ],
    /*   20 C */
    [
        v(4.147),
        v(3.974),
        v(3.816),
        v(3.647),
        N,
        v(3.282),
        v(3.085),
    ],
    /*   25 C */
    [
        v(4.132),
        v(3.982),
        v(3.828),
        v(3.661),
        v(3.486),
        v(3.301),
        v(3.107),
    ],
    /*   30 C */
    [
        v(4.121),
        v(3.991),
        v(3.839),
        v(3.675),
        v(3.503),
        v(3.321),
        v(3.129),
    ],
    /*   35 C */
    [
        v(4.115),
        v(4.000),
        v(3.851),
        v(3.690),
        v(3.520),
        v(3.340),
        v(3.151),
    ],
    /*   40 C */
    [
        v(4.114),
        v(4.009),
        v(3.862),
        v(3.704),
        v(3.537),
        v(3.359),
        v(3.172),
    ],
    /*   45 C */
    [
        v(4.115),
        v(4.017),
        v(3.874),
        v(3.718),
        v(3.554),
        v(3.379),
        v(3.194),
    ],
    /*   50 C */
    [
        v(4.120),
        v(4.026),
        v(3.885),
        v(3.732),
        N,
        v(3.398),
        v(3.216),
    ],
    /*   55 C */
    [
        v(4.128),
        v(4.035),
        v(3.897),
        v(3.746),
        v(3.587),
        v(3.417),
        v(3.238),
    ],
    /*   60 C */
    [
        v(4.138),
        v(4.044),
        v(3.908),
        v(3.761),
        v(3.604),
        v(3.437),
        v(3.260),
    ],
    /*   65 C */
    [
        v(4.150),
        v(4.052),
        v(3.920),
        v(3.775),
        v(3.621),
        v(3.456),
        v(3.281),
    ],
    /*   70 C */
    [
        v(4.164),
        v(4.061),
        v(3.931),
        v(3.789),
        v(3.637),
        v(3.475),
        v(3.303),
    ],
    /*   75 C */
    [
        v(4.179),
        v(4.070),
        v(3.943),
        v(3.803),
        v(3.654),
        v(3.495),
        v(3.325),
    ],
    /*   80 C */
    [
        v(4.196),
        v(4.079),
        v(3.954),
        v(3.817),
        v(3.671),
        v(3.514),
        v(3.347),
    ],
    /*   85 C */
    [
        v(4.213),
        v(4.087),
        v(3.966),
        v(3.831),
        v(3.688),
        v(3.533),
        v(3.369),
    ],
    /*   90 C */
    [
        v(4.231),
        v(4.096),
        v(3.977),
        v(3.846),
        v(3.705),
        v(3.553),
        v(3.390),
    ],
    /*   95 C */
    [
        v(4.249),
        v(4.105),
        v(3.989),
        v(3.860),
        v(3.721),
        v(3.572),
        v(3.412),
    ],
    /*  100 C */
    [
        v(4.267),
        v(4.113),
        v(4.000),
        v(3.874),
        v(3.738),
        v(3.591),
        v(3.434),
    ],
];

/// The guide's four SI tables with their citations.
pub const ETHYLENE_GLYCOL_TABLES: FluidTables = FluidTables {
    temperatures_c: &TEMPERATURES_C,
    density_kg_per_m3: (&DENSITY_KG_M3, &c::DOW_SR1_TABLE_11_DENSITY),
    viscosity_mpa_s: (&VISCOSITY_MPA_S, &c::DOW_SR1_TABLE_15_VISCOSITY),
    conductivity_w_per_m_k: (&CONDUCTIVITY_W_MK, &c::DOW_SR1_TABLE_19_CONDUCTIVITY),
    specific_heat_kj_per_kg_k: (&SPECIFIC_HEAT_KJ_KGK, &c::DOW_SR1_TABLE_23_SPECIFIC_HEAT),
};

/// One column of the tables. The lowest temperature is the first row the guide fills for that
/// concentration (below it the solution freezes), except where Table 3's freezing points say
/// otherwise.
const fn column(percent: f64, index: usize, lowest_c: f64) -> FluidColumn {
    FluidColumn {
        percent,
        index,
        lowest_c,
        highest_c: 100.0,
        lowest_citation: &c::DOW_SR1_TABLE_11_DENSITY,
    }
}

/// Water: the tables' 0 % column, 5 C to 100 C. The guide leaves 0 C blank, so the library
/// holds no water value between 0 C and 5 C.
const WATER: FluidColumn = column(0.0, 0, 5.0);

const ETHYLENE_GLYCOL_COLUMNS: [FluidColumn; 7] = [
    WATER,
    column(10.0, 1, 0.0),
    column(20.0, 2, -5.0),
    column(30.0, 3, -15.0),
    // Table 11 fills -25 C for 40 %, but Table 3 puts the freezing point of 40 % between -24.3 C
    // (39.5 %) and -25.3 C (40.5 %), so -25 C isn't shown to be liquid: the column starts at -20 C.
    FluidColumn {
        lowest_c: -20.0,
        lowest_citation: &c::DOW_SR1_TABLE_3_FREEZING,
        ..column(40.0, 4, -20.0)
    },
    column(50.0, 5, -30.0),
    column(60.0, 6, -35.0),
];

/// The library's fluids.
pub const FLUIDS: &[Fluid] = &[
    Fluid {
        id: "water",
        label: "Water",
        aliases: &["water", "h2o"],
        concentration_basis: None,
        tables: &ETHYLENE_GLYCOL_TABLES,
        columns: &[WATER],
    },
    Fluid {
        id: "ethylene_glycol_water",
        label: "Ethylene glycol/water, inhibited",
        aliases: &[
            "ethylene_glycol_water",
            "ethylene_glycol",
            "ethylene_glycol_solution",
            "water_ethylene_glycol",
            "glycol_water",
            "water_glycol",
            "glycol",
            "eg",
            "eg_water",
            "water_eg",
            "meg",
        ],
        concentration_basis: Some("volume percent ethylene glycol"),
        tables: &ETHYLENE_GLYCOL_TABLES,
        columns: &ETHYLENE_GLYCOL_COLUMNS,
    },
];

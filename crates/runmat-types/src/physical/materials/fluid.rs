//! Fluid property lookup: a library fluid's density, dynamic viscosity, thermal conductivity and
//! specific heat at one concentration and temperature, each with its source.
//!
//! The values come from tables against temperature ([`catalog::fluids`](super::catalog::fluids)).
//! A temperature on a tabulated row returns the table's value unchanged. Between two rows, density,
//! thermal conductivity and specific heat are interpolated linearly in temperature, and dynamic
//! viscosity linearly in its natural logarithm, `ln mu(T) = ln mu_a + (ln mu_b - ln mu_a) (T -
//! T_a) / (T_b - T_a)`, because viscosity falls roughly exponentially as a liquid warms. Each
//! interpolated property names the two rows it came from; when a cell is blank in the source the
//! interpolation spans the nearest filled rows on each side.
//!
//! Concentrations are never interpolated: a lookup names one tabulated concentration, and any
//! other is refused with the list of tabulated ones. A temperature below a concentration's lowest
//! liquid row (where the solution may freeze) or above its highest row is refused.

use super::citations::Citation;
use super::{number, Cited};
use crate::physical::{kind, Quantity, QuantityMarker};

/// Rows in each fluid property table.
pub const FLUID_ROWS: usize = 28;
/// Concentration columns in each fluid property table.
pub const FLUID_COLUMNS: usize = 7;
/// One property's table: a row per temperature, a column per concentration; `None` where the
/// source has no value.
pub type PropertyTable = [[Option<f64>; FLUID_COLUMNS]; FLUID_ROWS];

/// One source's four property tables, in the units the source prints them in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidTables {
    /// The rows' temperatures, C, rising.
    pub temperatures_c: &'static [f64; FLUID_ROWS],
    pub density_kg_per_m3: (&'static PropertyTable, &'static Citation),
    pub viscosity_mpa_s: (&'static PropertyTable, &'static Citation),
    pub conductivity_w_per_m_k: (&'static PropertyTable, &'static Citation),
    pub specific_heat_kj_per_kg_k: (&'static PropertyTable, &'static Citation),
}

/// One tabulated concentration of a fluid and the temperatures it is liquid over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidColumn {
    /// Concentration in the fluid's basis; 0 for a pure fluid.
    pub percent: f64,
    /// The column in the fluid's tables.
    pub index: usize,
    /// The lowest temperature a lookup admits, C.
    pub lowest_c: f64,
    /// The highest temperature a lookup admits, C.
    pub highest_c: f64,
    /// The source of `lowest_c`.
    pub lowest_citation: &'static Citation,
}

/// One library fluid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fluid {
    /// Stable id.
    pub id: &'static str,
    /// The name people read.
    pub label: &'static str,
    /// Names a lookup accepts, normalized (lowercase words joined by `_`).
    pub aliases: &'static [&'static str],
    /// What the concentration measures (`volume percent ethylene glycol`); `None` for a pure
    /// fluid, which takes no concentration.
    pub concentration_basis: Option<&'static str>,
    pub tables: &'static FluidTables,
    pub columns: &'static [FluidColumn],
}

impl Fluid {
    /// The tabulated concentrations, in the fluid's basis.
    pub fn concentrations(&self) -> impl Iterator<Item = f64> + '_ {
        self.columns.iter().map(|column| column.percent)
    }
}

/// The library's fluids.
pub fn fluids() -> impl Iterator<Item = &'static Fluid> {
    super::catalog::fluids::FLUIDS.iter()
}

/// The library fluid a written name means: its id, its label, or one of its aliases, ignoring
/// case and punctuation (`"Ethylene glycol"`, `"EG/water"`).
pub fn fluid_named(name: &str) -> Option<&'static Fluid> {
    let key = normalize(name);
    if key.is_empty() {
        return None;
    }
    fluids().find(|fluid| {
        fluid.id == key || normalize(fluid.label) == key || fluid.aliases.contains(&key.as_str())
    })
}

fn normalize(text: &str) -> String {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join("_")
}

/// One property at the looked-up temperature, with its source and, when it was interpolated, the
/// two tabulated temperatures (C) it lies between.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidProperty<K: QuantityMarker> {
    pub value: Cited<K>,
    /// `None` when the temperature is a tabulated row and the value is the table's.
    pub between_c: Option<(f64, f64)>,
}

/// One property's `.fea` path, its citation and, when interpolated, the two rows (C) it lies
/// between.
pub type PropertySource = (&'static str, &'static Citation, Option<(f64, f64)>);

/// A fluid's properties at one concentration and temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidState {
    pub fluid: &'static Fluid,
    /// The concentration in the fluid's basis; 0 for a pure fluid.
    pub concentration_percent: f64,
    pub temperature: Quantity<kind::Temperature>,
    pub mass_density: FluidProperty<kind::MassDensity>,
    pub dynamic_viscosity: FluidProperty<kind::DynamicViscosity>,
    pub conductivity: FluidProperty<kind::ThermalConductivity>,
    pub specific_heat: FluidProperty<kind::SpecificHeat>,
}

/// Why a lookup returned no properties.
#[derive(Debug, Clone, PartialEq)]
pub enum FluidLookupError {
    /// No library fluid has this name.
    UnknownFluid {
        name: String,
        known: Vec<&'static str>,
    },
    /// The fluid is a mixture and the lookup gave no concentration.
    ConcentrationRequired {
        fluid: &'static str,
        basis: &'static str,
        tabulated: Vec<f64>,
    },
    /// The fluid is pure and the lookup gave a concentration other than 0.
    NoConcentration { fluid: &'static str, given: f64 },
    /// The concentration isn't one of the tabulated ones.
    ConcentrationNotTabulated {
        fluid: &'static str,
        given: f64,
        tabulated: Vec<f64>,
    },
    /// The temperature isn't a finite number.
    Temperature,
    /// Below the concentration's lowest liquid row: the fluid may be frozen there, or the source
    /// has no value.
    BelowRange {
        fluid: &'static str,
        percent: f64,
        given_c: f64,
        lowest_c: f64,
        source: &'static str,
    },
    /// Above the concentration's highest row.
    AboveRange {
        fluid: &'static str,
        percent: f64,
        given_c: f64,
        highest_c: f64,
    },
}

impl std::fmt::Display for FluidLookupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |values: &[f64]| {
            values
                .iter()
                .map(|value| format!("{} %", number(*value)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        match self {
            Self::UnknownFluid { name, known } => write!(
                f,
                "the fluid library has no fluid named {name:?}; it holds {}",
                known.join(", ")
            ),
            Self::ConcentrationRequired { fluid, basis, tabulated } => write!(
                f,
                "{fluid} needs a concentration in {basis}; the library tabulates {}",
                list(tabulated)
            ),
            Self::NoConcentration { fluid, given } => write!(
                f,
                "{fluid} is a pure fluid and takes no concentration (given {} %)",
                number(*given)
            ),
            Self::ConcentrationNotTabulated { fluid, given, tabulated } => write!(
                f,
                "{fluid} isn't tabulated at {} %; the library tabulates {} and doesn't interpolate between concentrations",
                number(*given),
                list(tabulated)
            ),
            Self::Temperature => f.write_str("the temperature must be a finite number"),
            Self::BelowRange { fluid, percent, given_c, lowest_c, source } => write!(
                f,
                "{fluid} at {} % is tabulated as a liquid only from {} C; {} C is below that, where it may freeze (source: {source})",
                number(*percent),
                number(*lowest_c),
                number(*given_c)
            ),
            Self::AboveRange { fluid, percent, given_c, highest_c } => write!(
                f,
                "{fluid} at {} % is tabulated up to {} C; {} C is above that",
                number(*percent),
                number(*highest_c),
                number(*given_c)
            ),
        }
    }
}

impl std::error::Error for FluidLookupError {}

/// Kelvin at 0 C.
const ZERO_CELSIUS_K: f64 = 273.15;
/// A temperature this close to a row, C, is that row: Kelvin-to-Celsius conversion leaves float
/// noise (`353.15 K - 273.15` is not exactly 80).
const ROW_TOLERANCE_C: f64 = 1.0e-9;

/// The properties of the fluid `name` at `concentration_percent` (in the fluid's basis; `None` or
/// 0 for a pure fluid) and `temperature`.
pub fn fluid_state(
    name: &str,
    concentration_percent: Option<f64>,
    temperature: Quantity<kind::Temperature>,
) -> Result<FluidState, FluidLookupError> {
    let fluid = fluid_named(name).ok_or_else(|| FluidLookupError::UnknownFluid {
        name: name.to_owned(),
        known: fluids().map(|fluid| fluid.id).collect(),
    })?;
    let column = select_column(fluid, concentration_percent)?;
    let kelvin = temperature.canonical_value();
    if !kelvin.is_finite() {
        return Err(FluidLookupError::Temperature);
    }
    let celsius = kelvin - ZERO_CELSIUS_K;
    if celsius < column.lowest_c - ROW_TOLERANCE_C {
        return Err(FluidLookupError::BelowRange {
            fluid: fluid.id,
            percent: column.percent,
            given_c: celsius,
            lowest_c: column.lowest_c,
            source: column.lowest_citation.source,
        });
    }
    if celsius > column.highest_c + ROW_TOLERANCE_C {
        return Err(FluidLookupError::AboveRange {
            fluid: fluid.id,
            percent: column.percent,
            given_c: celsius,
            highest_c: column.highest_c,
        });
    }
    let tables = fluid.tables;
    let at = |(table, citation): (&'static PropertyTable, &'static Citation),
              scale: f64,
              log: bool| {
        let (value, between_c) = interpolate(tables.temperatures_c, table, column, celsius, log);
        (value * scale, citation, between_c)
    };
    let (density, density_source, density_between) = at(tables.density_kg_per_m3, 1.0, false);
    let (viscosity, viscosity_source, viscosity_between) = at(tables.viscosity_mpa_s, 1.0e-3, true);
    let (conductivity, conductivity_source, conductivity_between) =
        at(tables.conductivity_w_per_m_k, 1.0, false);
    let (specific_heat, specific_heat_source, specific_heat_between) =
        at(tables.specific_heat_kj_per_kg_k, 1.0e3, false);
    Ok(FluidState {
        fluid,
        concentration_percent: column.percent,
        temperature,
        mass_density: FluidProperty {
            value: Cited::new(density, density_source),
            between_c: density_between,
        },
        dynamic_viscosity: FluidProperty {
            value: Cited::new(viscosity, viscosity_source),
            between_c: viscosity_between,
        },
        conductivity: FluidProperty {
            value: Cited::new(conductivity, conductivity_source),
            between_c: conductivity_between,
        },
        specific_heat: FluidProperty {
            value: Cited::new(specific_heat, specific_heat_source),
            between_c: specific_heat_between,
        },
    })
}

fn select_column(
    fluid: &'static Fluid,
    concentration_percent: Option<f64>,
) -> Result<&'static FluidColumn, FluidLookupError> {
    let tabulated = || fluid.concentrations().collect::<Vec<_>>();
    let wanted = match (fluid.concentration_basis, concentration_percent) {
        (Some(basis), None) => {
            return Err(FluidLookupError::ConcentrationRequired {
                fluid: fluid.id,
                basis,
                tabulated: tabulated(),
            })
        }
        (None, Some(given)) if given != 0.0 => {
            return Err(FluidLookupError::NoConcentration {
                fluid: fluid.id,
                given,
            })
        }
        (_, given) => given.unwrap_or(0.0),
    };
    fluid
        .columns
        .iter()
        .find(|column| (column.percent - wanted).abs() < 1.0e-9)
        .ok_or_else(|| FluidLookupError::ConcentrationNotTabulated {
            fluid: fluid.id,
            given: wanted,
            tabulated: tabulated(),
        })
}

/// The column's value at `celsius`, in the table's unit, and the two rows it lies between when it
/// isn't a row. `celsius` lies within the column's admitted range, whose end rows are filled.
fn interpolate(
    temperatures: &[f64; FLUID_ROWS],
    table: &PropertyTable,
    column: &FluidColumn,
    celsius: f64,
    log: bool,
) -> (f64, Option<(f64, f64)>) {
    let cell = |row: usize| table[row][column.index];
    if let Some(row) = temperatures
        .iter()
        .position(|t| (t - celsius).abs() <= ROW_TOLERANCE_C)
    {
        if let Some(value) = cell(row) {
            return (value, None);
        }
    }
    let in_range = |row: &usize| {
        temperatures[*row] >= column.lowest_c - ROW_TOLERANCE_C
            && temperatures[*row] <= column.highest_c + ROW_TOLERANCE_C
    };
    let below = (0..FLUID_ROWS)
        .rev()
        .filter(in_range)
        .find(|row| temperatures[*row] < celsius && cell(*row).is_some());
    let above = (0..FLUID_ROWS)
        .filter(in_range)
        .find(|row| temperatures[*row] > celsius && cell(*row).is_some());
    let (Some(a), Some(b)) = (below, above) else {
        unreachable!("an admitted temperature lies between two filled rows of its column")
    };
    let (ta, tb) = (temperatures[a], temperatures[b]);
    let (va, vb) = (cell(a).unwrap_or_default(), cell(b).unwrap_or_default());
    let fraction = (celsius - ta) / (tb - ta);
    let value = if log {
        (va.ln() + (vb.ln() - va.ln()) * fraction).exp()
    } else {
        va + (vb - va) * fraction
    };
    (value, Some((ta, tb)))
}

impl FluidState {
    /// The temperature, C.
    pub fn celsius(&self) -> f64 {
        self.temperature.canonical_value() - ZERO_CELSIUS_K
    }

    /// The properties as a `.fea` material block names them, each with its value and unit, by
    /// path: `("mass_density", "1043.2 kg/m^3")`, `("fluid.law", "incompressible_newtonian")`,
    /// `("fluid.dynamic_viscosity", "0.00098 Pa*s")`, then `thermal.reference_temperature`,
    /// `thermal.conductivity` and `thermal.specific_heat`. The library holds no
    /// `modulus_temperature_coefficient` or `expansion_coefficient` for a fluid, which a `thermal`
    /// block also requires; a study that writes one asks the person for them.
    pub fn fea_properties(&self) -> Vec<(&'static str, String)> {
        vec![
            (
                "mass_density",
                format!("{} kg/m^3", number(self.mass_density.value.si())),
            ),
            ("fluid.law", "incompressible_newtonian".to_owned()),
            (
                "fluid.dynamic_viscosity",
                format!("{} Pa*s", number(self.dynamic_viscosity.value.si())),
            ),
            (
                "thermal.reference_temperature",
                format!("{} K", number(self.temperature.canonical_value())),
            ),
            (
                "thermal.conductivity",
                format!("{} W/m/K", number(self.conductivity.value.si())),
            ),
            (
                "thermal.specific_heat",
                format!("{} J/kg/K", number(self.specific_heat.value.si())),
            ),
        ]
    }

    /// Each property's citation and, for an interpolated one, the rows it came from, by `.fea`
    /// path.
    pub fn property_sources(&self) -> Vec<PropertySource> {
        vec![
            (
                "mass_density",
                self.mass_density.value.citation,
                self.mass_density.between_c,
            ),
            (
                "fluid.dynamic_viscosity",
                self.dynamic_viscosity.value.citation,
                self.dynamic_viscosity.between_c,
            ),
            (
                "thermal.conductivity",
                self.conductivity.value.citation,
                self.conductivity.between_c,
            ),
            (
                "thermal.specific_heat",
                self.specific_heat.value.citation,
                self.specific_heat.between_c,
            ),
        ]
    }

    /// A `.module` declaration named `name` holding the density and viscosity, the members a flow
    /// study reads: `material <name> = { mass_density = …  fluid = { … } }`.
    pub fn module_declaration(&self, name: &str) -> String {
        format!(
            "material {name} = {{\n    mass_density = {} kg/m^3\n    fluid = {{\n        law = incompressible_newtonian\n        dynamic_viscosity = {} Pa*s\n    }}\n}}\n",
            number(self.mass_density.value.si()),
            number(self.dynamic_viscosity.value.si()),
        )
    }

    /// A declaration name for this state: the fluid id, the concentration for a mixture, and the
    /// temperature (`ethylene_glycol_water_50pct_80c`, `water_20c`).
    pub fn declaration_name(&self) -> String {
        let word = |value: f64| number(value).replace('-', "minus").replace('.', "p");
        match self.fluid.concentration_basis {
            Some(_) => format!(
                "{}_{}pct_{}c",
                self.fluid.id,
                word(self.concentration_percent),
                word(self.celsius())
            ),
            None => format!("{}_{}c", self.fluid.id, word(self.celsius())),
        }
    }
}

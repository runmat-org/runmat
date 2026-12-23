//! The material property registry: every property a material declaration may set, the group
//! it sits in and the kind of value it takes. `.module` readers, `.fea` lowering, hovers and
//! completion read this one list, so a property has one name and one dimension everywhere.
//!
//! A declaration writes top-level properties directly (`mass_density = 700 kg/m^3`) and the
//! others in their group's record (`elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 }`).
//! The names and groups are the `.fea` material block's.

use crate::operation::PhysicalDimension;

/// The value a property takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyValueKind {
    /// A quantity of this dimension, with a unit (`700 kg/m^3`).
    Quantity(PhysicalDimension),
    /// A plain number with no unit (`0.35`).
    Number,
    /// One of these words (`law = power_law`).
    Word(&'static [&'static str]),
}

/// One property of the registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialProperty {
    /// The group record it is written in; `None` for a top-level property.
    pub group: Option<&'static str>,
    pub name: &'static str,
    pub value: PropertyValueKind,
    /// One line for hovers and completion.
    pub summary: &'static str,
}

/// The fields a material declaration takes besides its properties.
pub const MATERIAL_FIELDS: &[(&str, &str)] = &[
    (
        "extends",
        "another material this one copies, then overrides field by field",
    ),
    ("color", "display color, sRGB `#RRGGBB` or `#RRGGBBAA`"),
    (
        "section_lining",
        "the lining a drawing's section view draws in a cut through it",
    ),
    ("source", "the citation the values come from"),
];

/// The words `section_lining` takes: the ASME Y14.2 section-lining symbols and the
/// architectural material symbols. A material without one is lined `general`.
pub const SECTION_LININGS: &[(&str, &str)] = &[
    (
        "general",
        "45° lines, evenly spaced (cast iron, and any material)",
    ),
    ("steel", "45° lines in pairs"),
    ("concrete", "stippling with small triangles of aggregate"),
    ("wood", "wood across the grain: diagonals corner to corner"),
    (
        "insulation",
        "batt and loose-fill insulation: a row of loops",
    ),
    (
        "rigid_insulation",
        "rigid board insulation: 45° lines both ways",
    ),
    ("gypsum", "gypsum board and plaster: fine stippling"),
    ("earth", "earth and compacted fill: short strokes in threes"),
];

/// The groups, in the order a printer writes them.
pub const MATERIAL_GROUPS: &[(&str, &str)] = &[
    ("elastic", "isotropic linear elasticity"),
    ("orthotropic_lamina", "orthotropic lamina elasticity"),
    ("rayleigh_damping", "Rayleigh damping coefficients"),
    ("thermal", "thermal conduction and expansion"),
    ("acoustic", "acoustic wave propagation"),
    ("porous", "a porous medium a fluid flows through"),
    ("fluid", "fluid viscosity law"),
    ("electrical", "electrical conduction and fields"),
    ("plastic", "plasticity law"),
];

use PropertyValueKind::{Number, Quantity, Word};

const FLUID_LAWS: &[&str] = &[
    "incompressible_newtonian",
    "power_law",
    "carreau",
    "carreau_yasuda",
    "cross",
    "herschel_bulkley",
    "bingham",
    "casson",
];
const POROUS_LAWS: &[&str] = &["darcy", "darcy_forchheimer"];
const PLASTIC_LAWS: &[&str] = &[
    "j2_isotropic_linear_hardening",
    "cowper_symonds",
    "johnson_cook",
];

const fn p(
    group: Option<&'static str>,
    name: &'static str,
    value: PropertyValueKind,
    summary: &'static str,
) -> MaterialProperty {
    MaterialProperty {
        group,
        name,
        value,
        summary,
    }
}

const E: Option<&str> = Some("elastic");
const O: Option<&str> = Some("orthotropic_lamina");
const R: Option<&str> = Some("rayleigh_damping");
const T: Option<&str> = Some("thermal");
const A: Option<&str> = Some("acoustic");
const PO: Option<&str> = Some("porous");
const F: Option<&str> = Some("fluid");
const EL: Option<&str> = Some("electrical");
const PL: Option<&str> = Some("plastic");

/// Every material property.
pub const MATERIAL_PROPERTIES: &[MaterialProperty] = &[
    p(
        None,
        "mass_density",
        Quantity(PhysicalDimension::DENSITY),
        "mass per unit volume",
    ),
    p(
        E,
        "youngs_modulus",
        Quantity(PhysicalDimension::PRESSURE),
        "Young's modulus",
    ),
    p(E, "poisson_ratio", Number, "Poisson's ratio"),
    p(
        O,
        "longitudinal_modulus",
        Quantity(PhysicalDimension::PRESSURE),
        "modulus along the fibres",
    ),
    p(
        O,
        "transverse_modulus",
        Quantity(PhysicalDimension::PRESSURE),
        "modulus across the fibres",
    ),
    p(O, "major_poisson_ratio", Number, "major Poisson's ratio"),
    p(
        O,
        "in_plane_shear_modulus",
        Quantity(PhysicalDimension::PRESSURE),
        "in-plane shear modulus",
    ),
    p(
        O,
        "transverse_shear_modulus_13",
        Quantity(PhysicalDimension::PRESSURE),
        "transverse shear modulus G13",
    ),
    p(
        O,
        "transverse_shear_modulus_23",
        Quantity(PhysicalDimension::PRESSURE),
        "transverse shear modulus G23",
    ),
    p(
        R,
        "mass_coefficient",
        Quantity(PhysicalDimension::FREQUENCY),
        "mass-proportional coefficient",
    ),
    p(
        R,
        "stiffness_coefficient",
        Quantity(PhysicalDimension::TIME),
        "stiffness-proportional coefficient",
    ),
    p(
        T,
        "reference_temperature",
        Quantity(PhysicalDimension::TEMPERATURE),
        "the temperature the properties are given at",
    ),
    p(
        T,
        "modulus_temperature_coefficient",
        Quantity(PhysicalDimension::new([0, 0, 0, 0, -1, 0, 0, 0])),
        "relative change of Young's modulus per kelvin",
    ),
    p(
        T,
        "conductivity",
        Quantity(PhysicalDimension::THERMAL_CONDUCTIVITY),
        "thermal conductivity",
    ),
    p(
        T,
        "specific_heat",
        Quantity(PhysicalDimension::SPECIFIC_HEAT),
        "specific heat capacity",
    ),
    p(
        T,
        "expansion_coefficient",
        Quantity(PhysicalDimension::new([0, 0, 0, 0, -1, 0, 0, 0])),
        "linear thermal expansion coefficient",
    ),
    p(
        A,
        "speed_of_sound",
        Quantity(PhysicalDimension::VELOCITY),
        "speed of sound",
    ),
    p(A, "damping_ratio", Number, "acoustic damping ratio"),
    p(PO, "law", Word(POROUS_LAWS), "porous flow law"),
    p(
        PO,
        "permeability",
        Quantity(PhysicalDimension::AREA),
        "intrinsic permeability",
    ),
    p(
        PO,
        "inertial_coefficient",
        Quantity(PhysicalDimension::new([-1, 0, 0, 0, 0, 0, 0, 0])),
        "Forchheimer inertial coefficient, per length",
    ),
    p(PO, "porosity", Number, "pore volume fraction"),
    p(F, "law", Word(FLUID_LAWS), "viscosity law"),
    p(
        F,
        "dynamic_viscosity",
        Quantity(PhysicalDimension::new([-1, 1, -1, 0, 0, 0, 0, 0])),
        "dynamic viscosity",
    ),
    p(
        F,
        "consistency",
        Number,
        "power-law consistency, SI units (Pa*s^n)",
    ),
    p(F, "power_index", Number, "power-law index"),
    p(
        F,
        "minimum_shear_rate",
        Quantity(PhysicalDimension::FREQUENCY),
        "lowest shear rate the law is evaluated at",
    ),
    p(
        F,
        "zero_shear_viscosity",
        Quantity(PhysicalDimension::new([-1, 1, -1, 0, 0, 0, 0, 0])),
        "viscosity at zero shear rate",
    ),
    p(
        F,
        "infinite_shear_viscosity",
        Quantity(PhysicalDimension::new([-1, 1, -1, 0, 0, 0, 0, 0])),
        "viscosity at infinite shear rate",
    ),
    p(
        F,
        "relaxation_time",
        Quantity(PhysicalDimension::TIME),
        "relaxation time",
    ),
    p(
        F,
        "transition_exponent",
        Number,
        "Carreau transition exponent",
    ),
    p(
        F,
        "time_constant",
        Quantity(PhysicalDimension::TIME),
        "Cross time constant",
    ),
    p(F, "rate_index", Number, "Cross rate index"),
    p(
        F,
        "yield_stress",
        Quantity(PhysicalDimension::PRESSURE),
        "yield stress of a viscoplastic fluid",
    ),
    p(
        F,
        "plastic_viscosity",
        Quantity(PhysicalDimension::new([-1, 1, -1, 0, 0, 0, 0, 0])),
        "plastic viscosity",
    ),
    p(
        F,
        "regularization",
        Quantity(PhysicalDimension::TIME),
        "Papanastasiou regularization time of a yield-stress law",
    ),
    p(
        EL,
        "reference_temperature",
        Quantity(PhysicalDimension::TEMPERATURE),
        "the temperature the conductivity is given at",
    ),
    p(
        EL,
        "conductivity",
        Quantity(PhysicalDimension::ELECTRICAL_CONDUCTIVITY),
        "electrical conductivity",
    ),
    p(
        EL,
        "resistive_heating_coefficient",
        Quantity(PhysicalDimension::new([0, 0, 0, 0, -1, 0, 0, 0])),
        "relative change of resistivity per kelvin",
    ),
    p(EL, "relative_permittivity", Number, "relative permittivity"),
    p(EL, "relative_permeability", Number, "relative permeability"),
    p(PL, "law", Word(PLASTIC_LAWS), "plasticity law"),
    p(
        PL,
        "yield_stress",
        Quantity(PhysicalDimension::PRESSURE),
        "initial yield stress",
    ),
    p(
        PL,
        "isotropic_hardening_modulus",
        Quantity(PhysicalDimension::PRESSURE),
        "linear isotropic hardening modulus",
    ),
    p(
        PL,
        "reference_strain_rate",
        Quantity(PhysicalDimension::FREQUENCY),
        "plastic strain rate a rate law is scaled by",
    ),
    p(PL, "rate_exponent", Number, "Cowper-Symonds rate exponent"),
    p(
        PL,
        "hardening_coefficient",
        Quantity(PhysicalDimension::PRESSURE),
        "Johnson-Cook hardening coefficient B",
    ),
    p(
        PL,
        "hardening_exponent",
        Number,
        "Johnson-Cook hardening exponent n",
    ),
    p(
        PL,
        "rate_coefficient",
        Number,
        "Johnson-Cook rate coefficient C",
    ),
    p(
        PL,
        "thermal_exponent",
        Number,
        "Johnson-Cook thermal softening exponent m",
    ),
    p(
        PL,
        "reference_temperature",
        Quantity(PhysicalDimension::TEMPERATURE),
        "the temperature the yield stress is given at",
    ),
    p(
        PL,
        "melting_temperature",
        Quantity(PhysicalDimension::TEMPERATURE),
        "the temperature at which the flow stress reaches zero",
    ),
    p(
        PL,
        "heat_fraction",
        Number,
        "share of plastic work that heats the material",
    ),
];

/// The property `name` in `group` (`None` for top level).
pub fn material_property(group: Option<&str>, name: &str) -> Option<&'static MaterialProperty> {
    MATERIAL_PROPERTIES
        .iter()
        .find(|p| p.group == group && p.name == name)
}

/// Whether `name` is a property group.
pub fn is_material_group(name: &str) -> bool {
    MATERIAL_GROUPS.iter().any(|(g, _)| *g == name)
}

/// The properties of `group` (`None`: the top-level ones).
pub fn group_properties(
    group: Option<&str>,
) -> impl Iterator<Item = &'static MaterialProperty> + '_ {
    MATERIAL_PROPERTIES.iter().filter(move |p| p.group == group)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_property_sits_in_a_known_group_once() {
        let mut seen = std::collections::BTreeSet::new();
        for property in MATERIAL_PROPERTIES {
            if let Some(group) = property.group {
                assert!(is_material_group(group), "{group}");
            }
            assert!(
                seen.insert((property.group, property.name)),
                "{}",
                property.name
            );
        }
        assert!(material_property(Some("elastic"), "youngs_modulus").is_some());
        assert!(material_property(None, "youngs_modulus").is_none());
    }
}

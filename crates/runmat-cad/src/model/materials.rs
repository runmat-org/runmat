//! Material densities for mass properties. A part's material is a `material` declaration in a
//! `.module` that the part imports (`import { aluminum_6061 } from "../materials.module"`), and
//! its `mass_density` is the density mass properties use. There is no table of names: a
//! material the file doesn't import is an error ([`undeclared_materials`]).
//!
//! A part can state its own density as a property (`properties = [{ name = density, value =
//! { type = quantity, value = 1450 kg/m^3 } }]` on its output) for a lumped body (a battery, a
//! potted module); that value wins ([`part_density`]).

use crate::model::{PartOutput, PropertyValue};
use crate::value::ValueExpr;
use std::collections::BTreeMap;

pub mod project;

/// The materials the material picker offers: `(name, label, mass density in kg/m³)`, the name as
/// a part writes it (`material = material.steel_1018`). Picking one, or the quick fix for an
/// undeclared material, writes its declaration with this density into the project's
/// `materials.module` ([`declaration`]); mass properties read the declaration, never this list.
/// Every entry has a display family in [`crate::appearance`].
pub const LIBRARY: &[(&str, &str, f64)] = &[
    ("material.aluminum_6061_t6", "Aluminum 6061-T6", 2700.0),
    ("material.aluminum_7075_t6", "Aluminum 7075-T6", 2810.0),
    ("material.aluminum_2024_t3", "Aluminum 2024-T3", 2780.0),
    ("material.steel_1018", "Steel 1018", 7850.0),
    ("material.steel_4140", "Steel 4140", 7850.0),
    ("material.s235", "Structural steel S235", 7850.0),
    ("material.stainless_304", "Stainless steel 304", 7950.0),
    ("material.stainless_316", "Stainless steel 316", 7950.0),
    ("material.titanium_ti_6al_4v", "Titanium Ti-6Al-4V", 4430.0),
    ("material.copper_c110", "Copper C110", 8940.0),
    ("material.brass_c360", "Brass C360", 8500.0),
    ("material.abs", "ABS", 1050.0),
    ("material.nylon_pa12", "Nylon PA12", 1140.0),
    ("material.glass_filled_nylon", "Nylon PA66 GF30", 1360.0),
    ("material.pom_acetal", "Acetal (POM)", 1410.0),
    ("material.peek", "PEEK", 1320.0),
    ("material.polycarbonate", "Polycarbonate", 1200.0),
    ("material.acrylic", "Acrylic (PMMA)", 1180.0),
    ("material.carbon_fiber", "Carbon fiber laminate", 1600.0),
    ("material.fr4", "FR-4", 1850.0),
    ("material.silicone_rubber", "Silicone rubber", 2400.0),
    ("material.oak", "Oak", 750.0),
    ("material.concrete", "Concrete, normal weight", 2400.0),
    (
        "material.douglas_fir_lumber",
        "Douglas fir-larch lumber",
        530.0,
    ),
    ("material.osb", "Oriented strand board (OSB)", 620.0),
    ("material.gypsum_board", "Gypsum board", 700.0),
    ("material.xps_foam", "Extruded polystyrene (XPS)", 35.0),
];

/// A library material's label (`material.steel_1018` → `Steel 1018`), when it is in [`LIBRARY`].
/// Whether `material` is compressible fill: fibrous batt or loose-fill insulation. A cable, pipe
/// or box set in an insulated cavity displaces the fill (the installer splits or cuts the batt
/// around it), so interference checks leave fill bodies out.
pub fn is_compressible_fill(material: &str) -> bool {
    let m = material.to_ascii_lowercase();
    [
        "batt",
        "loose_fill",
        "glass_wool",
        "mineral_wool",
        "rock_wool",
        "cellulose",
    ]
    .iter()
    .any(|k| m.contains(k))
}

pub fn library_label(material: &str) -> Option<&'static str> {
    let name = material.strip_prefix("material.").unwrap_or(material);
    LIBRARY
        .iter()
        .find(|(n, _, _)| n.strip_prefix("material.") == Some(name))
        .map(|(_, label, _)| *label)
}

/// A material's name without the `material.` prefix a reference writes.
pub fn material_name(material: &str) -> &str {
    material.strip_prefix("material.").unwrap_or(material)
}

/// The `.module` declaration the picker and the undeclared-material quick fix write for
/// `name`: a [`LIBRARY`] material with its label as the `///` comment and its density, any other
/// name with an empty record for the person to fill in.
pub fn declaration(name: &str) -> String {
    let name = material_name(name);
    match LIBRARY
        .iter()
        .find(|(n, _, _)| n.strip_prefix("material.") == Some(name))
    {
        Some((_, label, density)) => {
            format!("/// {label}\nmaterial {name} = {{ mass_density = {density} kg/m^3 }}\n")
        }
        None => format!("material {name} = {{}}\n"),
    }
}

/// The value of the first table entry with a key in `material`'s name: a key with an underscore
/// anywhere in the name, any other key as a whole word (`eps` is not in `steps`).
fn first_match<T: Copy>(material: &str, table: &[(&[&str], T)]) -> Option<T> {
    let name = material
        .strip_prefix("material.")
        .unwrap_or(material)
        .to_lowercase();
    let words: Vec<&str> = name
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    table.iter().find_map(|(keys, value)| {
        keys.iter()
            .any(|k| {
                if k.contains('_') {
                    name.contains(k)
                } else {
                    words.contains(k)
                }
            })
            .then_some(*value)
    })
}

/// The section lining a cut through a material draws (ASME Y14.2 section-lining symbols, and
/// the architectural material symbols for building materials).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionSymbol {
    /// 45° lines, evenly spaced: cast iron, and any material without its own symbol.
    #[default]
    General,
    /// 45° lines in pairs.
    Steel,
    /// Stippling with small triangles of aggregate.
    Concrete,
    /// Wood across the grain: diagonals corner to corner.
    Wood,
    /// Batt and loose-fill insulation: a row of loops across the cavity.
    Insulation,
    /// Rigid board insulation: 45° lines both ways.
    RigidInsulation,
    /// Gypsum board and plaster: fine stippling.
    Gypsum,
    /// Earth and compacted fill: short strokes in groups of three, alternating direction.
    Earth,
}

/// (keys, symbol): the first entry with a key in the material name wins; insulation before the
/// fibre and foam words it shares, plaster before the cement words.
const SECTION_SYMBOLS: &[(&[&str], SectionSymbol)] = &[
    (
        &[
            "batt",
            "loose_fill",
            "glass_wool",
            "mineral_wool",
            "rock_wool",
            "cellulose",
        ],
        SectionSymbol::Insulation,
    ),
    (
        &["xps", "eps", "polystyrene", "polyiso", "foam_board"],
        SectionSymbol::RigidInsulation,
    ),
    (
        &["gypsum", "drywall", "stucco", "plaster", "cement_plaster"],
        SectionSymbol::Gypsum,
    ),
    (&["concrete", "grout", "mortar"], SectionSymbol::Concrete),
    (
        &[
            "earth",
            "soil",
            "gravel",
            "crushed_stone",
            "aggregate",
            "backfill",
        ],
        SectionSymbol::Earth,
    ),
    (
        &[
            "lumber",
            "wood",
            "douglas_fir",
            "hem_fir",
            "spf",
            "pine",
            "oak",
            "birch",
            "plywood",
            "osb",
            "oriented_strand",
            "lvl",
            "lsl",
            "glulam",
            "i_joist",
            "timber",
        ],
        SectionSymbol::Wood,
    ),
    (
        &[
            "steel",
            "stainless",
            "iron",
            "rebar",
            "s235",
            "s275",
            "s355",
            "a36",
        ],
        SectionSymbol::Steel,
    ),
];

/// The section lining for a cut through `material` (a library id such as
/// `material.douglas_fir_lumber`); [`SectionSymbol::General`] for a material without its own.
pub fn section_symbol(material: Option<&str>) -> SectionSymbol {
    material
        .and_then(|m| first_match(m, SECTION_SYMBOLS))
        .unwrap_or(SectionSymbol::General)
}

/// Where a part's density came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DensitySource {
    /// The part's own `density` property.
    Property,
    /// Its material's `mass_density`, from the module that declares it.
    Material,
}

/// The densities of the materials a file imports, by material name (without `material.`), or
/// why a material gives none (its declaration has no `mass_density`).
pub type Declared = BTreeMap<String, Result<f64, String>>;

/// A part output's density (kg/m³) and where it came from: its `density` property (a quantity
/// in kg/m³, g/cm³ or a bare number in kg/m³), else the `mass_density` of its material as
/// `declared` holds it.
///
/// There is no default density. When neither gives one, the `Err` says why, naming the material
/// it looked for, so mass properties report the mass as unknown instead of guessing it.
pub fn part_density(
    output: &PartOutput,
    declared: &Declared,
) -> Result<(f64, DensitySource), String> {
    if let Some(property) = output
        .properties
        .iter()
        .find(|p| p.name.as_str() == "density")
    {
        let stated = match &property.value {
            PropertyValue::Quantity(ValueExpr::Quantity { value, unit }) => {
                match unit.replace(' ', "").as_str() {
                    "kg/m^3" | "kg/m3" => Ok(*value),
                    "g/cm^3" | "g/cm3" => Ok(value * 1000.0),
                    other => Err(format!(
                        "its `density` property is in {other}; write it in kg/m^3 or g/cm^3"
                    )),
                }
            }
            PropertyValue::Quantity(ValueExpr::Number { value }) => Ok(*value),
            _ => Err("its `density` property is not a number in kg/m^3 or g/cm^3".to_owned()),
        }?;
        if !(stated.is_finite() && stated > 0.0) {
            return Err(format!(
                "its `density` property is {stated} kg/m^3; a density is more than zero"
            ));
        }
        return Ok((stated, DensitySource::Property));
    }
    let material = output.material.as_ref().map(|m| m.as_str());
    match material.map(|m| declared.get(material_name(m))) {
        Some(Some(from_module)) => from_module.clone().map(|d| (d, DensitySource::Material)),
        _ => Err(no_density_reason(material)),
    }
}

/// Why a part with `material` (or none) has no density.
pub fn no_density_reason(material: Option<&str>) -> String {
    match material {
        Some(m) => format!(
            "no density is known for material `{}`; import its declaration from a `.module` or give the part a `density` property",
            material_name(m)
        ),
        None => "it has no material and no `density` property".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first output of a one-line part with `output` written as given; it imports its
    /// materials from a module this read doesn't hold.
    fn output(fields: &str) -> PartOutput {
        let text = format!(
            "import {{ aluminum, steel, foam }} from \"./materials.module\"\npart p {{\n    sketch s on origin.xy {{\n        c = circle(center = [0 mm, 0 mm], radius = 5 mm)\n    }}\n    feature b = extrude(profile = sketch.s, distance = 10 mm)\n    output p = {{ body = feature.b.body{fields} }}\n}}\n"
        );
        let parsed = crate::syntax::parse_part("p.part", &text);
        let document = parsed.document.expect("parses");
        document.parts.into_iter().next().expect("one output")
    }

    #[test]
    fn a_part_density_is_never_assumed() {
        let declared: Declared = [
            ("aluminum".to_owned(), Ok(2700.0)),
            ("steel".to_owned(), Ok(7850.0)),
            ("foam".to_owned(), Err("no `mass_density`".to_owned())),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            part_density(&output(", material = material.aluminum"), &declared),
            Ok((2700.0, DensitySource::Material))
        );
        // A bare name reads the same declaration.
        assert_eq!(
            part_density(&output(", material = aluminum"), &declared),
            Ok((2700.0, DensitySource::Material))
        );
        // A declared material without a density says why.
        assert_eq!(
            part_density(&output(", material = material.foam"), &declared),
            Err("no `mass_density`".to_owned())
        );
        // No table: a material nothing declares has no density.
        assert_eq!(
            part_density(&output(", material = material.aluminum"), &Declared::new()),
            Err("no density is known for material `aluminum`; import its declaration from a `.module` or give the part a `density` property".to_owned())
        );
        assert_eq!(
            part_density(&output(""), &declared),
            Err("it has no material and no `density` property".to_owned())
        );
        // A stated density wins over the material, in kg/m³ or g/cm³.
        assert_eq!(
            part_density(&output(", material = material.steel, properties = [{ name = density, value = { type = quantity, value = 1.5 g/cm^3 } }]"), &declared),
            Ok((1500.0, DensitySource::Property))
        );
        // A density in a unit mass properties don't read is unknown, not skipped for the
        // material's.
        let odd = part_density(&output(", material = material.steel, properties = [{ name = density, value = { type = quantity, value = 0.28 lb/in^3 } }]"), &declared);
        assert!(
            odd.as_ref().is_err_and(|e| e.contains("lb/in^3")),
            "{odd:?}"
        );
        let zero = part_density(
            &output(", properties = [{ name = density, value = { type = quantity, value = 0 kg/m^3 } }]"),
            &declared,
        );
        assert!(zero.is_err(), "{zero:?}");
    }

    #[test]
    fn every_library_material_has_a_declaration_and_a_color() {
        for (name, label, density) in LIBRARY {
            let written = name.to_string();
            assert!(*density > 0.0, "{name} has no density");
            assert_ne!(
                crate::appearance::material_appearance(Some(&written)).0,
                "default",
                "{name} has no color"
            );
            assert_eq!(library_label(&written), Some(*label));
        }
        assert_eq!(
            declaration("material.stainless_304"),
            "/// Stainless steel 304\nmaterial stainless_304 = { mass_density = 7950 kg/m^3 }\n"
        );
        assert_eq!(declaration("unobtainium"), "material unobtainium = {}\n");
        assert_eq!(library_label("unobtainium"), None);
    }

    #[test]
    fn a_cut_draws_its_materials_section_symbol() {
        use super::{section_symbol, SectionSymbol::*};
        for (material, symbol) in [
            ("material.concrete", Concrete),
            ("material.douglas_fir_lumber", Wood),
            ("material.osb", Wood),
            ("material.engineered_lumber_i_joist", Wood),
            ("material.fiberglass_batt", Insulation),
            ("material.glass_wool_loose_fill", Insulation),
            ("material.xps_foam", RigidInsulation),
            ("material.gypsum_board", Gypsum),
            ("material.stucco_brown_coat", Gypsum),
            ("material.steel_1018", Steel),
            ("material.galvanized_steel", Steel),
            ("material.crushed_stone_gravel", Earth),
            ("material.asphalt_saturated_kraft_wrb", General),
            ("material.copper_insulated", General),
            ("material.aluminum_6061_t6", General),
        ] {
            assert_eq!(section_symbol(Some(material)), symbol, "{material}");
        }
        assert_eq!(section_symbol(None), General);
    }
}

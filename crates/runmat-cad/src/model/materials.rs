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

/// A material the material picker offers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LibraryMaterial {
    /// The name as a part writes it (`material = material.steel_1018`).
    pub name: &'static str,
    pub label: &'static str,
    /// kg/m³.
    pub mass_density: f64,
    /// The display color, sRGB `#RRGGBB` or `#RRGGBBAA`.
    pub color: &'static str,
    /// The drawing section lining ([`SectionSymbol`]'s word).
    pub section_lining: &'static str,
}

/// The materials the material picker offers. Picking one, or the quick fix for an undeclared
/// material, writes its declaration with these values into the project's `materials.module`
/// ([`declaration`]); mass properties, colors and section views read the declaration, never
/// this list.
pub const LIBRARY: &[LibraryMaterial] = &[
    LibraryMaterial {
        name: "material.aluminum_6061_t6",
        label: "Aluminum 6061-T6",
        mass_density: 2700.0,
        color: "#c7ccd4",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.aluminum_7075_t6",
        label: "Aluminum 7075-T6",
        mass_density: 2810.0,
        color: "#c7ccd4",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.aluminum_2024_t3",
        label: "Aluminum 2024-T3",
        mass_density: 2780.0,
        color: "#c7ccd4",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.steel_1018",
        label: "Steel 1018",
        mass_density: 7850.0,
        color: "#9ea3ab",
        section_lining: "steel",
    },
    LibraryMaterial {
        name: "material.steel_4140",
        label: "Steel 4140",
        mass_density: 7850.0,
        color: "#9ea3ab",
        section_lining: "steel",
    },
    LibraryMaterial {
        name: "material.s235",
        label: "Structural steel S235",
        mass_density: 7850.0,
        color: "#9ea3ab",
        section_lining: "steel",
    },
    LibraryMaterial {
        name: "material.stainless_304",
        label: "Stainless steel 304",
        mass_density: 7950.0,
        color: "#9ea3ab",
        section_lining: "steel",
    },
    LibraryMaterial {
        name: "material.stainless_316",
        label: "Stainless steel 316",
        mass_density: 7950.0,
        color: "#9ea3ab",
        section_lining: "steel",
    },
    LibraryMaterial {
        name: "material.titanium_ti_6al_4v",
        label: "Titanium Ti-6Al-4V",
        mass_density: 4430.0,
        color: "#99999e",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.copper_c110",
        label: "Copper C110",
        mass_density: 8940.0,
        color: "#c7805c",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.brass_c360",
        label: "Brass C360",
        mass_density: 8500.0,
        color: "#ccad66",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.abs",
        label: "ABS",
        mass_density: 1050.0,
        color: "#e6e6e0",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.nylon_pa12",
        label: "Nylon PA12",
        mass_density: 1140.0,
        color: "#e6e6e0",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.glass_filled_nylon",
        label: "Nylon PA66 GF30",
        mass_density: 1360.0,
        color: "#e6e6e0",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.pom_acetal",
        label: "Acetal (POM)",
        mass_density: 1410.0,
        color: "#e6e6e0",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.peek",
        label: "PEEK",
        mass_density: 1320.0,
        color: "#e6e6e0",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.polycarbonate",
        label: "Polycarbonate",
        mass_density: 1200.0,
        color: "#e6e6e0",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.acrylic",
        label: "Acrylic (PMMA)",
        mass_density: 1180.0,
        color: "#8cadc759",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.carbon_fiber",
        label: "Carbon fiber laminate",
        mass_density: 1600.0,
        color: "#383b40",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.fr4",
        label: "FR-4",
        mass_density: 1850.0,
        color: "#4c6b3d",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.silicone_rubber",
        label: "Silicone rubber",
        mass_density: 2400.0,
        color: "#242426",
        section_lining: "general",
    },
    LibraryMaterial {
        name: "material.oak",
        label: "Oak",
        mass_density: 750.0,
        color: "#b88f61",
        section_lining: "wood",
    },
    LibraryMaterial {
        name: "material.concrete",
        label: "Concrete, normal weight",
        mass_density: 2400.0,
        color: "#a8a8a3",
        section_lining: "concrete",
    },
    LibraryMaterial {
        name: "material.douglas_fir_lumber",
        label: "Douglas fir-larch lumber",
        mass_density: 530.0,
        color: "#b88f61",
        section_lining: "wood",
    },
    LibraryMaterial {
        name: "material.osb",
        label: "Oriented strand board (OSB)",
        mass_density: 620.0,
        color: "#cca86b",
        section_lining: "wood",
    },
    LibraryMaterial {
        name: "material.gypsum_board",
        label: "Gypsum board",
        mass_density: 700.0,
        color: "#e6e0d1",
        section_lining: "gypsum",
    },
    LibraryMaterial {
        name: "material.xps_foam",
        label: "Extruded polystyrene (XPS)",
        mass_density: 35.0,
        color: "#94c2e0",
        section_lining: "rigid_insulation",
    },
];

/// Whether `material` is compressible fill: its declaration's `section_lining` is
/// `insulation` (fibrous batt or loose fill). A cable, pipe or box set in an insulated cavity
/// displaces the fill (the installer splits or cuts the batt around it), so interference checks
/// leave fill bodies out.
pub fn is_compressible_fill(material: &str, looks: &crate::appearance::Looks) -> bool {
    crate::appearance::material_look(Some(material), looks)
        .is_some_and(|l| l.section == SectionSymbol::Insulation)
}

/// A library material's label (`material.steel_1018` → `Steel 1018`), when it is in [`LIBRARY`].
pub fn library_label(material: &str) -> Option<&'static str> {
    library_material(material).map(|m| m.label)
}

/// The [`LIBRARY`] entry for `material` (written with or without `material.`, in any case:
/// `S235` is the library's `s235`).
pub fn library_material(material: &str) -> Option<&'static LibraryMaterial> {
    let name = material_name(material);
    LIBRARY
        .iter()
        .find(|m| material_name(m.name).eq_ignore_ascii_case(name))
}

/// `material` as the part declares it: a material chosen as `s235` is written `S235` when the
/// part imports `S235`, so the choice and the declaration name the same material.
pub fn declared_spelling<'a>(material: &'a str, declared: &'a Declared) -> &'a str {
    declared
        .keys()
        .find(|k| {
            k.as_str() != material && material_name(k).eq_ignore_ascii_case(material_name(material))
        })
        .filter(|_| !declared.contains_key(material))
        .map_or(material, String::as_str)
}

/// A material's name without the `material.` prefix a reference writes.
pub fn material_name(material: &str) -> &str {
    material.strip_prefix("material.").unwrap_or(material)
}

/// The `.module` declaration the picker and the undeclared-material quick fix write for
/// `name`: a [`LIBRARY`] material with its label as the `///` comment, its density, color and
/// section lining; any other name with an empty record for the person to fill in.
pub fn declaration(name: &str) -> String {
    let name = material_name(name);
    match library_material(name) {
        Some(m) => {
            let mut fields = vec![
                format!("mass_density = {} kg/m^3", m.mass_density),
                format!("color = \"{}\"", m.color),
            ];
            if m.section_lining != "general" {
                fields.push(format!("section_lining = {}", m.section_lining));
            }
            // The canonical form ([`runmat_language::shared`]'s printer): one line when it
            // fits in 100 columns, else one field a line.
            let line = format!("material {name} = {{ {} }}", fields.join(", "));
            let body = if line.len() <= 100 {
                line
            } else {
                format!("material {name} = {{\n    {}\n}}", fields.join("\n    "))
            };
            format!("/// {}\n{body}\n", m.label)
        }
        None => format!("material {name} = {{}}\n"),
    }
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

impl SectionSymbol {
    /// The symbol a material's `section_lining` word names (`rigid_insulation`).
    pub fn from_word(word: &str) -> Option<SectionSymbol> {
        serde_json::from_value(serde_json::Value::String(word.to_owned())).ok()
    }

    pub fn is_general(&self) -> bool {
        *self == SectionSymbol::General
    }
}

/// Where a part's density came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DensitySource {
    /// The part's own `density` property.
    Property,
    /// Its material's `mass_density`, from the module that declares it.
    Material,
    /// One density given for the run (the design tools' `density`), in place of every part's
    /// own.
    Input,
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
    fn every_library_material_has_a_declaration_a_color_and_a_lining() {
        for m in LIBRARY {
            assert!(m.mass_density > 0.0, "{} has no density", m.name);
            assert!(
                crate::appearance::parse_srgb_hex(m.color).is_some(),
                "{} has no color",
                m.name
            );
            assert!(
                SectionSymbol::from_word(m.section_lining).is_some(),
                "{}: {}",
                m.name,
                m.section_lining
            );
            assert_eq!(library_label(m.name), Some(m.label));
            // The declaration reads back as a module material with the same look.
            let module = runmat_language::shared::read_module(&declaration(m.name));
            assert!(module.diagnostics.is_empty(), "{:?}", module.diagnostics);
        }
        assert_eq!(
            declaration("material.stainless_304"),
            "/// Stainless steel 304\nmaterial stainless_304 = { mass_density = 7950 kg/m^3, color = \"#9ea3ab\", section_lining = steel }\n"
        );
        assert_eq!(declaration("unobtainium"), "material unobtainium = {}\n");
        assert_eq!(library_label("unobtainium"), None);
    }

    #[test]
    fn every_section_lining_word_is_a_symbol() {
        use runmat_types::physical::materials::properties::SECTION_LININGS;
        for (word, _) in SECTION_LININGS {
            assert!(SectionSymbol::from_word(word).is_some(), "{word}");
        }
        assert_eq!(
            SectionSymbol::from_word("rigid_insulation"),
            Some(SectionSymbol::RigidInsulation)
        );
        assert_eq!(SectionSymbol::from_word("brick"), None);
    }
}

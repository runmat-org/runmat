//! A material's display color and section lining, from its declaration: the `color` and
//! `section_lining` fields of the `material` a `.module` declares and the file imports
//! ([`MaterialLook`]). The Desktop canvas shades parts in that color, and the exchange formats
//! (3MF base materials, glTF materials) carry it. A material without a `color`, or no
//! material, takes the CAD face color; one without a `section_lining` is lined `general`.

use crate::model::materials::{material_name, SectionSymbol};
use std::collections::BTreeMap;

/// The default part grey, readable on light and dark backgrounds.
pub const CAD_FACE_RGBA: [f32; 4] = [0.8, 0.82, 0.85, 1.0];

/// A declared material's identity: the module file that declares it and the name it declares.
/// Two modules can declare the same name with different fields; each declaration is its own
/// material, so an assembly whose parts import both draws and weighs each occurrence by its own.
#[derive(
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct MaterialDeclaration {
    /// The `.module` file that declares it.
    pub module: String,
    /// The name it declares (an import may give it another local name).
    pub name: String,
}

impl MaterialDeclaration {
    /// `<module>#<name>`: the key [`DeclaredLooks`] holds it under.
    pub fn key(&self) -> String {
        format!("{}#{}", self.module, self.name)
    }
}

impl std::fmt::Display for MaterialDeclaration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "`{}` ({})", self.name, self.module)
    }
}

/// What a declared material gives a display: its `color`, when it writes one, and its section
/// lining; with the declaration it comes from.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MaterialLook {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f32; 4]>,
    #[serde(default)]
    pub section: SectionSymbol,
    #[serde(default)]
    pub declaration: MaterialDeclaration,
}

/// The looks of the materials a file imports, by the file's local name (without `material.`).
/// Local names are unique within a file ([`crate::syntax`] reports an import that repeats one).
pub type Looks = BTreeMap<String, MaterialLook>;

/// The looks of the materials a tree of files imports, by declaration
/// ([`MaterialDeclaration::key`]): the same name declared by two modules is two entries.
pub type DeclaredLooks = BTreeMap<String, MaterialLook>;

/// The look of `material` (written with or without `material.`) among `looks`.
pub fn material_look(material: Option<&str>, looks: &Looks) -> Option<MaterialLook> {
    looks.get(material_name(material?)).cloned()
}

/// The declaration `material` (written with or without `material.`) names among a file's
/// `looks`.
pub fn material_declaration(material: Option<&str>, looks: &Looks) -> Option<MaterialDeclaration> {
    looks
        .get(material_name(material?))
        .map(|l| l.declaration.clone())
}

/// A material's display color from its declaration's look: its `color`, else the CAD face
/// color.
pub fn declared_appearance(look: Option<&MaterialLook>) -> [f32; 4] {
    look.and_then(|l| l.color).unwrap_or(CAD_FACE_RGBA)
}

/// A material's display color: its declared `color`, else the CAD face color.
pub fn material_appearance(material: Option<&str>, looks: &Looks) -> [f32; 4] {
    material_look(material, looks)
        .and_then(|l| l.color)
        .unwrap_or(CAD_FACE_RGBA)
}

/// A display color from sRGB hex: `#RRGGBB` (opaque) or `#RRGGBBAA`, the `#` optional.
pub fn parse_srgb_hex(text: &str) -> Option<[f32; 4]> {
    let hex = text.trim().strip_prefix('#').unwrap_or(text.trim());
    if !(hex.len() == 6 || hex.len() == 8) || !hex.is_ascii() {
        return None;
    }
    let byte = |k: usize| {
        u8::from_str_radix(&hex[k..k + 2], 16)
            .ok()
            .map(|b| b as f32 / 255.0)
    };
    Some([
        byte(0)?,
        byte(2)?,
        byte(4)?,
        if hex.len() == 8 { byte(6)? } else { 1.0 },
    ])
}

/// The color a part draws in: its own `color` when it is valid hex, else its material's
/// declared color.
pub fn part_appearance(material: Option<&str>, color: Option<&str>, looks: &Looks) -> [f32; 4] {
    color
        .and_then(parse_srgb_hex)
        .unwrap_or_else(|| material_appearance(material, looks))
}

/// Sets `display`'s appearance from the part document: its first output's color, else that
/// output's material appearance, the CAD grey without either; and colors each output's body
/// when the part has several ([`color_output_bodies`]). Every regeneration that draws a part,
/// in its default or any other configuration, takes its colors from here.
pub fn apply_document_appearance(
    doc: &crate::model::PartDocument,
    result: &crate::regen::engine::RegenResult,
    display: &mut crate::display::PartDisplay,
) {
    let output = doc.parts.first();
    let material = output
        .and_then(|p| p.material.as_ref())
        .or_else(|| doc.parts.iter().find_map(|p| p.material.as_ref()));
    display.appearance = Some(part_appearance(
        material.map(|m| m.0.as_str()),
        output.and_then(|p| p.color.as_deref()),
        &doc.material_looks,
    ));
    color_output_bodies(doc, result, display);
}

/// Gives each output's body its own color (the output's `color`, else its material's
/// appearance) when the part has more than one output, so a study part's solid, fluid and air
/// bodies read apart; then gives every body an `assign <material> to <body>` relation names
/// that material's appearance, so a wall's batts, plates and foam read apart in one part. A body
/// that already carries a color keeps it; a one-output part with no material statements draws in
/// the part's appearance as before.
pub fn color_output_bodies(
    doc: &crate::model::PartDocument,
    result: &crate::regen::engine::RegenResult,
    display: &mut crate::display::PartDisplay,
) {
    color_outputs(doc, result, display);
    name_body_materials(doc, result, display);
    for (m, o) in doc.materials.iter().zip(&result.materials) {
        let rgba = material_appearance(Some(m.material.0.as_str()), &doc.material_looks);
        for b in assigned_bodies(result, o) {
            if let Some(body) = display.bodies.iter_mut().find(|d| d.index as usize == b) {
                body.color.get_or_insert(rgba);
            }
        }
    }
}

/// Names each body's material and its section lining, which a section view hatches its cut by:
/// an `assign <material> to <body>` relation's first, then its output's, then, in a one-output
/// part, the part's.
fn name_body_materials(
    doc: &crate::model::PartDocument,
    result: &crate::regen::engine::RegenResult,
    display: &mut crate::display::PartDisplay,
) {
    let section = |material: &str| {
        material_look(Some(material), &doc.material_looks)
            .map(|l| l.section)
            .unwrap_or_default()
    };
    let mut name = |b: usize, material: &str| {
        if let Some(body) = display.bodies.iter_mut().find(|d| d.index as usize == b) {
            if body.material.is_none() {
                body.material = Some(material.to_owned());
                body.section = section(material);
            }
        }
    };
    for (m, o) in doc.materials.iter().zip(&result.materials) {
        for b in assigned_bodies(result, o) {
            name(b, &m.material.0);
        }
    }
    for p in &doc.parts {
        let Some(material) = &p.material else {
            continue;
        };
        if let Some(b) = result
            .parts
            .get(&p.name)
            .and_then(|o| crate::regen::slots::resolved_body(result, o))
        {
            name(b, &material.0);
        }
    }
    if let [only] = doc.parts.as_slice() {
        if let Some(material) = &only.material {
            for body in display.bodies.iter_mut().filter(|b| !b.flat_pattern) {
                if body.material.is_none() {
                    body.material = Some(material.0.clone());
                    body.section = section(&material.0);
                }
            }
        }
    }
}

/// Every live body a material statement resolved to: each body carrying all the names of one
/// resolved entity, so a feature that makes several bodies (a multi-loop extrude, a split) colors
/// them all.
pub fn assigned_bodies(
    result: &crate::regen::engine::RegenResult,
    o: &crate::regen::engine::ItemOutcome,
) -> Vec<usize> {
    if !o.ok {
        return Vec::new();
    }
    let mut out = Vec::new();
    for names in &o.entities {
        let want: std::collections::BTreeSet<_> = names.iter().collect();
        if want.is_empty() {
            continue;
        }
        for (b, body) in result.state.bodies.iter().enumerate() {
            if want.iter().all(|n| body.names.body.contains(*n)) && !out.contains(&b) {
                out.push(b);
            }
        }
    }
    out
}

fn color_outputs(
    doc: &crate::model::PartDocument,
    result: &crate::regen::engine::RegenResult,
    display: &mut crate::display::PartDisplay,
) {
    if doc.parts.len() < 2 {
        return;
    }
    for p in &doc.parts {
        if p.color.is_none() && p.material.is_none() {
            continue;
        }
        let Some(b) = result
            .parts
            .get(&p.name)
            .and_then(|o| crate::regen::slots::resolved_body(result, o))
        else {
            continue;
        };
        let rgba = part_appearance(
            p.material.as_ref().map(|m| m.0.as_str()),
            p.color.as_deref(),
            &doc.material_looks,
        );
        if let Some(body) = display.bodies.iter_mut().find(|d| d.index as usize == b) {
            body.color.get_or_insert(rgba);
        }
    }
}

/// `#RRGGBBAA` of a display color, as 3MF's `displaycolor` takes it.
pub fn srgb_hex(c: [f32; 4]) -> String {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!(
        "#{:02X}{:02X}{:02X}{:02X}",
        b(c[0]),
        b(c[1]),
        b(c[2]),
        b(c[3])
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn looks() -> Looks {
        Looks::from([
            (
                "glass".to_owned(),
                MaterialLook {
                    color: parse_srgb_hex("#8cadc759"),
                    section: SectionSymbol::General,
                    ..MaterialLook::default()
                },
            ),
            (
                "S235".to_owned(),
                MaterialLook {
                    color: None,
                    section: SectionSymbol::Steel,
                    ..MaterialLook::default()
                },
            ),
        ])
    }

    #[test]
    fn a_material_draws_in_its_declared_color() {
        let looks = looks();
        let glass = material_appearance(Some("material.glass"), &looks);
        assert!(glass[3] < 0.5, "the declared color is see-through");
        assert_eq!(material_appearance(Some("glass"), &looks), glass);
        // No `color`, an undeclared name or no material: the CAD face color. Names are never read
        // for a color, so `steel_300m` is grey until a declaration gives it one.
        assert_eq!(material_appearance(Some("S235"), &looks), CAD_FACE_RGBA);
        assert_eq!(
            material_appearance(Some("steel_300m"), &looks),
            CAD_FACE_RGBA
        );
        assert_eq!(material_appearance(None, &looks), CAD_FACE_RGBA);
        assert_eq!(
            material_look(Some("material.S235"), &looks).map(|l| l.section),
            Some(SectionSymbol::Steel)
        );
        assert_eq!(srgb_hex([1.0, 0.0, 0.0, 1.0]), "#FF0000FF");
    }

    #[test]
    fn a_part_color_overrides_its_material() {
        let looks = looks();
        assert_eq!(
            parse_srgb_hex("#FF000080"),
            Some([1.0, 0.0, 0.0, 128.0 / 255.0])
        );
        assert_eq!(parse_srgb_hex("00ff00"), Some([0.0, 1.0, 0.0, 1.0]));
        assert_eq!(parse_srgb_hex("#12345"), None);
        assert_eq!(parse_srgb_hex("#GG0000"), None);
        assert_eq!(
            part_appearance(Some("glass"), Some("#1B232C"), &looks),
            [27.0 / 255.0, 35.0 / 255.0, 44.0 / 255.0, 1.0]
        );
        // An invalid color falls back to the material.
        assert_eq!(
            part_appearance(Some("glass"), Some("navy"), &looks),
            material_appearance(Some("glass"), &looks)
        );
    }
}

//! Material declarations checked against the property registry
//! ([`runmat_types::physical::materials::properties`]): each field is a property, a group of
//! properties or one of `extends`, `color` and `source`, and each property's value has the
//! dimension the registry gives it.
//!
//! There are no defaults: a material holds what it writes and what it `extends`. A consumer
//! asks for the property it needs ([`Material::quantity`]) and reports a missing one with the
//! material, the property and where the material is declared.

use super::{diagnostic, SharedDecl, SharedValue};
use crate::{FeaSyntaxDiagnostic, FeaSyntaxDiagnosticKind};
use runmat_types::physical::materials::properties::{
    is_material_group, material_property, PropertyValueKind, MATERIAL_FIELDS, MATERIAL_GROUPS,
    SECTION_LININGS,
};
use runmat_types::physical::{
    parse_unit_expecting, unit_mismatch_message, DynamicDimension, FoundUnit,
};

/// A material with its `extends` chain applied: the fields it writes over the fields of the
/// material it extends, group by group.
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub name: String,
    /// The module file that declares it.
    pub file: String,
    pub doc: Option<String>,
    /// Fields as written after the chain is applied (`extends` left out), in registry order
    /// for groups.
    pub fields: Vec<(String, SharedValue)>,
    /// The chain, nearest first (`oak_dry`, `oak`).
    pub chain: Vec<String>,
}

impl Material {
    fn get(&self, group: Option<&str>, name: &str) -> Option<&SharedValue> {
        let top = |key: &str| self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        match group {
            None => top(name),
            Some(group) => top(group)?.field(name),
        }
    }

    /// A property in SI canonical units (`mass_density` in kg/m^3), or why it is missing.
    pub fn quantity(&self, group: Option<&str>, name: &str) -> Result<f64, String> {
        let written = match group {
            Some(g) => format!("{g}.{name}"),
            None => name.to_string(),
        };
        let missing = || {
            format!(
                "material `{}` ({}) has no `{written}`",
                self.name, self.file
            )
        };
        match self.get(group, name) {
            Some(SharedValue::Quantity { value, unit, .. }) => {
                let expected = match material_property(group, name).map(|p| p.value) {
                    Some(PropertyValueKind::Quantity(d)) => d,
                    _ => return Err(missing()),
                };
                let unit = parse_unit_expecting(unit, expected).map_err(|e| e.to_string())?;
                unit.to_canonical(*value).map_err(|e| e.to_string())
            }
            Some(SharedValue::Number { value, .. }) => Ok(*value),
            _ => Err(missing()),
        }
    }

    /// The display color (`#a0703c`), when written.
    pub fn color(&self) -> Option<&str> {
        self.get(None, "color").and_then(SharedValue::as_text)
    }

    /// The section lining a drawing draws in a cut through it (`steel`), when written.
    pub fn section_lining(&self) -> Option<&str> {
        self.get(None, "section_lining")
            .and_then(SharedValue::as_word)
    }

    pub fn source(&self) -> Option<&str> {
        self.get(None, "source").and_then(SharedValue::as_text)
    }

    /// Markdown lines for a hover: one per property.
    pub fn summary_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (key, value) in &self.fields {
            match value {
                SharedValue::Record(entries) if is_material_group(key) => {
                    for (k, v) in entries {
                        out.push(format!("- `{key}.{k}` = {}", super::print_value(v, 0)));
                    }
                }
                _ => out.push(format!("- `{key}` = {}", super::print_value(value, 0))),
            }
        }
        out
    }
}

/// The material `decl` with `base` (its `extends` target, already applied) under it.
pub fn applied(decl: &SharedDecl, file: &str, base: Option<&Material>) -> Material {
    let mut fields: Vec<(String, SharedValue)> = base.map(|b| b.fields.clone()).unwrap_or_default();
    let written = decl
        .value
        .as_ref()
        .and_then(SharedValue::as_record)
        .unwrap_or(&[]);
    for (key, value) in written {
        if key == "extends" {
            continue;
        }
        match (fields.iter_mut().find(|(k, _)| k == key), value) {
            // An override inside a group replaces one property.
            (Some((_, SharedValue::Record(old))), SharedValue::Record(new))
                if is_material_group(key) =>
            {
                for (k, v) in new {
                    match old.iter_mut().find(|(ok, _)| ok == k) {
                        Some(slot) => slot.1 = v.clone(),
                        None => old.push((k.clone(), v.clone())),
                    }
                }
            }
            (Some(slot), _) => slot.1 = value.clone(),
            (None, _) => fields.push((key.clone(), value.clone())),
        }
    }
    let mut chain = vec![decl.name.clone()];
    if let Some(b) = base {
        chain.extend(b.chain.iter().cloned());
    }
    Material {
        name: decl.name.clone(),
        file: file.to_string(),
        doc: decl
            .doc
            .clone()
            .or_else(|| base.and_then(|b| b.doc.clone())),
        fields,
        chain,
    }
}

/// The name a material `extends`, when it writes one.
pub fn extends(decl: &SharedDecl) -> Option<&str> {
    decl.value.as_ref()?.field("extends")?.as_word()
}

fn names(list: impl Iterator<Item = &'static str>) -> String {
    list.map(|n| format!("`{n}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Checks one material's fields.
pub(super) fn check(decl: &SharedDecl, diagnostics: &mut Vec<FeaSyntaxDiagnostic>) {
    let Some(entries) = decl.value.as_ref().and_then(SharedValue::as_record) else {
        return;
    };
    let material = &decl.name;
    let mut seen = std::collections::BTreeSet::new();
    for (key, value) in entries {
        let span = decl.span_of(key);
        if !seen.insert(key.as_str()) {
            diagnostics.push(diagnostic(
                "lang.module.material.duplicate_field",
                span,
                format!("material `{material}` writes `{key}` twice"),
            ));
            continue;
        }
        match key.as_str() {
            "extends" => {
                if value.as_word().is_none() {
                    diagnostics.push(diagnostic(
                        "lang.module.material.invalid",
                        span,
                        "`extends` names another material: `extends = oak`",
                    ));
                }
            }
            "color" => {
                let ok = value.as_text().is_some_and(|t| {
                    t.starts_with('#')
                        && matches!(t.len(), 7 | 9)
                        && t[1..].chars().all(|c| c.is_ascii_hexdigit())
                });
                if !ok {
                    diagnostics.push(diagnostic(
                        "lang.module.material.invalid",
                        span,
                        "`color` is an sRGB string: `color = \"#a0703c\"`",
                    ));
                }
            }
            "section_lining" => {
                let known = value
                    .as_word()
                    .is_some_and(|w| SECTION_LININGS.iter().any(|(s, _)| *s == w));
                if !known {
                    diagnostics.push(diagnostic(
                        "lang.module.material.invalid",
                        span,
                        format!(
                            "`section_lining` is one of {}: `section_lining = steel`",
                            names(SECTION_LININGS.iter().map(|(s, _)| *s))
                        ),
                    ));
                }
            }
            "source" => {
                if value.as_text().is_none() {
                    diagnostics.push(diagnostic(
                        "lang.module.material.invalid",
                        span,
                        "`source` is a citation string: `source = \"Wood Handbook, Table 5-3a\"`",
                    ));
                }
            }
            group if is_material_group(group) => match value {
                SharedValue::Record(properties) => {
                    let mut inner = std::collections::BTreeSet::new();
                    for (name, v) in properties {
                        let path = format!("{group}.{name}");
                        if !inner.insert(name.as_str()) {
                            diagnostics.push(diagnostic(
                                "lang.module.material.duplicate_field",
                                decl.span_of(&path),
                                format!("material `{material}` writes `{path}` twice"),
                            ));
                            continue;
                        }
                        property(decl, Some(group), name, v, &path, diagnostics);
                    }
                }
                _ => diagnostics.push(diagnostic(
                    "lang.module.material.invalid",
                    span,
                    format!("`{group}` is a record of properties: `{group} = {{ … }}`"),
                )),
            },
            name if material_property(None, name).is_some() => {
                property(decl, None, name, value, key, diagnostics)
            }
            other => diagnostics.push(diagnostic(
                "lang.module.material.unknown_field",
                span,
                format!(
                    "material `{material}` has no field `{other}`; a material takes {}, the groups {} and {}",
                    "`mass_density`",
                    names(MATERIAL_GROUPS.iter().map(|(g, _)| *g)),
                    names(MATERIAL_FIELDS.iter().map(|(f, _)| *f)),
                ),
            )),
        }
    }
}

fn property(
    decl: &SharedDecl,
    group: Option<&str>,
    name: &str,
    value: &SharedValue,
    path: &str,
    diagnostics: &mut Vec<FeaSyntaxDiagnostic>,
) {
    let span = decl.span_of(path);
    let Some(entry) = material_property(group, name) else {
        let group = group.unwrap_or_default();
        let known = runmat_types::physical::materials::properties::group_properties(Some(group))
            .map(|p| p.name);
        diagnostics.push(diagnostic(
            "lang.module.material.unknown_field",
            span,
            format!(
                "`{group}` has no property `{name}`; it takes {}",
                names(known)
            ),
        ));
        return;
    };
    let wrong = |what: &str| {
        diagnostic(
            "lang.module.material.invalid",
            span,
            format!("`{path}` is {what}"),
        )
    };
    match (entry.value, value) {
        (PropertyValueKind::Quantity(expected), SharedValue::Quantity { unit, .. }) => {
            match parse_unit_expecting(unit, expected) {
                Ok(parsed) if parsed.dimension() == expected => {}
                // The one wrong-unit message every design language gives, so the editor offers
                // the same unit fixes here as in a study, part or circuit.
                Ok(parsed) => diagnostics.push(FeaSyntaxDiagnostic {
                    kind: FeaSyntaxDiagnosticKind::UnitMismatch,
                    ..diagnostic(
                        "lang.module.material.invalid",
                        span,
                        unit_mismatch_message(
                            name,
                            DynamicDimension::from(expected),
                            FoundUnit::Authored(unit, DynamicDimension::from_unit(parsed)),
                        )
                        .message,
                    )
                }),
                Err(e) => diagnostics.push(wrong(&format!(
                    "written with an unknown unit `{unit}`: {e}"
                ))),
            }
        }
        (PropertyValueKind::Quantity(_), _) => {
            diagnostics.push(wrong(&format!("{}, a number with a unit", entry.summary)))
        }
        (PropertyValueKind::Number, SharedValue::Number { .. }) => {}
        (PropertyValueKind::Number, _) => {
            diagnostics.push(wrong(&format!("{}, a plain number", entry.summary)))
        }
        (PropertyValueKind::Word(words), v) => {
            if !v.as_word().is_some_and(|w| words.contains(&w)) {
                diagnostics.push(wrong(&format!("one of {}", names(words.iter().copied()))))
            }
        }
    }
}

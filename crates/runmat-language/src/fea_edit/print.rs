//! Printing new statements in the canonical layout, and checking the pieces a host supplies.

use super::{fail, FeaEditError, FeaItem, FeaMember, FeaSetting, FeaStep};
use crate::tree::NodeKind;
use crate::{parse_source, Dialect};
use serde::{Deserialize, Serialize};

const INDENT: &str = "    ";

/// How a new region selects its entities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tool-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum FeaRegionSelector {
    /// `select name "<CAD name>"`.
    Name(String),
    /// `select tag "<layer>"`.
    Tag(String),
    /// `select persistent_id "persistent-entity:sha256:…"` for one id, or
    /// `select persistent_id ["…", "…"]` for several: the union of the entities they name.
    PersistentId(Vec<String>),
}

/// The head that identifies an item among its block's statements.
pub(super) fn item_head(item: &FeaItem) -> FeaStep {
    match item {
        FeaItem::Region { name, .. } => FeaStep::new("region", Some(name)),
        FeaItem::Definition { keyword, name, .. } => FeaStep::new(keyword, Some(name)),
        FeaItem::Assign { target, .. } => FeaStep::new("assign", Some(target)),
        FeaItem::Member { member } => match member {
            FeaMember::Applied { load, .. } => FeaStep::new(load, None),
            FeaMember::Block { head, .. } => FeaStep::new(head, None),
            FeaMember::Setting(setting) => FeaStep::new(&setting.key, None),
            FeaMember::Include { reference } => FeaStep::new("include", Some(reference)),
        },
    }
}

/// The item's text: one statement, continuation lines indented relative to its first line.
pub(super) fn item(dialect: Dialect, item: &FeaItem) -> Result<String, FeaEditError> {
    match item {
        FeaItem::Region {
            name,
            role,
            selector,
            expect,
        } => {
            identifier(name)?;
            if !matches!(role.as_str(), "vertex" | "edge" | "face" | "solid" | "cell") {
                return fail(format!("`{role}` is not a region role"));
            }
            let selector = match selector {
                FeaRegionSelector::Name(value) => format!("name {}", string(value)?),
                FeaRegionSelector::Tag(value) => format!("tag {}", string(value)?),
                FeaRegionSelector::PersistentId(ids) => match ids.as_slice() {
                    [] => return fail("a persistent id region needs at least one id"),
                    [one] => format!("persistent_id {}", string(one)?),
                    many => {
                        let quoted = many
                            .iter()
                            .map(|id| string(id))
                            .collect::<Result<Vec<_>, _>>()?;
                        format!("persistent_id [{}]", quoted.join(", "))
                    }
                },
            };
            let expect = match expect.as_deref() {
                None => String::new(),
                Some(word @ ("exactly_one" | "one_or_more")) => format!("; expect {word}"),
                Some(other) => return fail(format!("`{other}` is not a region cardinality")),
            };
            Ok(format!(
                "region {name} : {role} {{ select {selector}{expect} }}"
            ))
        }
        FeaItem::Definition {
            keyword,
            name,
            members,
        } => {
            identifier(keyword)?;
            identifier(name)?;
            let mut out = format!("{keyword} {name} {{\n");
            for member in members {
                for line in self::member(dialect, member)?.split('\n') {
                    out.push_str(INDENT);
                    out.push_str(line);
                    out.push('\n');
                }
            }
            out.push('}');
            Ok(out)
        }
        FeaItem::Member { member } => self::member(dialect, member),
        FeaItem::Assign { property, target } => {
            reference(property)?;
            reference(target)?;
            Ok(format!("assign {property} to {target}"))
        }
    }
}

fn member(dialect: Dialect, member: &FeaMember) -> Result<String, FeaEditError> {
    match member {
        FeaMember::Applied {
            load,
            target,
            value,
        } => {
            identifier(load)?;
            reference(target)?;
            check_value(dialect, value)?;
            Ok(format!("{load} on {target} = {value}"))
        }
        FeaMember::Block { head, settings } => {
            reference(head)?;
            if settings.is_empty() {
                return Ok(format!("{head} {{}}"));
            }
            // One setting reads on one line, as `structural.fixed { target = … }` is written.
            if settings.len() == 1 {
                return Ok(format!(
                    "{head} {{ {} }}",
                    self::setting(dialect, &settings[0])?
                ));
            }
            let mut out = format!("{head} {{\n");
            for setting in settings {
                out.push_str(INDENT);
                out.push_str(&self::setting(dialect, setting)?);
                out.push('\n');
            }
            out.push('}');
            Ok(out)
        }
        FeaMember::Setting(setting) => self::setting(dialect, setting),
        FeaMember::Include { reference: target } => {
            reference(target)?;
            Ok(format!("include {target}"))
        }
    }
}

fn setting(dialect: Dialect, setting: &FeaSetting) -> Result<String, FeaEditError> {
    identifier(&setting.key)?;
    check_value(dialect, &setting.value)?;
    Ok(format!("{} = {}", setting.key, setting.value))
}

fn identifier(word: &str) -> Result<(), FeaEditError> {
    let mut chars = word.chars();
    let first_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    if first_ok && chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Ok(())
    } else {
        fail(format!("`{word}` is not a name"))
    }
}

/// A dotted path of names (`geometry.arm.region.pod`, `structural.fixed`, `material.steel`).
fn reference(path: &str) -> Result<(), FeaEditError> {
    if path.split('.').all(|part| identifier(part).is_ok()) {
        Ok(())
    } else {
        fail(format!("`{path}` is not a reference"))
    }
}

/// A string literal for a CAD name or id; quotes and line breaks can't be written in one.
fn string(value: &str) -> Result<String, FeaEditError> {
    if value.is_empty() || value.contains(['"', '\\', '\n', '\r']) {
        return fail(format!("{value:?} can't be written as a name"));
    }
    Ok(format!("\"{value}\""))
}

/// A value must parse as one expression on its own: `2 kN`, `[0, -10, 0] N`, `linear`,
/// `geometry.arm.region.root`. Anything that would close a block or start another statement
/// (a brace, a `;`, a line break) is refused.
pub(super) fn check_value(dialect: Dialect, value: &str) -> Result<(), FeaEditError> {
    if value.trim().is_empty() || value.contains(['\n', '\r', '{', '}', ';']) {
        return fail(format!("`{value}` is not a value"));
    }
    let probe = match dialect {
        Dialect::Module => format!("material probe = {{ x = {value} }}\n"),
        _ => format!("mesh probe on geometry.g {{\n    x = {value}\n}}\n"),
    };
    let syntax = parse_source(dialect, &probe);
    let root = syntax.syntax();
    let assignments = root
        .descendants()
        .into_iter()
        .filter(|n| matches!(n.kind(), NodeKind::Assignment | NodeKind::RecordEntry))
        .count();
    if !syntax.diagnostics.is_empty() || assignments != 1 {
        return fail(format!("`{value}` is not a value"));
    }
    Ok(())
}

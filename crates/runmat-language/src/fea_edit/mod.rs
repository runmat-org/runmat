//! Structured edits to `.fea` studies and the `.module` files they import materials from.
//!
//! A host (the Desktop's study editor, an agent tool) describes a change in model terms: add a
//! region to a geometry, add or replace a load, a support or a local mesh size, set a mesh setting
//! or a material property, remove a declaration. [`apply_fea_edits`] finds the declarations in the
//! lossless tree, prints each new statement in the canonical layout and turns the change into the
//! smallest byte-range replacements ([`crate::edit`]). Text outside the edited ranges, comments and
//! blank lines included, is never rewritten. The result must parse with no more syntax diagnostics
//! than the source had, or the edit is refused.
//!
//! The edits are text edits only: they do not check meaning (a region name that exists, a unit
//! that fits). The host checks the edited study as it checks any change.

mod locate;
mod print;
mod values;

#[cfg(test)]
mod tests;

use crate::edit::{apply_edits, insert_statement, remove_statement, TextEdit};
use crate::tree::SyntaxNode;
use crate::{parse_source, Dialect};
use serde::{Deserialize, Serialize};

pub use print::FeaRegionSelector;

/// One step of a path to a declaration: the word that heads it and its name, if it has one.
/// `{ word: "model", name: "landing" }` is `model landing { … }`; `{ word: "load", name:
/// "pod_inertia" }` the load inside it; `{ word: "tetrahedra" }` a mesh's element block;
/// `{ word: "structural.fixed" }` a support's condition block; `{ word: "assign", name:
/// "geometry.arm.region.pod" }` the material assignment to that region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tool-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FeaStep {
    pub word: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl FeaStep {
    pub fn new(word: &str, name: Option<&str>) -> Self {
        Self {
            word: word.to_owned(),
            name: name.map(str::to_owned),
        }
    }
}

/// A statement an edit writes into a block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tool-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FeaItem {
    /// `region <name> : <role> { select <selector>; expect <expect> }` in a geometry.
    Region {
        name: String,
        role: String,
        selector: FeaRegionSelector,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expect: Option<String>,
    },
    /// `<keyword> <name> { <members> }`: a load, constraint, load case or `refine` control.
    Definition {
        keyword: String,
        name: String,
        members: Vec<FeaMember>,
    },
    /// A member written on its own (`include load.x`, `force on … = …`, `structural.fixed { … }`).
    Member { member: FeaMember },
    /// `assign <property> to <target>`.
    Assign { property: String, target: String },
}

/// A statement inside a definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tool-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FeaMember {
    /// `<load> on <target> = <value>`: a constant load (`force`, `pressure`, `moment`, …).
    Applied {
        load: String,
        target: String,
        value: String,
    },
    /// `<head> { <key> = <value> … }`: a condition block (`structural.fixed`, `thermal.convection`).
    Block {
        head: String,
        settings: Vec<FeaSetting>,
    },
    /// `<key> = <value>`.
    Setting(FeaSetting),
    /// `include <reference>`.
    Include { reference: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tool-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FeaSetting {
    pub key: String,
    pub value: String,
}

/// One change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "tool-schema", derive(schemars::JsonSchema))]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum FeaEdit {
    /// Writes `item` into the block at `parent`: in place of the statement with the same head
    /// (a load of the same name, the assignment to the same region), else after the last one.
    Upsert { parent: Vec<FeaStep>, item: FeaItem },
    /// Writes `item` only when no statement with its head exists (a mesh's `tetrahedra` block
    /// before a `refine` goes in it, an `include` already listed).
    Ensure { parent: Vec<FeaStep>, item: FeaItem },
    /// Removes the statement at `path`, its comments with it. Removing a load or excitation also
    /// removes the `include`s of it from the model's load cases.
    Remove { path: Vec<FeaStep> },
    /// Sets `key = value` in the declaration at `path` (a mesh's element block, a material), or
    /// removes it when `value` is absent. `key` reaches into records: `["elastic",
    /// "youngs_modulus"]` is the modulus in a material's `elastic = { … }`, created when missing.
    Set {
        path: Vec<FeaStep>,
        key: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeaEditError(pub String);

impl std::fmt::Display for FeaEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FeaEditError {}

pub(crate) fn fail<T>(message: impl Into<String>) -> Result<T, FeaEditError> {
    Err(FeaEditError(message.into()))
}

/// Applies `edits` in order to the file at `path` (its extension picks `.fea` or `.module`) and
/// returns the new text. Each edit sees the text the previous one left.
pub fn apply_fea_edits(
    path: &str,
    source: &str,
    edits: &[FeaEdit],
) -> Result<String, FeaEditError> {
    let dialect = match Dialect::for_path(path) {
        Some(dialect @ (Dialect::Fea | Dialect::Module)) => dialect,
        _ => return fail(format!("{path} is not a .fea or .module file")),
    };
    let before = parse_source(dialect, source).diagnostics.len();
    let mut text = source.to_owned();
    for edit in edits {
        text = apply_one(dialect, &text, edit)?;
    }
    let after = parse_source(dialect, &text).diagnostics;
    if after.len() > before {
        let first = after.first().map(|d| d.message.clone()).unwrap_or_default();
        return fail(format!("the edit would not parse: {first}"));
    }
    Ok(text)
}

fn apply_one(dialect: Dialect, source: &str, edit: &FeaEdit) -> Result<String, FeaEditError> {
    let syntax = parse_source(dialect, source);
    let root = syntax.syntax();
    let edits: Vec<TextEdit> = match edit {
        FeaEdit::Upsert { parent, item } | FeaEdit::Ensure { parent, item } => {
            let block = locate::block_at(&root, parent)?;
            let text = print::item(dialect, item)?;
            let head = print::item_head(item);
            match locate::find_in(&block, &head) {
                Some(_) if matches!(edit, FeaEdit::Ensure { .. }) => return Ok(source.to_owned()),
                Some(existing) => vec![replace_statement(source, &existing, &text)],
                None => vec![insert_statement(source, &block, usize::MAX, &text)],
            }
        }
        FeaEdit::Remove { path } => {
            let statement = locate::node_at(&root, path)?;
            let mut out = vec![remove_statement(source, &statement)];
            out.extend(locate::includes_of(source, &statement, path));
            out
        }
        FeaEdit::Set { path, key, value } => {
            let node = locate::node_at(&root, path)?;
            if let Some(value) = value {
                print::check_value(dialect, value)?;
            }
            values::set(source, &node, key, value.as_deref())?
        }
    };
    apply_edits(source, &edits).map_err(|error| FeaEditError(error.to_string()))
}

/// Replaces a statement's text with `text`, its continuation lines at the statement's indentation.
fn replace_statement(source: &str, statement: &SyntaxNode, text: &str) -> TextEdit {
    let span = statement.trimmed_span();
    let indent = crate::edit::indentation_at(source, span.start).to_owned();
    let body = text
        .split('\n')
        .enumerate()
        .map(|(index, line)| {
            if index == 0 || line.is_empty() {
                line.to_owned()
            } else {
                format!("{indent}{line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    TextEdit::replace(span, body)
}

//! Completion after `material = ` in a part or assembly: the materials the file can name.
//!
//! The list has three groups, in this order:
//! 1. materials the file imports, by their local names;
//! 2. materials the project's `materials.module` declares that the file doesn't import yet;
//!    accepting one also adds the import ([`project::import_insertion`]);
//! 3. picker-library materials the module doesn't declare. Their detail says so, and accepting
//!    one writes the name only: the `cad.material.undeclared` quick fix then declares it in the
//!    module and imports it, as the material picker does.

use lsp_types::{
    CompletionItem, CompletionItemKind, CompletionItemLabelDetails, Documentation, MarkupContent,
    MarkupKind, Range, TextEdit,
};
use runmat_cad::model::materials::{self, project};
use runmat_language::shared::{read_module, SharedKind};
use std::collections::BTreeSet;

use super::DesignDocumentAnalysis;
use crate::core::position::offset_to_position;

fn markdown(value: String) -> Documentation {
    Documentation::MarkupContent(MarkupContent {
        kind: MarkupKind::Markdown,
        value,
    })
}

/// Whether the cursor is in the value of a `material` field, past `material = ` and any part
/// of a name typed so far.
fn after_material_field(before: &str) -> bool {
    let trimmed = before
        .trim_end_matches(|c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        .trim_end();
    trimmed
        .strip_suffix('=')
        .map(str::trim_end)
        .is_some_and(|head| {
            head.ends_with("material")
                && !head[..head.len() - "material".len()]
                    .ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
        })
}

impl DesignDocumentAnalysis {
    /// The materials after `material = ` ([`self`]); `None` anywhere else.
    pub(super) fn material_completions(&self, before: &str) -> Option<Vec<CompletionItem>> {
        if !after_material_field(before) {
            return None;
        }
        let path = self.uri.path();
        let source = self.source();
        let mut items = Vec::new();
        let mut named: BTreeSet<String> = BTreeSet::new();
        // 1. Imported.
        for (index, resolved) in &self.uses {
            if resolved.kind != "material" {
                continue;
            }
            let local = self.symbols.symbols[*index].name.clone();
            if !named.insert(local.clone()) {
                continue;
            }
            let mut doc = resolved.detail.join("\n");
            if doc.is_empty() {
                doc = format!("Declared in `{}`.", resolved.file);
            }
            items.push(CompletionItem {
                label: local,
                kind: Some(CompletionItemKind::CONSTANT),
                detail: Some(format!("imported from {}", resolved.file)),
                documentation: Some(markdown(doc)),
                sort_text: Some(format!("0{}", items.len())),
                ..CompletionItem::default()
            });
        }
        // 2. Declared in the project's module, not imported yet.
        let (module, module_text) = project::module_for(path, &self.files);
        let declared: Vec<_> = module_text
            .map(|t| read_module(t).declarations)
            .unwrap_or_default()
            .into_iter()
            .filter(|d| d.kind == SharedKind::Material)
            .collect();
        let from = project::import_path(path, &module);
        for decl in &declared {
            if !named.insert(decl.name.clone()) {
                continue;
            }
            let (at, inserted) = project::import_insertion(source, &decl.name, &from);
            let position = offset_to_position(source, at);
            items.push(CompletionItem {
                label: decl.name.clone(),
                kind: Some(CompletionItemKind::CONSTANT),
                detail: Some(format!("declared in {module}; adds the import")),
                documentation: decl.doc.clone().map(markdown),
                additional_text_edits: Some(vec![TextEdit {
                    range: Range::new(position, position),
                    new_text: inserted,
                }]),
                sort_text: Some(format!("1{}", decl.name)),
                ..CompletionItem::default()
            });
        }
        // 3. The picker library, marked: the quick fix declares the material.
        for library in materials::LIBRARY {
            let (label, density) = (library.label, library.mass_density);
            let name = materials::material_name(library.name);
            if named.contains(name) {
                continue;
            }
            items.push(CompletionItem {
                label: name.to_string(),
                label_details: Some(CompletionItemLabelDetails {
                    detail: None,
                    description: Some("library, not declared".into()),
                }),
                kind: Some(CompletionItemKind::VALUE),
                detail: Some(format!("{label}, {density} kg/m³ (library material)")),
                documentation: Some(markdown(format!(
                    "**{label}** is in the material library but not declared in `{module}`. \
                     After you pick it, the quick fix declares it there with its density \
                     ({density} kg/m³) and imports it."
                ))),
                sort_text: Some(format!("2{name}")),
                ..CompletionItem::default()
            });
        }
        Some(items)
    }
}

#[cfg(test)]
mod tests {
    use super::after_material_field;

    #[test]
    fn the_material_field_is_found_with_a_partial_name() {
        assert!(after_material_field("    output p = { material = "));
        assert!(after_material_field("material = alu"));
        assert!(after_material_field("{ body = b, material = material.st"));
        assert!(!after_material_field("raw_material = "));
        assert!(!after_material_field("material = \"Alu"));
        assert!(!after_material_field("density = "));
    }
}

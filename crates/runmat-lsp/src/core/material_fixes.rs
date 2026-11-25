//! The quick fix for a material no import declares (`cad.material.undeclared`): it adds the
//! material to the project's `materials.module` and imports it.
//!
//! The edits are the material picker's ([`runmat_cad::model::materials::project`]): the nearest
//! `materials.module` among the files the host supplied, or a new one beside the file. A library
//! material gets its label and density ([`runmat_cad::model::materials::declaration`]); any
//! other name gets an empty record for the person to fill in.

use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, CreateFile, Diagnostic,
    DocumentChangeOperation, DocumentChanges, NumberOrString, OneOf,
    OptionalVersionedTextDocumentIdentifier, Range, ResourceOp, TextDocumentEdit, TextEdit, Url,
    WorkspaceEdit,
};
use runmat_cad::model::materials::project::{self, MODULE};
use std::collections::BTreeMap;

use super::position::offset_to_position;

const CODE: &str = "cad.material.undeclared";

/// The quick fixes for the undeclared materials among `diagnostics` that touch `range`.
pub fn material_code_actions(
    uri: &Url,
    source: &str,
    files: &BTreeMap<String, String>,
    diagnostics: &[Diagnostic],
    range: Range,
) -> Vec<CodeActionOrCommand> {
    let mut actions = Vec::new();
    for diagnostic in diagnostics {
        if diagnostic.code != Some(NumberOrString::String(CODE.into()))
            || diagnostic.range.end < range.start
            || range.end < diagnostic.range.start
        {
            continue;
        }
        let Some(name) = undeclared_name(&diagnostic.message) else {
            continue;
        };
        if let Some(action) = fix(uri, source, files, diagnostic, &name) {
            actions.push(action);
        }
    }
    actions
}

/// The material a `cad.material.undeclared` message names: its first code span.
fn undeclared_name(message: &str) -> Option<String> {
    let start = message.find('`')? + 1;
    let len = message[start..].find('`')?;
    Some(message[start..start + len].to_owned())
}

fn fix(
    uri: &Url,
    source: &str,
    files: &BTreeMap<String, String>,
    diagnostic: &Diagnostic,
    name: &str,
) -> Option<CodeActionOrCommand> {
    let path = uri.path();
    let found = project::declaring(path, source, &[], files, name)?;
    let mut module_uri = uri.clone();
    module_uri.set_path(&found.module);
    let at = |text: &str, (offset, inserted): (usize, String)| {
        let position = offset_to_position(text, offset);
        TextEdit {
            range: Range::new(position, position),
            new_text: inserted,
        }
    };
    let edit_of = |uri: &Url, edit: TextEdit| {
        DocumentChangeOperation::Edit(TextDocumentEdit {
            text_document: OptionalVersionedTextDocumentIdentifier {
                uri: uri.clone(),
                version: None,
            },
            edits: vec![OneOf::Left(edit)],
        })
    };
    let mut operations = Vec::new();
    if found.module_text.is_none() {
        operations.push(DocumentChangeOperation::Op(ResourceOp::Create(
            CreateFile {
                uri: module_uri.clone(),
                options: None,
                annotation_id: None,
            },
        )));
    }
    if let Some(declaration) = found.declaration {
        let text = found.module_text.as_deref().unwrap_or("");
        operations.push(edit_of(&module_uri, at(text, declaration)));
    }
    operations.push(edit_of(uri, at(source, found.import)));
    Some(CodeActionOrCommand::CodeAction(CodeAction {
        title: format!("Add {name} to {MODULE} and import it"),
        kind: Some(CodeActionKind::QUICKFIX),
        diagnostics: Some(vec![diagnostic.clone()]),
        edit: Some(WorkspaceEdit {
            document_changes: Some(DocumentChanges::Operations(operations)),
            ..WorkspaceEdit::default()
        }),
        is_preferred: Some(true),
        ..CodeAction::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::Position;

    fn diagnostic(name: &str) -> Diagnostic {
        Diagnostic {
            range: Range::new(Position::new(3, 8), Position::new(3, 20)),
            code: Some(NumberOrString::String(CODE.into())),
            message: format!("material `{name}` is not declared: declare it in the project's `materials.module` and import it"),
            ..Diagnostic::default()
        }
    }

    fn edits(action: &CodeActionOrCommand) -> Vec<(String, String, Option<String>)> {
        let CodeActionOrCommand::CodeAction(action) = action else {
            panic!("an action")
        };
        let Some(DocumentChanges::Operations(ops)) = action
            .edit
            .as_ref()
            .and_then(|e| e.document_changes.clone())
        else {
            panic!("operations")
        };
        ops.into_iter()
            .map(|op| match op {
                DocumentChangeOperation::Op(ResourceOp::Create(c)) => {
                    ("create".into(), c.uri.path().to_owned(), None)
                }
                DocumentChangeOperation::Edit(e) => {
                    let OneOf::Left(edit) = &e.edits[0] else {
                        panic!("a text edit")
                    };
                    (
                        "edit".into(),
                        e.text_document.uri.path().to_owned(),
                        Some(edit.new_text.clone()),
                    )
                }
                other => panic!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn an_undeclared_material_is_added_to_the_project_module_and_imported() {
        let uri = Url::parse("file:///p/mech/bracket.part").unwrap();
        let source = "// A bracket.\npart bracket {\n    output b = {\n        material = material.steel_1018\n    }\n}\n";
        let mut files = BTreeMap::new();
        files.insert(
            "/p/materials.module".to_owned(),
            "material oak = { mass_density = 750 kg/m^3 }\n".to_owned(),
        );
        let range = Range::new(Position::new(3, 10), Position::new(3, 10));
        let actions =
            material_code_actions(&uri, source, &files, &[diagnostic("steel_1018")], range);
        assert_eq!(actions.len(), 1);
        assert_eq!(
            edits(&actions[0]),
            vec![
                (
                    "edit".to_owned(),
                    "/p/materials.module".to_owned(),
                    Some(
                        "\n/// Steel 1018\nmaterial steel_1018 = { mass_density = 7850 kg/m^3, color = \"#9ea3ab\", section_lining = steel }\n"
                            .to_owned()
                    )
                ),
                (
                    "edit".to_owned(),
                    "/p/mech/bracket.part".to_owned(),
                    Some("import { steel_1018 } from \"../materials.module\"\n".to_owned())
                ),
            ]
        );
        // A file that imports from the module already gets the name added to that import.
        let importing = format!("import {{ oak }} from \"../materials.module\"\n{source}");
        let actions =
            material_code_actions(&uri, &importing, &files, &[diagnostic("steel_1018")], range);
        assert_eq!(edits(&actions[0])[1].2.as_deref(), Some(", steel_1018"));
    }

    #[test]
    fn without_a_project_module_the_fix_creates_one_beside_the_file() {
        let uri = Url::parse("file:///p/block.part").unwrap();
        let source = "part block {\n}\n";
        let range = Range::new(Position::new(0, 0), Position::new(9, 0));
        let actions = material_code_actions(
            &uri,
            source,
            &BTreeMap::new(),
            &[diagnostic("unobtainium")],
            range,
        );
        assert_eq!(
            edits(&actions[0]),
            vec![
                ("create".to_owned(), "/p/materials.module".to_owned(), None),
                (
                    "edit".to_owned(),
                    "/p/materials.module".to_owned(),
                    Some("material unobtainium = {}\n".to_owned())
                ),
                (
                    "edit".to_owned(),
                    "/p/block.part".to_owned(),
                    Some("import { unobtainium } from \"./materials.module\"\n".to_owned())
                ),
            ]
        );
    }
}

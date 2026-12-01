//! The quick fix for an import whose local name an earlier import already gives
//! (`cad.import.duplicate`): two modules declare the same name, so the later import takes its
//! own local name (`import { steel as steel_shop } from "./shop.module"`). The alias is the one
//! the message states ([`runmat_cad::syntax::import_alias`]).
//!
//! The quick fix for an import of a name its module writes `private` (`` `oak` is private to
//! `/w/lib/shop.module` ``): export it, by removing `private` from the declaration in the module.

use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, Diagnostic, NumberOrString, Range, TextEdit,
    Url, WorkspaceEdit,
};
use std::collections::HashMap;

use super::position::{offset_to_position, position_to_offset};

/// The alias quick fixes for the duplicate imports among `diagnostics` that touch `range`.
pub fn import_code_actions(
    uri: &Url,
    source: &str,
    diagnostics: &[Diagnostic],
    range: Range,
) -> Vec<CodeActionOrCommand> {
    let code = NumberOrString::String(runmat_cad::syntax::DUPLICATE_IMPORT.into());
    let mut actions = Vec::new();
    for diagnostic in diagnostics {
        if diagnostic.code.as_ref() != Some(&code)
            || diagnostic.range.end < range.start
            || range.end < diagnostic.range.start
        {
            continue;
        }
        let Some((name, alias)) = name_and_alias(&diagnostic.message) else {
            continue;
        };
        let start = position_to_offset(source, &diagnostic.range.start);
        let end = position_to_offset(source, &diagnostic.range.end).min(source.len());
        let Some(at) = name_end(&source[start..end], &name) else {
            continue;
        };
        let position = offset_to_position(source, start + at);
        let edit = TextEdit {
            range: Range::new(position, position),
            new_text: format!(" as {alias}"),
        };
        actions.push(CodeActionOrCommand::CodeAction(CodeAction {
            title: format!("Import this `{name}` as `{alias}`"),
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: Some(vec![diagnostic.clone()]),
            edit: Some(WorkspaceEdit {
                changes: Some(HashMap::from([(uri.clone(), vec![edit])])),
                ..WorkspaceEdit::default()
            }),
            is_preferred: Some(true),
            ..CodeAction::default()
        }));
    }
    actions
}

/// The export quick fixes for imports of private names among `diagnostics` that touch `range`:
/// each removes `private` from the declaration in the module that `files` holds.
pub fn export_code_actions(
    uri: &Url,
    files: &std::collections::BTreeMap<String, String>,
    diagnostics: &[Diagnostic],
    range: Range,
) -> Vec<CodeActionOrCommand> {
    let mut actions = Vec::new();
    for diagnostic in diagnostics {
        if diagnostic.range.end < range.start || range.end < diagnostic.range.start {
            continue;
        }
        let Some((name, module)) = private_name(&diagnostic.message) else {
            continue;
        };
        let Some(text) = files.get(&module) else {
            continue;
        };
        let read = runmat_language::shared::read_module(text);
        let at = match read.declaration(&name) {
            Some(decl) if decl.private => decl.name_span.start,
            Some(_) => continue,
            None => match read
                .library_entries
                .iter()
                .any(|(_, n, p)| n == &name && *p)
            {
                // A library entry: its name is on the line that writes `private`.
                true => match text.find(&format!(" {name}")) {
                    Some(i) => i + 1,
                    None => continue,
                },
                false => continue,
            },
        };
        let line = text[..at].rfind('\n').map_or(0, |i| i + 1);
        let Some(word) = text[line..at].find("private ") else {
            continue;
        };
        let start = line + word;
        let end = start + "private ".len();
        let mut module_uri = uri.clone();
        module_uri.set_path(&module);
        let edit = TextEdit {
            range: Range::new(
                offset_to_position(text, start),
                offset_to_position(text, end),
            ),
            new_text: String::new(),
        };
        actions.push(CodeActionOrCommand::CodeAction(CodeAction {
            title: format!("Export `{name}` from {module}"),
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: Some(vec![diagnostic.clone()]),
            edit: Some(WorkspaceEdit {
                changes: Some(HashMap::from([(module_uri, vec![edit])])),
                ..WorkspaceEdit::default()
            }),
            is_preferred: Some(true),
            ..CodeAction::default()
        }));
    }
    actions
}

/// The name and module of `` `oak` is private to `/w/lib/shop.module` ``.
fn private_name(message: &str) -> Option<(String, String)> {
    let start = message.find('`')? + 1;
    let name = &message[start..start + message[start..].find('`')?];
    let marker = "` is private to `";
    let from = message.find(marker)? + marker.len();
    let module = &message[from..from + message[from..].find('`')?];
    Some((name.to_owned(), module.to_owned()))
}

/// The name a duplicate-import message names first and the alias its example import gives
/// (`` `steel` … `import { steel as steel_shop } from …` ``).
fn name_and_alias(message: &str) -> Option<(String, String)> {
    let start = message.find('`')? + 1;
    let name = &message[start..start + message[start..].find('`')?];
    let marker = format!("{{ {name} as ");
    let from = message.find(&marker)? + marker.len();
    let alias: String = message[from..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    (!alias.is_empty()).then(|| (name.to_owned(), alias))
}

/// The end of `name` as a whole word between the braces of the import `line`, when it has no
/// alias yet.
fn name_end(line: &str, name: &str) -> Option<usize> {
    let open = line.find('{')? + 1;
    let close = open + line[open..].find('}')?;
    let mut offset = open;
    for spec in line[open..close].split(',') {
        let trimmed = spec.trim();
        if trimmed == name {
            let lead = spec.len() - spec.trim_start().len();
            return Some(offset + lead + name.len());
        }
        offset += spec.len() + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::Position;

    #[test]
    fn a_duplicate_import_takes_the_alias_the_message_states() {
        let uri = Url::parse("file:///p/bracket.part").unwrap();
        let source = "import { steel } from \"./materials.module\"\nimport { oak, steel } from \"./lib/shop.module\"\n\npart bracket {}\n";
        let uses = vec![
            runmat_language::document::UseItem {
                symbol: Some((String::new(), "steel".into())),
                from: "./materials.module".into(),
                alias: None,
                revision: None,
                span: Default::default(),
            },
            runmat_language::document::UseItem {
                symbol: Some((String::new(), "steel".into())),
                from: "./lib/shop.module".into(),
                alias: None,
                revision: None,
                span: Default::default(),
            },
        ];
        let found = runmat_cad::syntax::duplicate_imports(&uses);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 1);
        let diagnostic = Diagnostic {
            range: Range::new(Position::new(1, 0), Position::new(1, 46)),
            code: Some(NumberOrString::String(
                runmat_cad::syntax::DUPLICATE_IMPORT.into(),
            )),
            message: found[0].1.clone(),
            ..Diagnostic::default()
        };
        let actions = import_code_actions(
            &uri,
            source,
            &[diagnostic],
            Range::new(Position::new(1, 3), Position::new(1, 3)),
        );
        assert_eq!(actions.len(), 1);
        let CodeActionOrCommand::CodeAction(action) = &actions[0] else {
            panic!("an action")
        };
        let edits = &action.edit.as_ref().unwrap().changes.as_ref().unwrap()[&uri];
        assert_eq!(edits[0].new_text, " as steel_shop");
        assert_eq!(edits[0].range.start, Position::new(1, 19));
    }

    #[test]
    fn an_import_of_a_private_name_offers_to_export_it() {
        let module = "/w/lib/shop.module";
        let text = "material pine = { mass_density = 500 kg/m^3 }\nprivate material oak = { mass_density = 700 kg/m^3 }\n";
        let files = std::collections::BTreeMap::from([(module.to_owned(), text.to_owned())]);
        let uri = Url::parse("file:///w/plate.part").unwrap();
        let diagnostic = Diagnostic {
            range: Range::new(Default::default(), Default::default()),
            message: format!("`oak` is private to `{module}`; only that module uses it"),
            ..Diagnostic::default()
        };
        let actions = export_code_actions(&uri, &files, &[diagnostic], Range::default());
        let [CodeActionOrCommand::CodeAction(action)] = actions.as_slice() else {
            panic!("{actions:?}");
        };
        assert_eq!(action.title, format!("Export `oak` from {module}"));
        let changes = action.edit.as_ref().unwrap().changes.as_ref().unwrap();
        let (target, edits) = changes.iter().next().unwrap();
        assert_eq!(target.path(), module);
        assert_eq!(edits[0].new_text, "");
        assert_eq!(edits[0].range.start, lsp_types::Position::new(1, 0));
        assert_eq!(edits[0].range.end, lsp_types::Position::new(1, 8));
    }
}

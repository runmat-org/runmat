//! The quick fix for an import whose local name an earlier import already gives
//! (`cad.import.duplicate`): two modules declare the same name, so the later import takes its
//! own local name (`import { steel as steel_shop } from "./shop.module"`). The alias is the one
//! the message states ([`runmat_cad::syntax::import_alias`]).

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
}

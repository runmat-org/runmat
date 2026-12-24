//! How a printed file writes the `from` of each design it names: with the design's file
//! ([`file_text`]), or, while an edit prints, as the edited source already writes it
//! ([`with_written_froms`]), so statements the edit leaves alone keep their text.

use super::{folder_of, module_text, references, relative, ModuleScope};
use runmat_language::semantic::workspace_path::host_root_len;
use std::collections::BTreeMap;

/// How the file `doc` names the design file `file` on a `from`: `None` in its own folder, its
/// package (`hardware`) when it sits in a `+pkg` folder `doc` can reach, else its path relative
/// to `doc`'s folder (`./cabin/seat.part`, `../wing/spar.part`).
pub fn file_text(doc: &str, file: &str) -> Option<String> {
    match module_text(doc, file)? {
        package if !package.starts_with('.') => Some(package),
        _ => Some(relative(folder_of(doc), file)),
    }
}

thread_local! {
    /// While an edit prints ([`with_written_froms`]): how the edited source names each design
    /// file (`None` for no `from`), so statements the edit leaves alone print as written.
    static WRITTEN_FROMS: std::cell::RefCell<Option<BTreeMap<String, Option<String>>>> =
        const { std::cell::RefCell::new(None) };
}

/// How `source` (the file `doc`) names each design file it reaches: its `from` as written, or
/// `None` where it writes none. Designs that do not resolve through `scope` are left out.
pub fn written_froms(
    grammar: &runmat_language::document::DocumentGrammar,
    doc: &str,
    source: &str,
    scope: &ModuleScope,
) -> BTreeMap<String, Option<String>> {
    // An empty scope leaves every symbol as written.
    let cad = crate::syntax::value::CadValues;
    let drawing = crate::syntax::sheet_values::SheetValues(&cad);
    let values: &dyn runmat_language::json::ValueSyntax =
        if grammar.dialect == runmat_language::Dialect::Drawing {
            &drawing
        } else {
            &cad
        };
    let unbound = runmat_language::document::parse_document(grammar, doc, source, values);
    let mut out = BTreeMap::new();
    for r in references(&unbound.json) {
        if let Ok(file) = scope.locate(doc, &r.kind, &r.name, r.from.as_deref()) {
            out.entry(file).or_insert(r.from);
        }
    }
    out
}

/// Runs `print` with designs named as `froms` says (from [`written_froms`]); any other design
/// prints with its file ([`file_text`]).
pub fn with_written_froms<R>(
    froms: BTreeMap<String, Option<String>>,
    print: impl FnOnce() -> R,
) -> R {
    WRITTEN_FROMS.with(|cell| *cell.borrow_mut() = Some(froms));
    let out = print();
    WRITTEN_FROMS.with(|cell| *cell.borrow_mut() = None);
    out
}

/// The `from` to print for `file` in `doc`: as the edited source writes it, else its file.
pub(super) fn from_text(doc: &str, file: &str) -> Option<String> {
    let written = WRITTEN_FROMS.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|froms| froms.get(file).cloned())
    });
    written.unwrap_or_else(|| file_text(doc, file))
}

/// The path an import names the design file `file` by in `doc`: as the edited source writes it
/// when that is a path, else relative to `doc`'s folder (`./arm.part`, `../wing/spar.part`).
pub fn import_path(doc: &str, file: &str) -> String {
    let written = WRITTEN_FROMS.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|froms| froms.get(file).cloned())
            .flatten()
    });
    match written {
        Some(from) if from.starts_with('.') || host_root_len(&from) > 0 => from,
        _ => relative(folder_of(doc), file),
    }
}

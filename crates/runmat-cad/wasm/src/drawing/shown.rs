//! What is wrong with the parts and assemblies a drawing shows, as the drawing's own problems.
//!
//! Each names the file that has it (`path`), so an editor can open that file. A part has one for
//! each table and file it can't read, and one for its other errors. All are errors: a sheet can
//! look finished and have a wrong thickness or an empty view.

use crate::runtime::{resolve_path, table_faults, workspace_file, Diagnostic, Files};
use runmat_cad::drawing::{DrawingDocument, TableKind, View};
use runmat_cad::model::{library, FeatureKind, PartDocument};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// A table a shown part takes its sizes from can't be read. An export of the drawing stops.
pub const TABLE_UNREAD: &str = "cad.xref.table_unread";
/// Another file a shown model is built from can't be read.
pub const FILE_UNREAD: &str = "cad.xref.file_unread";
/// A shown model has other errors.
pub const BROKEN: &str = "cad.xref.publisher_broken";
/// The model a view names isn't there.
pub const UNKNOWN_FILE: &str = "cad.xref.unknown_file";

/// The key of [`Unread`] in a drawing's compile answer, there only when a table can't be read.
pub(super) const UNREAD_TABLES: &str = "unreadTables";

/// The end of a [`TABLE_UNREAD`] message.
const WRONG_DIMENSIONS: &str = ". This drawing may show wrong dimensions.";

/// What a drawing says about each model an assembly it shows is made of.
#[derive(Default)]
pub struct Parts {
    /// Each placed occurrence's path, and the file it places. A suppressed one isn't placed.
    pub placed: Vec<(String, String)>,
    /// The regenerated parts, by file.
    pub documents: BTreeMap<String, PartDocument>,
    /// The errors of those parts, by file.
    pub errors: BTreeMap<String, Vec<Diagnostic>>,
    /// The definitions placed without their model, by file, with the reason.
    pub unbuilt: BTreeMap<String, String>,
}

/// The sheets each file is drawn on, by file.
type Sheets = BTreeMap<String, BTreeSet<String>>;

/// The sheets that show the view named `view`: its own, and those of the tables of its sizes.
fn sheets_of<'a>(document: &'a DrawingDocument, view: &'a View) -> impl Iterator<Item = &'a str> {
    let tables = document.tables.iter().filter(|table| match &table.kind {
        TableKind::Hole { view: of, .. }
        | TableKind::Bend { view: of }
        | TableKind::Weld { view: of }
        | TableKind::CutList { view: of } => *of == view.name,
        TableKind::Bom { .. } | TableKind::Revision { .. } | TableKind::Notes { .. } => false,
    });
    std::iter::once(view.sheet.as_str()).chain(tables.map(|table| table.sheet.as_str()))
}

/// Where `document` shows what the assembly `model` places: an occurrence that every view leaves
/// out (`exclude`) isn't shown.
fn placed_on(document: &DrawingDocument, model: &str, parts: &Parts) -> Sheets {
    let mut out = Sheets::new();
    for view in document
        .views
        .iter()
        .filter(|v| v.model.file.as_str() == model)
    {
        let excluded: Vec<String> = view.exclude.iter().map(|x| x.to_string()).collect();
        for (at, file) in &parts.placed {
            if excluded.iter().any(|x| super::is_under(at, x)) {
                continue;
            }
            let sheets = out.entry(file.clone()).or_default();
            sheets.extend(sheets_of(document, view).map(str::to_owned));
        }
    }
    out
}

/// The tables that can't be read, for each sheet that shows a part with sizes from one: what
/// stops the sheet's export.
#[derive(Default)]
pub(super) struct Unread(BTreeMap<String, BTreeSet<String>>);

impl Unread {
    fn add(&mut self, sheets: &BTreeSet<String>, faults: &[String]) {
        if faults.is_empty() {
            return;
        }
        for sheet in sheets {
            let said = self.0.entry(sheet.clone()).or_default();
            said.extend(faults.iter().cloned());
        }
    }

    /// `{ <sheet>: [<table and part>] }`, or `None` when every table is read.
    pub(super) fn json(&self) -> Option<Value> {
        (!self.0.is_empty()).then(|| json!(self.0))
    }
}

/// The last component of `path`.
fn name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn error(code: &str, path: &str, message: String) -> Diagnostic {
    Diagnostic {
        code: code.into(),
        path: path.to_owned(),
        start: 0,
        end: 0,
        severity: "error".into(),
        message,
    }
}

fn file_unread(path: &str, file: &str) -> Diagnostic {
    let message = format!("{} can't read {file}. Some views may be empty.", name(path));
    error(FILE_UNREAD, path, message)
}

/// The model `file` a view of the drawing at `path` names isn't in the workspace.
pub(super) fn unknown_file(path: &str, file: &str) -> Diagnostic {
    error(
        UNKNOWN_FILE,
        path,
        format!("{file} isn't in the workspace, so its views are empty"),
    )
}

/// The model `file` at `path` has a syntax error, the first of `found`.
pub(super) fn not_compiled(path: &str, file: &str, found: Vec<Diagnostic>) -> Diagnostic {
    let first = found
        .into_iter()
        .find(|d| d.severity == "error")
        .unwrap_or_else(|| error(BROKEN, path, "it can't be read".into()));
    Diagnostic {
        code: BROKEN.into(),
        message: format!(
            "{file} doesn't compile, so its views are empty: {}",
            first.message
        ),
        ..first
    }
}

/// `errors` (at least one, all of the file at `path`) as one problem, at the first of them.
fn broken(path: &str, file: &str, text: Option<&String>, errors: &[&Diagnostic]) -> Diagnostic {
    let first = errors[0];
    let line = text
        .filter(|_| first.end > 0)
        .map(|text| {
            let line = crate::exchange::line_of(text, first.start as u32);
            format!(", on line {line}")
        })
        .unwrap_or_default();
    Diagnostic {
        start: first.start,
        end: first.end,
        ..error(
            BROKEN,
            path,
            format!(
                "{file} has {} error{}, so its views leave out what didn't build; the first{line}: {}",
                errors.len(),
                if errors.len() == 1 { "" } else { "s" },
                first.message
            ),
        )
    }
}

/// The problems of the part at `path`, which `document`'s views name `file`. Its tables that
/// can't be read go to `unread` too.
pub(super) fn part(
    document: &DrawingDocument,
    path: &str,
    file: &str,
    part: &PartDocument,
    found: &[Diagnostic],
    files: &Files,
    unread: &mut Unread,
) -> Vec<Diagnostic> {
    let views = document
        .views
        .iter()
        .filter(|v| v.model.file.as_str() == file);
    let sheets = views
        .flat_map(|v| sheets_of(document, v))
        .map(str::to_owned)
        .collect();
    let faults = table_faults(path, part, files);
    unread.add(&sheets, &faults);
    part_problems(path, file, part, faults, found, files)
}

/// The problems of the part at `path`, named `file` in the messages: `faults`, its tables that
/// can't be read, the files it can't read, then `found`, what else its regeneration reports.
fn part_problems(
    path: &str,
    file: &str,
    document: &PartDocument,
    faults: Vec<String>,
    found: &[Diagnostic],
    files: &Files,
) -> Vec<Diagnostic> {
    let mut out: Vec<Diagnostic> = faults
        .into_iter()
        .map(|fault| error(TABLE_UNREAD, path, fault + WRONG_DIMENSIONS))
        .collect();
    let mut errors: Vec<&Diagnostic> = found.iter().filter(|d| d.severity == "error").collect();
    if errors.is_empty() {
        return out;
    }
    let missing = |file: &&str| workspace_file(path, file, files).is_none();
    let steps: BTreeSet<&str> = document
        .features
        .iter()
        .filter_map(|f| match &f.kind {
            FeatureKind::Import(import) => Some(import.source.as_str()),
            _ => None,
        })
        .filter(missing)
        // The kernel's host can find a STEP file another way: then nothing fails on it.
        .filter(|source| errors.iter().any(|e| e.message.contains(source)))
        .collect();
    let library = library::files(document);
    let library: BTreeSet<&str> = library.iter().map(String::as_str).filter(missing).collect();
    errors.retain(|e| {
        !steps.iter().any(|source| e.message.contains(source))
            && (library.is_empty() || !e.message.contains(library::NOT_READ))
    });
    out.extend(steps.union(&library).map(|file| file_unread(path, file)));
    if !errors.is_empty() {
        out.push(broken(path, file, files.get(path), &errors));
    }
    out
}

/// The problems of the assembly at `path`, which `document`'s views name `file`: those of each
/// part of it a view shows, the files it can't read, and its own errors among `found`. Tables
/// that can't be read go to `unread` too.
pub(super) fn assembly(
    document: &DrawingDocument,
    path: &str,
    file: &str,
    parts: &Parts,
    found: &[Diagnostic],
    files: &Files,
    unread: &mut Unread,
) -> Vec<Diagnostic> {
    let shown = placed_on(document, file, parts);
    let mut out = Vec::new();
    for (at, document) in &parts.documents {
        let Some(sheets) = shown.get(at) else {
            continue;
        };
        let faults = table_faults(at, document, files);
        unread.add(sheets, &faults);
        let errors = parts.errors.get(at).map(Vec::as_slice).unwrap_or_default();
        out.extend(part_problems(at, name(at), document, faults, errors, files));
    }
    let mut left_out = Vec::new();
    for (at, reason) in &parts.unbuilt {
        left_out.push(at.as_str());
        if !shown.contains_key(at) {
            continue;
        }
        if !files.contains_key(&resolve_path(path, at, files)) {
            out.push(file_unread(path, name(at)));
        } else if !found.iter().any(|d| d.severity == "error" && d.path == *at) {
            // A board drawn as its box, which the assembly itself only warns of.
            out.push(Diagnostic {
                severity: "warning".into(),
                ..error(BROKEN, path, reason.clone())
            });
        }
    }
    // What the assembly says of its parts is above, each at its own file.
    let own = |d: &&Diagnostic| {
        d.severity == "error"
            && (shown.contains_key(&d.path) || !parts.unbuilt.contains_key(&d.path))
            && !(d.path == path
                && parts
                    .errors
                    .keys()
                    .map(String::as_str)
                    .chain(left_out.iter().copied())
                    .any(|part| d.message.contains(part)))
    };
    let mut by_file: BTreeMap<&str, Vec<&Diagnostic>> = BTreeMap::new();
    for d in found.iter().filter(own) {
        by_file.entry(&d.path).or_default().push(d);
    }
    for (at, errors) in by_file {
        let file = if at == path { file } else { name(at) };
        out.push(broken(at, file, files.get(at), &errors));
    }
    out
}

/// `problems` with what makes the others first, each once: a drawing can show a part by itself
/// and in an assembly.
pub(super) fn ordered(problems: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let rank = |d: &Diagnostic| match d.code.as_str() {
        UNKNOWN_FILE => 0,
        TABLE_UNREAD => 1,
        FILE_UNREAD => 2,
        _ => 3,
    };
    let mut out: Vec<Diagnostic> = Vec::new();
    for problem in problems {
        if !out.contains(&problem) {
            out.push(problem);
        }
    }
    out.sort_by_key(rank);
    out
}

/// Why `sheet` of a drawing can't be exported, from the drawing's compile answer: the tables the
/// parts on it take their sizes from that can't be read. `None` when all are read.
pub fn export_refusal(compiled: &Value, sheet: &str) -> Option<String> {
    let faults = compiled[UNREAD_TABLES][sheet].as_array()?;
    crate::exchange::notes::refusal(faults.iter().filter_map(Value::as_str))
}

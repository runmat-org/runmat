//! The document runtime: what the Desktop and the browser call to open, check and edit a
//! circuit's files.
//!
//! A circuit is two source files, the schematic (`io.circuit`) and its board
//! (`io.circuit.layout`), plus the lock that pins auto-annotated designators
//! (`io.circuit.lock`, [`LockSection`] text). Either source opens the same design:
//! - a layout imports its schematic: `import { io } from "./io.circuit"`;
//! - a schematic's board is the sibling `<stem>.circuit.layout`.
//!
//! The caller reads files; the runtime never touches a file system. [`dependencies`] lists
//! what a source needs, the caller reads those files (and theirs) into a [`Files`] map, and
//! [`compile`], [`review`] and [`edit`] take the map. An edit returns each changed file's
//! new text with the minimal text edits that make it (byte offsets converted to UTF-16 code
//! units, as editors count them).
//!
//! Errors are [`Diagnostic`]s with the file they belong to. Nothing falls back silently: a
//! file that can't be read or doesn't compile is an error the caller shows.

use crate::board_rules::{BoardGraph, BoardRules};
use crate::drc::Drc;
use crate::eco::{self, ApplyOptions, ComparatorOptions, Difference, EcoPlan, Schematic, Status};
use crate::elab::{elaborate, ElabOptions, Netlist};
use crate::erc::{self, ErcOptions};
use crate::ids::{fnv128, DerivedUuids, LockSection};
use crate::index::{add_board, add_eco, build_index, eco_index, CircuitIndex, EcoIndex};
use crate::ir::Design;
use crate::layout::{Board, ItemId, Side};
use crate::library::Pool;
use crate::review::{self, ReviewOptions};
use crate::room_formats::RoomFormatOptions;
use crate::syntax::board::{parse_board, ParsedBoard};
use crate::syntax::board_edit::{self, BoardEdit, EditFailure, SourceChange};
use crate::syntax::circuit_edit::diff_circuit;
use crate::syntax::{parse_circuit, resolve_uses};
use crate::zone::fill_zones;
use runmat_language::edit::TextEdit;
use runmat_language::{parse_source, Dialect, FeaSyntaxDiagnostic};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

mod annotate;
mod autoroute;
mod board_study;
mod component_cmds;
mod context_edit;
mod coupled;
pub mod delta;
mod edit;
mod edit_form;
pub(crate) mod flex_edit;
mod fabrication;
mod kicad;
mod library_edit;
mod net_length;
mod placement;
mod rule_edit;
mod picks;
pub mod libraries;
pub mod modules;
pub mod values;
mod rules;
mod schematic_edit;
mod set_property;
mod session;
mod sim_edit;
mod stitch;
mod teardrops;
pub use edit::*;
use edit::{board_edit, failure};
pub use edit_form::{edit_form, EditForm};
pub use fabrication::*;
pub use kicad::*;
pub use rules::*;
pub use session::{Session, SessionTimings, Since};

pub const CIRCUIT_SUFFIX: &str = ".circuit";
pub const LAYOUT_SUFFIX: &str = ".circuit.layout";
pub const LOCK_SUFFIX: &str = ".circuit.lock";
/// A module: shared declarations, such as library footprints, symbols and parts.
pub const MODULE_SUFFIX: &str = ".module";

/// Workspace path → file text: the files a source needs, as the caller read them.
pub type Files = BTreeMap<String, String>;

/// A problem in one file, at a UTF-16 range.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub path: String,
    pub start: usize,
    pub end: usize,
    /// `error`, `warning` or `info`.
    pub severity: String,
    pub message: String,
    /// What raised it, when a rule has a code (`circuit.value.unit`: a value's unit measures
    /// something other than what its field needs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl Diagnostic {
    fn error(
        code: &str,
        path: &str,
        text: Option<&str>,
        start: usize,
        end: usize,
        message: String,
    ) -> Self {
        let (start, end) = match text {
            Some(t) => (utf16_offset(t, start), utf16_offset(t, end)),
            None => (0, 0),
        };
        Diagnostic {
            path: path.to_owned(),
            start,
            end,
            severity: "error".into(),
            message,
            code: Some(code.to_string()),
        }
    }

    fn syntax(path: &str, text: &str, d: &FeaSyntaxDiagnostic) -> Self {
        Self::error(
            d.stable_code(),
            path,
            Some(text),
            d.span.start,
            d.span.end,
            d.message.clone(),
        )
    }
}

/// The byte offset `at` of `text` in UTF-16 code units.
pub fn utf16_offset(text: &str, at: usize) -> usize {
    let at = at.min(text.len());
    let head = &text[..floor_char(text, at)];
    if head.is_ascii() {
        head.len()
    } else {
        head.encode_utf16().count()
    }
}

fn floor_char(text: &str, mut at: usize) -> usize {
    while at > 0 && !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

/// One text edit in UTF-16 code units.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Utf16Edit {
    pub start: usize,
    pub end: usize,
    pub text: String,
}

/// A changed file: its new text and the edits from the old text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChange {
    pub path: String,
    pub text: String,
    pub edits: Vec<Utf16Edit>,
    /// The minimal edits did not reproduce the model, so the file was reprinted whole.
    pub reprinted: bool,
}

fn file_change(path: &str, old: &str, change: SourceChange) -> FileChange {
    // Offsets are the old text's, in source order; an insertion comes before a removal that
    // starts at the same place, so applying them from the last to the first gives the new text.
    let mut edits: Vec<Utf16Edit> = change
        .edits
        .iter()
        .map(|e: &TextEdit| Utf16Edit {
            start: utf16_offset(old, e.span.start),
            end: utf16_offset(old, e.span.end),
            text: e.text.clone(),
        })
        .collect();
    edits.sort_by_key(|e| (e.start, e.end));
    FileChange {
        path: path.to_owned(),
        text: change.source,
        edits,
        reprinted: change.reprinted,
    }
}

/* ------------------------------------------------------------------------------------------------
 * Paths
 * --------------------------------------------------------------------------------------------- */

/// `from` resolved against the folder of `base` (a file path), shared with every design file type.
pub use runmat_language::semantic::workspace_path::resolve_path;

pub fn is_layout(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(LAYOUT_SUFFIX)
}

/// Whether `path` is a `.module` file.
pub fn is_module(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(MODULE_SUFFIX)
}

/// `io.circuit` → `io.circuit.layout`.
pub fn layout_path_for(circuit: &str) -> String {
    format!("{}{LAYOUT_SUFFIX}", stem(circuit))
}

/// The board command that starts a circuit's board: Outline on a circuit with no layout writes
/// the circuit's first `.circuit.layout` with the outline in it.
pub(super) const STARTS_BOARD: &str = "board.outline";

/// The layout a circuit's first board starts from: the import of the circuit it lays out (the
/// sibling `.circuit` file of `layout_path`) and an empty board.
pub(super) fn starter_layout(layout_path: &str, circuit_name: &str) -> String {
    let file = layout_path.rsplit('/').next().unwrap_or(layout_path);
    let circuit_file = file.strip_suffix(".layout").unwrap_or(file);
    let name = if runmat_language::json::is_identifier(circuit_name) {
        circuit_name.to_owned()
    } else {
        runmat_language::json::quote(circuit_name)
    };
    format!(
        "import {{ {name} }} from {}\n\nlayout {name} {{\n    circuit = {name}\n}}\n",
        runmat_language::json::quote(&format!("./{circuit_file}"))
    )
}

/// Runs `run` with the starter layout beside the circuit, then turns the layout's change into
/// the creation of that file: its whole text, written as a new file the host refuses to
/// overwrite.
pub(super) fn with_starter_layout<F>(
    files: &Files,
    layout_path: &str,
    circuit_name: &str,
    run: F,
) -> Result<EditOutput, EditError>
where
    F: FnOnce(&Files) -> Result<EditOutput, EditError>,
{
    let mut with_layout = files.clone();
    with_layout.insert(
        layout_path.to_owned(),
        starter_layout(layout_path, circuit_name),
    );
    let mut out = run(&with_layout)?;
    for change in out.files.iter_mut().filter(|c| c.path == layout_path) {
        change.edits = vec![Utf16Edit {
            start: 0,
            end: 0,
            text: change.text.clone(),
        }];
        change.reprinted = true;
    }
    Ok(out)
}

/// `io.circuit` → `io.circuit.lock`.
pub fn lock_path_for(circuit: &str) -> String {
    format!("{}{LOCK_SUFFIX}", stem(circuit))
}

fn stem(circuit: &str) -> &str {
    let lower = circuit.to_ascii_lowercase();
    if lower.ends_with(CIRCUIT_SUFFIX) {
        &circuit[..circuit.len() - CIRCUIT_SUFFIX.len()]
    } else {
        circuit
    }
}

/// The imports at the head of a source, read without parsing the rest (a 10 MB layout's head is
/// a few lines). Each name's kind is empty: the file it names declares it.
fn head_uses(dialect: Dialect, text: &str) -> Vec<runmat_language::document::UseItem> {
    let mut end = 0;
    for line in text.split_inclusive('\n') {
        let t = line.trim_start();
        let first = t.split_whitespace().next().unwrap_or("");
        if !(t.is_empty()
            || t.starts_with("//")
            || matches!(first, "use" | "runmat" | "std" | "import"))
        {
            break;
        }
        end += line.len();
    }
    let syntax = parse_source(dialect, &text[..end]);
    syntax
        .file()
        .items()
        .into_iter()
        .filter_map(|item| match item {
            runmat_language::ast::Item::Import(i) => crate::syntax::board::import_uses(&i).ok(),
            _ => None,
        })
        .flatten()
        .collect()
}

/// A layout's `circuit = <name>` field, by a line scan of `text` (a board file is large, and
/// this runs before every compile): the first line that is the field.
fn circuit_field(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let rest = line
            .trim_start()
            .strip_prefix(crate::syntax::layout::words::CIRCUIT)?
            .trim_start()
            .strip_prefix('=')?
            .trim();
        let name = match rest.strip_prefix('"') {
            Some(quoted) => quoted.strip_suffix('"')?,
            None => rest,
        };
        (!name.is_empty()).then(|| name.to_owned())
    })
}

/// A layout's import of its circuit: the import that gives the name its `circuit = <name>`
/// field names.
fn layout_use<'u>(
    uses: &'u [runmat_language::document::UseItem],
    text: &str,
) -> Option<&'u runmat_language::document::UseItem> {
    let name = circuit_field(text)?;
    uses.iter().find(|u| {
        u.alias
            .as_deref()
            .or(u.symbol.as_ref().map(|(_, n)| n.as_str()))
            == Some(name.as_str())
    })
}

/// The circuit file a layout lays out: the file its circuit's import names, or the `.circuit`
/// file in the imported folder that declares the circuit, among `files`. `None` without the
/// `circuit` field or its import.
fn layout_circuit(
    path: &str,
    text: &str,
    uses: &[runmat_language::document::UseItem],
    files: &Files,
) -> Option<Result<String, String>> {
    let u = layout_use(uses, text)?;
    let (_, name) = u.symbol.as_ref()?;
    Some(modules::locate(path, "circuit", name, &u.from, files))
}

/// The files `path` needs, beyond itself: for a layout, the folder its circuit is named in
/// (written `<folder>/`, for the host to list); for a circuit, the folders and files its imports
/// name, its lock and its sibling layout. The caller reads each that exists (each file of a
/// listed folder) and asks again for each file it read, until nothing is new; a circuit read
/// that way names its own lock.
pub fn dependencies(path: &str, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    if is_layout(path) {
        if let Some(u) = layout_use(&head_uses(Dialect::CircuitLayout, text), text) {
            out.extend(modules::folder_dependencies(path, &u.from));
        }
    } else if path.to_ascii_lowercase().ends_with(CIRCUIT_SUFFIX) || is_module(path) {
        let dialect = if is_module(path) {
            Dialect::Module
        } else {
            Dialect::Circuit
        };
        for u in head_uses(dialect, text) {
            if u.symbol.is_some() {
                out.extend(modules::folder_dependencies(path, &u.from));
            }
        }
        if !is_module(path) {
            out.push(lock_path_for(path));
            out.push(layout_path_for(path));
        }
        // The footprint files its `part` declarations open in place, and the libraries it uses.
        if let Some(design) = parse_circuit(path, text).design {
            out.extend(libraries::library_dependencies(path, &design));
            // The folders its computed values call functions from.
            if values::has_calls(&design) {
                out.extend(values::value_folders(path, &design));
            }
            for part in design
                .parts
                .values()
                .filter(|p| crate::library::catalog::is_footprint_file(&p.package))
            {
                out.push(resolve_path(path, &part.package));
            }
        }
        // The SPICE model libraries its simulation sections name, so a run has them.
        for lib in crate::syntax::simulation_spans::model_libraries(text) {
            out.push(resolve_path(path, &lib));
        }
    }
    out.sort();
    out.dedup();
    out.retain(|p| p != path);
    out
}

/// [`dependencies`] resolved among `files`, which hold the listed folders' files: each design an
/// import names becomes the `.circuit` file declaring it (a layout's circuit, a circuit's
/// sheets and sub-circuits), and the folder listings drop out. A name that doesn't resolve
/// adds nothing; the compile reports it.
pub fn dependency_files(path: &str, text: &str, files: &Files) -> Vec<String> {
    let mut out: Vec<String> = dependencies(path, text)
        .into_iter()
        .filter(|d| !d.ends_with('/'))
        .collect();
    let dialect = if is_layout(path) {
        Dialect::CircuitLayout
    } else if is_module(path) {
        Dialect::Module
    } else {
        Dialect::Circuit
    };
    for u in head_uses(dialect, text) {
        let Some((kind, name)) = &u.symbol else {
            continue;
        };
        if kind == "library" {
            continue;
        }
        let kind = if is_layout(path) { "circuit" } else { kind };
        if let Ok(file) = modules::locate(path, kind, name, &u.from, files) {
            out.push(file);
        }
    }
    out.sort();
    out.dedup();
    out.retain(|p| p != path);
    out
}

/* ------------------------------------------------------------------------------------------------
 * Loading a circuit and its board
 * --------------------------------------------------------------------------------------------- */

/// The part pool the runtime elaborates against: the built-in library plus the design's own
/// `part` declarations (a declared part replaces the built-in one of its MPN). Pools from
/// `use library` lines are resolved by the package system, which does not exist yet. A
/// declared part's footprint file is read from `files`, relative to the circuit.
fn pool(design: &Design, circuit_path: &str, files: &Files) -> Result<Pool, String> {
    let file = |p: &str| files.get(&resolve_path(circuit_path, p)).cloned();
    let declared = crate::library::catalog::Declared {
        footprints: Some(&design.footprints),
        symbols: Some(&design.symbols),
    };
    crate::library::catalog::pool_in(
        crate::fixture::standard_pool(),
        &design.parts,
        declared,
        &file,
    )
}

/// A library `.module` compiled on its own: its used libraries resolve and its declarations
/// pass the library checks. `None` when `path` isn't a library (or doesn't parse; the design
/// compile reports that).
fn compile_library(path: &str, text: &str, files: &Files) -> Option<CompileOutput> {
    if is_layout(path) {
        return None;
    }
    let own = parse_circuit(path, text).design.filter(|d| d.library)?;
    let mut diagnostics = Vec::new();
    match libraries::resolve(path, text, &own, files) {
        Ok((scope, _)) => {
            for message in libraries::library_findings(path, &own, &scope, files) {
                let at = finding_span(text, &message);
                diagnostics.push(Diagnostic::error(
                    "circuit.library.invalid",
                    path,
                    Some(text),
                    at.0,
                    at.1,
                    message,
                ));
            }
        }
        Err(e) => diagnostics.push(library_error(path, text, files, e)),
    }
    Some(CompileOutput {
        index: None,
        diagnostics,
    })
}

/// The declaration a library finding names (`footprint `x``, `part `X``), as a byte range of
/// `text`: its name where it is declared, else the file's start.
fn finding_span(text: &str, message: &str) -> (usize, usize) {
    let named = message.split('`').nth(1).unwrap_or("");
    let kind = message.split_whitespace().next().unwrap_or("");
    let written = if kind == "part" {
        format!("part \"{named}\"")
    } else {
        format!("{kind} {named}")
    };
    text.find(&written)
        .map(|i| (i, i + written.len()))
        .unwrap_or((0, 0))
}

/// A library error as a diagnostic in `path`: where it happened when that is `path`, else on
/// `path`'s first library import, naming the file it happened in.
fn library_error(path: &str, text: &str, files: &Files, e: libraries::LibraryError) -> Diagnostic {
    if e.file == path {
        return Diagnostic::error(
            "circuit.library.unresolved",
            path,
            Some(text),
            e.start,
            e.end,
            e.message,
        );
    }
    let _ = files;
    let at = text
        .find("use \"")
        .map(|i| (i, text[i..].find('\n').map_or(text.len(), |n| i + n)))
        .unwrap_or((0, 0));
    Diagnostic::error(
        "circuit.library.unresolved",
        path,
        Some(text),
        at.0,
        at.1,
        format!("{}: {}", e.file, e.message),
    )
}

struct Layout {
    path: String,
    text: String,
    parsed: ParsedBoard,
}

struct Project {
    circuit_path: String,
    circuit_text: String,
    /// The file's own design, before its imports bring sheets in.
    own: Design,
    design: Design,
    pool: Pool,
    lock: LockSection,
    lock_text: Option<String>,
    netlist: Netlist,
    layout: Option<Layout>,
}

impl Project {
    fn schematic(&self) -> Schematic<'_> {
        Schematic {
            design: &self.design,
            netlist: &self.netlist,
            pool: &self.pool,
            lock: &self.lock,
        }
    }

    fn board(&self) -> Option<&Board> {
        self.layout.as_ref().and_then(|l| l.parsed.board.as_ref())
    }

    fn layout_or_err(&self) -> Result<&Layout, String> {
        self.layout.as_ref().ok_or_else(|| {
            format!(
                "{} has no board yet (no {} next to it)",
                self.circuit_path,
                layout_path_for(&self.circuit_path)
            )
        })
    }
}

/// Options for one compile.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompileOptions {
    /// The variant to elaborate (the design's default when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// The comparator settings of a running Update board, over the board's saved ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eco: Option<EcoSettings>,
    /// Results of the `.m` calls computed values make, by call key, as the host ran them
    /// ([`values`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: values::Values,
}

/// A run's comparator settings: the difference types it ignores and the parameters it never
/// compares. Absent fields keep the board's saved settings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EcoSettings {
    /// Difference type id (`rooms`) → ignored.
    #[serde(default)]
    pub ignore: BTreeMap<String, bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignored_parameters: Option<Vec<String>>,
}

impl EcoSettings {
    /// The run settings a command's values carry (`ignore_rooms`, `ignored_parameters`).
    pub fn from_values(values: &serde_json::Map<String, Value>) -> Self {
        let mut s = EcoSettings::default();
        for d in Difference::ALL {
            if let Some(Value::Bool(on)) = values.get(&d.input_id()) {
                s.ignore.insert(difference_id(d), *on);
            }
        }
        if let Some(Value::Array(items)) = values.get("ignored_parameters") {
            s.ignored_parameters = Some(
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(str::to_owned)
                    .collect(),
            );
        }
        s
    }

    /// The saved settings with this run's over them.
    pub fn over(&self, saved: &ComparatorOptions) -> ComparatorOptions {
        let mut o = saved.clone();
        for d in Difference::ALL {
            if let Some(on) = self.ignore.get(&difference_id(d)) {
                o.set_ignore(d, *on);
            }
        }
        if let Some(names) = &self.ignored_parameters {
            o.ignored_parameters = names.iter().cloned().collect();
        }
        o
    }
}

/// `ignore_rooms` → `rooms`.
fn difference_id(d: Difference) -> String {
    d.as_str().to_owned()
}

fn load(
    path: &str,
    text: &str,
    files: &Files,
    options: &CompileOptions,
) -> Result<Project, Vec<Diagnostic>> {
    load_with(path, text, files, options, true)
}

/// The resolved design (with its imports brought in) and part pool of a `.circuit` or
/// `.circuit.layout`, for consumers such as circuit simulation.
pub fn design_and_pool(
    path: &str,
    text: &str,
    files: &Files,
    options: &CompileOptions,
) -> Result<(Design, Pool), Vec<Diagnostic>> {
    load(path, text, files, options).map(|p| (p.design, p.pool))
}

/// [`load`]; a circuit's sibling layout is read only when `read_layout` is set.
fn load_with(
    path: &str,
    text: &str,
    files: &Files,
    options: &CompileOptions,
    read_layout: bool,
) -> Result<Project, Vec<Diagnostic>> {
    let (circuit_path, layout) = if is_layout(path) {
        let parsed = parse_board(path, text);
        if !parsed.diagnostics.is_empty() {
            return Err(parsed
                .diagnostics
                .iter()
                .map(|d| Diagnostic::syntax(path, text, d))
                .collect());
        }
        let circuit = match layout_circuit(path, text, &parsed.uses, files) {
            Some(Ok(circuit)) => circuit,
            Some(Err(message)) => {
                let span = layout_use(&parsed.uses, text)
                    .map(|u| u.span)
                    .unwrap_or_default();
                return Err(vec![Diagnostic::error("circuit.layout.circuit_import", path, Some(text), span.start, span.end, message)]);
            }
            None => {
                return Err(vec![Diagnostic::error("circuit.layout.circuit_import", 
                    path,
                    Some(text),
                    0,
                    0,
                    "a layout imports its schematic and names it: `import { <circuit> } from \"./<circuit>.circuit\"`, then `circuit = <circuit>` in the layout"
                        .into(),
                )])
            }
        };
        (
            circuit,
            Some(Layout {
                path: path.to_owned(),
                text: text.to_owned(),
                parsed,
            }),
        )
    } else {
        let layout_path = layout_path_for(path);
        let layout = match files.get(&layout_path).filter(|_| read_layout) {
            Some(t) => {
                let parsed = parse_board(&layout_path, t);
                if !parsed.diagnostics.is_empty() {
                    return Err(parsed
                        .diagnostics
                        .iter()
                        .map(|d| Diagnostic::syntax(&layout_path, t, d))
                        .collect());
                }
                Some(Layout {
                    path: layout_path,
                    text: t.clone(),
                    parsed,
                })
            }
            None => None,
        };
        (path.to_owned(), layout)
    };
    let circuit_text = if circuit_path == path {
        text.to_owned()
    } else {
        files.get(&circuit_path).cloned().ok_or_else(|| {
            vec![Diagnostic::error(
                "circuit.file.unreadable",
                path,
                Some(text),
                0,
                0,
                format!("{circuit_path} can't be read; the layout's import names its circuit"),
            )]
        })?
    };
    let parsed = parse_circuit(&circuit_path, &circuit_text);
    let Some(mut own) = parsed.design else {
        return Err(parsed
            .diagnostics
            .iter()
            .map(|d| Diagnostic::syntax(&circuit_path, &circuit_text, d))
            .collect());
    };
    // Values computed by `.m` functions: filled from the host's results, or waiting for them.
    let filled = values::fill_values(&mut own, &circuit_path, files, &options.values);
    if !filled.pending.is_empty() || !filled.errors.is_empty() {
        let at = |k: &runmat_rules::SourceKey| (k.start as usize, k.end as usize);
        let mut out: Vec<Diagnostic> = filled
            .errors
            .iter()
            .map(|(k, m)| {
                Diagnostic::error(
                    "design.value.failed",
                    &circuit_path,
                    Some(&circuit_text),
                    at(k).0,
                    at(k).1,
                    m.clone(),
                )
            })
            .collect();
        if !filled.pending.is_empty() {
            let mut d = Diagnostic::error(
                "design.pending",
                &circuit_path,
                None,
                0,
                0,
                values::PENDING_VALUES.into(),
            );
            d.severity = "info".into();
            out.push(d);
        }
        return Err(out);
    }
    if own.library {
        return Err(vec![Diagnostic::error("circuit.module.no_circuit", 
            &circuit_path,
            Some(&circuit_text),
            0,
            0,
            format!("{circuit_path} is a module: it holds footprints, symbols and parts, and no circuit"),
        )]);
    }
    let mut design = match libraries::resolve(&circuit_path, &circuit_text, &own, files) {
        Ok((scope, _)) => scope,
        Err(e) => return Err(vec![library_error(&circuit_path, &circuit_text, files, e)]),
    };
    let mut used_errors: Vec<Diagnostic> = Vec::new();
    for (name, f) in &own.footprints {
        for message in crate::library::checks::footprint_findings(name, f) {
            let at = finding_span(&circuit_text, &message);
            used_errors.push(Diagnostic::error(
                "circuit.footprint.invalid",
                &circuit_path,
                Some(&circuit_text),
                at.0,
                at.1,
                message,
            ));
        }
    }
    let loader = |u: &crate::ir::CircuitUse| -> Result<Design, String> {
        let (kind, name) = u.symbol.as_ref().ok_or("a whole folder holds no design")?;
        let p = modules::locate(&circuit_path, kind, name, &u.from, files)?;
        parse_circuit(&p, &files[&p])
            .design
            .ok_or_else(|| format!("{p} has errors"))
    };
    if let Err(message) = resolve_uses(&mut design, &loader) {
        used_errors.push(Diagnostic::error(
            "circuit.library.unresolved",
            &circuit_path,
            Some(&circuit_text),
            0,
            0,
            message,
        ));
    }
    // A used file with errors is reported in that file.
    for u in &own.uses {
        let Some((kind, name)) = u.symbol.as_ref().filter(|(k, _)| k != "library") else {
            continue;
        };
        let Ok(p) = modules::locate(&circuit_path, kind, name, &u.from, files) else {
            continue;
        };
        if let Some(t) = files.get(&p) {
            used_errors.extend(
                parse_circuit(&p, t)
                    .diagnostics
                    .iter()
                    .map(|d| Diagnostic::syntax(&p, t, d)),
            );
        }
    }
    if !used_errors.is_empty() {
        return Err(used_errors);
    }
    let lock_path = lock_path_for(&circuit_path);
    let lock_text = files.get(&lock_path).cloned();
    let mut lock = match &lock_text {
        Some(t) => LockSection::from_text(t).map_err(|m| {
            vec![Diagnostic::error(
                "circuit.lock.invalid",
                &lock_path,
                Some(t),
                0,
                0,
                m,
            )]
        })?,
        None => LockSection::default(),
    };
    let pool = pool(&design, &circuit_path, files).map_err(|m| {
        vec![Diagnostic::error(
            "circuit.library.unresolved",
            &circuit_path,
            Some(&circuit_text),
            0,
            0,
            m,
        )]
    })?;
    let netlist = elaborate(
        &design,
        &pool,
        &ElabOptions {
            variant: options.variant.clone(),
        },
        Some(&lock),
    );
    lock.reconcile(
        &netlist.lock_items(),
        &mut DerivedUuids {
            namespace: fnv128(design.name.as_bytes()),
        },
    );
    Ok(Project {
        circuit_path,
        circuit_text,
        own,
        design,
        pool,
        lock,
        lock_text,
        netlist,
        layout,
    })
}

/* ------------------------------------------------------------------------------------------------
 * Compile
 * --------------------------------------------------------------------------------------------- */

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CompileOutput {
    /// The projection, when the files compile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<CircuitIndex>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiles the circuit `path` belongs to: the schematic's netlist, ERC and review, and the
/// board's DRC and both ECO directions when it has a board.
pub fn compile(path: &str, text: &str, files: &Files, options: &CompileOptions) -> CompileOutput {
    if let Some(out) = compile_library(path, text, files) {
        return out;
    }
    let project = match load(path, text, files, options) {
        Ok(p) => p,
        Err(diagnostics) => {
            return CompileOutput {
                index: None,
                diagnostics,
            }
        }
    };
    let mut erc = project.netlist.diagnostics.clone();
    erc.extend(erc::run(
        &project.netlist,
        &ErcOptions::for_design(&project.design, &project.netlist),
    ));
    let findings = review::run_all(&project.netlist, &project.pool, &ReviewOptions::default());
    let mut index = build_index(
        &project.design,
        &project.netlist,
        &project.pool,
        &erc,
        &findings,
        &project.lock,
    );
    values::note_files(&mut index, files);
    let mut diagnostics = Vec::new();
    if let Some(layout) = &project.layout {
        let mut board = layout
            .parsed
            .board
            .clone()
            .expect("a layout without errors has a board");
        let (mut rules, errors) = BoardRules::for_board(&board);
        for e in errors {
            diagnostics.push(Diagnostic::error(
                "circuit.board.rules",
                &layout.path,
                Some(&layout.text),
                0,
                0,
                format!("{e:?}"),
            ));
        }
        // The circuit's declared pairs: DRC checks their gap, coupling and skew.
        let pairs = coupled::pair_nets(&project, &board);
        rules.rebuild(&BoardGraph::new(&board, &pairs));
        let fills = fill_zones(&mut board, &rules, &pairs);
        let drc = Drc::run(&board, &rules, &pairs, &fills);
        add_board(&mut index, &board, &rules, &drc);
        let (forward, back) = plans(&project, &board, options.eco.as_ref());
        add_eco(&mut index, &forward, &back, &board);
    }
    CompileOutput {
        index: Some(index),
        diagnostics,
    }
}

/// What a language server shows as a file is typed: syntax and read errors, elaboration and
/// ERC findings at their source ranges, and the schematic's projection (design review
/// findings are in it, under `review`). Zone fill and DRC
/// stay with [`compile`] and the board view; a layout's board rules are still checked.
/// Every diagnostic is in `path`'s own file (findings elsewhere are left to that file).
pub fn check(path: &str, text: &str, files: &Files, options: &CompileOptions) -> CompileOutput {
    if let Some(out) = compile_library(path, text, files) {
        return out;
    }
    let project = match load(path, text, files, options) {
        Ok(p) => p,
        Err(diagnostics) => {
            return CompileOutput {
                index: None,
                diagnostics,
            }
        }
    };
    let mut erc = project.netlist.diagnostics.clone();
    erc.extend(erc::run(
        &project.netlist,
        &ErcOptions::for_design(&project.design, &project.netlist),
    ));
    let findings = review::run_all(&project.netlist, &project.pool, &ReviewOptions::default());
    let mut index = build_index(
        &project.design,
        &project.netlist,
        &project.pool,
        &erc,
        &findings,
        &project.lock,
    );
    values::note_files(&mut index, files);
    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    for finding in &erc {
        if finding.source.file != path {
            continue;
        }
        let severity = match finding.severity {
            crate::elab::Severity::Error => "error",
            crate::elab::Severity::Warning => "warning",
            crate::elab::Severity::Info => "info",
        };
        diagnostics.push(Diagnostic {
            path: path.to_owned(),
            start: utf16_offset(text, finding.source.start as usize),
            end: utf16_offset(text, finding.source.end as usize),
            severity: severity.into(),
            message: format!("{} ({})", finding.message, finding.code),
            code: Some(finding.code.clone()),
        });
    }
    if let Some(layout) = project.layout.as_ref().filter(|l| l.path == path) {
        if let Some(board) = &layout.parsed.board {
            let (_, errors) = BoardRules::for_board(board);
            for e in errors {
                diagnostics.push(Diagnostic::error(
                    "circuit.board.rules",
                    path,
                    Some(text),
                    0,
                    0,
                    format!("{e:?}"),
                ));
            }
        }
    }
    CompileOutput {
        index: Some(index),
        diagnostics,
    }
}

fn plans(project: &Project, board: &Board, run: Option<&EcoSettings>) -> (EcoPlan, EcoPlan) {
    let s = project.schematic();
    let forward_options = run.map_or_else(
        || board.sync.options.clone(),
        |r| r.over(&board.sync.options),
    );
    (
        eco::compare(&s, board, &forward_options),
        eco::back_annotate(&s, board, &board.sync.options),
    )
}

/// Both ECO directions with a run's comparator settings, compared afresh (no DRC): what the
/// review shows while a run's ignore settings change.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReviewOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eco: Option<EcoIndex>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub back_annotation: Option<EcoIndex>,
    pub diagnostics: Vec<Diagnostic>,
}

pub fn review(path: &str, text: &str, files: &Files, options: &CompileOptions) -> ReviewOutput {
    let project = match load(path, text, files, options) {
        Ok(p) => p,
        Err(diagnostics) => {
            return ReviewOutput {
                eco: None,
                back_annotation: None,
                diagnostics,
            }
        }
    };
    let Some(board) = project.board() else {
        return ReviewOutput {
            eco: None,
            back_annotation: None,
            diagnostics: Vec::new(),
        };
    };
    let (forward, back) = plans(&project, board, options.eco.as_ref());
    ReviewOutput {
        eco: Some(eco_index(&forward, board)),
        back_annotation: Some(eco_index(&back, board)),
        diagnostics: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_resolve_against_the_file_folder() {
        assert_eq!(
            resolve_path("/p/boards/io.circuit.layout", "./io.circuit"),
            "/p/boards/io.circuit"
        );
        assert_eq!(
            resolve_path("/p/boards/io.circuit.layout", "../sch/io.circuit"),
            "/p/sch/io.circuit"
        );
        assert_eq!(
            resolve_path("io.circuit.layout", "io.circuit"),
            "io.circuit"
        );
        assert_eq!(layout_path_for("/p/io.circuit"), "/p/io.circuit.layout");
        assert_eq!(lock_path_for("/p/io.circuit"), "/p/io.circuit.lock");
    }

    #[test]
    fn utf16_offsets_count_code_units() {
        let t = "a±b";
        assert_eq!(utf16_offset(t, 0), 0);
        assert_eq!(utf16_offset(t, 3), 2);
        assert_eq!(utf16_offset(t, t.len()), 3);
    }
}

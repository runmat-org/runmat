//! The CAD document runtime behind the wasm entry points, in plain Rust so it tests natively.

pub mod assembly_stages;
pub mod memory_capacity;
pub mod part_cache;
mod offered;
mod prototype_reuse;
pub mod reads;
mod releases;
pub use releases::store as release_store;
mod unbuilt;
mod published_frames;
mod published_paths;
pub mod values_host;

/// Display meshes as bytes beside the JSON, for the hosts' framed compile.
pub use runmat_cad::display::wire as display_wire;

use runmat_cad::assembly::index::build_assembly_index;
use runmat_cad::assembly::model::{AssemblyDocument, DefinitionKind, DefinitionRef};
use runmat_cad::assembly::resolve::{resolve, ResolveContext, ResolveRequest};
use runmat_cad::assembly::source::{Aabb, ConfiguredSummary, DefinitionSummary, MemorySource};
use runmat_cad::display::{part_display, sketch_display, PartDisplay};
use runmat_cad::index::build_index;
use runmat_cad::model::PartDocument;
use runmat_cad::regen::kernel::TessellationOptions;
use runmat_cad::regen::{regenerate, RegenCache, RegenContext, RegenRequest, RegenResult};
use runmat_cad::sketch_solver::ConstraintSketchSolver;
use runmat_cad::syntax::{parse_assembly_in, parse_part};
use runmat_cad::units::Units;
use runmat_cad::value::NoDynamicValues;
use runmat_language::semantic::workspace_path::{host_root_len, normalize};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// Workspace path → file text.
pub type Files = BTreeMap<String, String>;

/// A problem at a UTF-16 range of one file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub path: String,
    pub start: usize,
    pub end: usize,
    /// `error`, `warning` or `info`.
    pub severity: String,
    pub message: String,
    /// The stable diagnostic code (`cad.*`, `lang.*`), as the docs list them.
    pub code: String,
}

fn utf16(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    text[..at].encode_utf16().count()
}

fn syntax_diagnostics(
    path: &str,
    text: &str,
    diagnostics: &[runmat_language::FeaSyntaxDiagnostic],
) -> Vec<Diagnostic> {
    diagnostics
        .iter()
        .map(|d| Diagnostic {
            code: d.stable_code().to_string(),
            path: path.to_owned(),
            start: utf16(text, d.span.start),
            end: utf16(text, d.span.end),
            severity: "error".into(),
            message: d.message.clone(),
        })
        .collect()
}

pub fn parse_files(text: &str) -> Result<Files, String> {
    if text.trim().is_empty() {
        return Ok(Files::new());
    }
    serde_json::from_str(text).map_err(|e| format!("the files aren't valid: {e}"))
}

pub fn error_json(path: &str, message: &str) -> String {
    json!({ "diagnostics": [{ "path": path, "start": 0, "end": 0, "severity": "error", "message": message }] }).to_string()
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(d, _)| d)
}

/// The workspace path a reference written in `from` names: absolute as written, else against
/// the referencing file's folder; a project-relative path that only matches a file's tail
/// (`library/clip.part` for `/p/library/clip.part`) takes that file.
pub fn resolve_path(from: &str, reference: &str, files: &Files) -> String {
    if host_root_len(reference) > 0 {
        return normalize(reference);
    }
    let local = normalize(&format!("{}/{reference}", folder(from)));
    if files.contains_key(&local) {
        return local;
    }
    let tail = format!("/{}", normalize(reference));
    files
        .keys()
        .find(|k| k.ends_with(&tail))
        .cloned()
        .unwrap_or(local)
}

/// The folder scope of `files` with `path` (at `text`) among them: what designs named by
/// symbol resolve through ([`runmat_cad::modules`]).
pub fn module_scope(path: &str, text: &str, files: &Files) -> runmat_cad::modules::ModuleScope {
    runmat_cad::modules::ModuleScope::from_files(
        files
            .iter()
            .filter(|(p, _)| p.as_str() != path)
            .map(|(p, t)| (p.as_str(), t.as_str()))
            .chain(std::iter::once((path, text))),
    )
}

fn is_assembly(path: &str) -> bool {
    path.ends_with(".assembly")
}

/// The definitions an assembly's occurrences name, in occurrence order.
fn definitions(doc: &AssemblyDocument) -> Vec<DefinitionRef> {
    let mut seen = BTreeSet::new();
    doc.occurrences
        .iter()
        .map(|o| o.source.definition.clone())
        .filter(|d| seen.insert(d.file.0.clone()))
        .collect()
}

/// The files `path` needs beyond itself: an assembly's parts and sub-assemblies.
pub fn dependencies(path: &str, text: &str) -> Vec<String> {
    if path.ends_with(".drawing") {
        return crate::drawing::dependencies(path, text);
    }
    if path.ends_with(".circuit") || path.ends_with(".circuit.layout") {
        // A circuit placed in an assembly draws its board: the layout, the circuit and its lock,
        // and the STEP models its packages name (a board's STEP places them).
        let mut out = runmat_circuit::runtime::dependencies(path, text);
        out.extend(
            runmat_circuit::board3d::model_paths(path, text)
                .iter()
                .map(|m| resolve_path(path, m, &Files::new())),
        );
        return out;
    }
    if !is_assembly(path) {
        // A part needs the files its imports read (STEP text the kernel is handed).
        let Some(doc) = parse_part(path, text).document else {
            return Vec::new();
        };
        let mut out: Vec<String> = doc
            .features
            .iter()
            .filter_map(|f| match &f.kind {
                runmat_cad::model::FeatureKind::Import(i) => {
                    Some(resolve_path(path, &i.source, &Files::new()))
                }
                _ => None,
            })
            .collect();
        // Values that call `.m` functions: the folders those functions can be in.
        out.extend(runmat_cad::value::m_functions::call_folders(
            path, text, &doc,
        ));
        // Its release store, which Release adds the next revision to.
        out.push(runmat_cad::refs::release_store::store_path(path));
        // The library files its library features and parts come from, and the library
        // folders the Profile library and Library panels search.
        out.extend(
            runmat_cad::model::library::files(&doc)
                .iter()
                .map(|f| resolve_path(path, f, &Files::new())),
        );
        for folder in [
            runmat_cad::model::library::FOLDER,
            runmat_cad::model::library::PROFILES,
        ] {
            out.push(format!("{}/", resolve_path(path, folder, &Files::new())));
        }
        // The modules it imports materials, constants and profiles from.
        out.extend(module_imports(path, text));
        // The gauge and bend tables its sheet metal reads.
        if let Some(defaults) = &doc.sheet_metal {
            out.extend(
                runmat_cad::model::sheet_metal::tables::files(defaults)
                    .iter()
                    .map(|f| resolve_path(path, f, &Files::new())),
            );
        }
        return out;
    }
    // The folders it can name designs in, and the design files it names by path; beside each,
    // the release store its designs' released revisions are read from.
    let named = runmat_cad::modules::dependencies(path, text);
    let mut out = named.clone();
    out.push(runmat_cad::refs::release_store::store_folder(folder(path)));
    for d in &named {
        out.push(if d.ends_with('/') {
            runmat_cad::refs::release_store::store_folder(d)
        } else {
            runmat_cad::refs::release_store::store_path(d)
        });
    }
    let mut seen = BTreeSet::new();
    out.retain(|p| seen.insert(p.clone()));
    out
}

/// [`dependencies`] resolved among `files`, which hold the listed folders' files: each folder
/// listing becomes the design files declaring what `path` names there (an assembly's parts and
/// sub-assemblies, a drawing's models, a layout's circuit). Folders listed only for `.m`
/// functions drop out. A name that doesn't resolve adds nothing; the compile reports it.
pub fn dependency_files(path: &str, text: &str, files: &Files) -> Vec<String> {
    if path.ends_with(".drawing") {
        return crate::drawing::dependency_files(path, text, files);
    }
    if path.ends_with(".circuit") || path.ends_with(".circuit.layout") {
        return runmat_circuit::runtime::dependency_files(path, text, files);
    }
    let mut out: Vec<String> = dependencies(path, text)
        .into_iter()
        // A release store counts once the project has one.
        .filter(|d| {
            !d.ends_with('/')
                && (!d.contains(runmat_cad::refs::release_store::STORE_FOLDER)
                    || files.contains_key(d))
        })
        .collect();
    if is_assembly(path) {
        let scope = module_scope(path, text, files);
        if let Some(doc) = parse_assembly_in(path, text, &scope).document {
            for d in definitions(&doc) {
                let file = resolve_path(path, &d.file.0, files);
                let store = runmat_cad::refs::release_store::store_path(&file);
                if files.contains_key(&store) {
                    out.push(store);
                }
                out.push(file);
            }
        }
    }
    let mut seen = BTreeSet::new();
    out.retain(|p| p != path && seen.insert(p.clone()));
    out
}

/// A part regenerated on the installed kernel: its projection and display.
pub struct CompiledPart {
    /// The regeneration's diagnostics (kernel and feature errors among them) at their spans.
    pub diagnostics: Vec<Diagnostic>,
    pub document: PartDocument,
    pub index: runmat_cad::index::PartIndex,
    pub projection: Value,
    pub display: PartDisplay,
}

/// A part regenerated on the installed kernel ([`crate::kernel`]) with everything a caller may
/// ask of it: the regeneration (bodies, values, diagnostics with their source spans attached), the kernel that
/// holds its bodies (for analyses such as mass properties), the projection and the display.
pub struct RegeneratedPart {
    pub document: PartDocument,
    pub spans: runmat_cad::diagnostics::SpanMap,
    pub result: RegenResult,
    pub kernel: Box<dyn crate::kernel::DesignKernel>,
    pub index: runmat_cad::index::PartIndex,
    pub display: PartDisplay,
    /// The regeneration asked for a dynamic value (an `.m` function, another file's published
    /// value, a snapshot): it depends on more than the part's text and configuration.
    pub dynamic: bool,
}

/// Regenerates the part `path` from its text; syntax errors are the `Err` diagnostics.
pub fn regenerate_part(path: &str, text: &str) -> Result<RegeneratedPart, Vec<Diagnostic>> {
    regenerate_part_with(path, text, &TessellationOptions::default())
}

/// How parts tessellate inside an assembly's display: coarser than a part on its own (a chord
/// of 0.2 % of each body's size, at most 5 mm; 12° per segment), as large-assembly modes do,
/// so a 2,000-part assembly fits the scene budget. Normals stay exact, so surfaces shade
/// smoothly; a part opened on its own uses the default.
pub const ASSEMBLY_TESSELLATION: TessellationOptions = TessellationOptions {
    chord_tolerance: 5.0e-4,
    angle_tolerance: 12.0 * std::f64::consts::PI / 180.0,
    size_fraction: 2.0e-3,
    chord_max: None,
};

/// [`regenerate_part`] with the display tessellated under `tessellation`.
pub fn regenerate_part_with(
    path: &str,
    text: &str,
    tessellation: &TessellationOptions,
) -> Result<RegeneratedPart, Vec<Diagnostic>> {
    regenerate_part_in(path, text, None, tessellation)
}

/// [`regenerate_part_with`] in the named configuration `configuration` (the default when
/// `None`): its input values, suppressions and parameter overrides apply.
pub fn regenerate_part_in(
    path: &str,
    text: &str,
    configuration: Option<&str>,
    tessellation: &TessellationOptions,
) -> Result<RegeneratedPart, Vec<Diagnostic>> {
    // Read in the thread's workspace when there is one, so imported modules (materials and their
    // densities, constants, profiles) resolve.
    let parsed = match values_host::workspace() {
        Some(files) => parse_part_in_files(path, text, &files),
        None => parse_part(path, text),
    };
    regenerate_parsed(path, text, None, parsed, configuration, tessellation)
}

/// [`regenerate_part`] with `files` as the workspace: the part's imports from modules
/// (materials and their densities, constants, profiles) resolve in them.
pub fn regenerate_part_in_files(
    path: &str,
    text: &str,
    files: &Files,
) -> Result<RegeneratedPart, Vec<Diagnostic>> {
    regenerate_part_configured_in_files(path, text, files, None)
}

/// [`regenerate_part_in_files`] in the named configuration `configuration` (the default when
/// `None`).
pub fn regenerate_part_configured_in_files(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<RegeneratedPart, Vec<Diagnostic>> {
    let parsed = parse_part_in_files(path, text, files);
    regenerate_parsed(
        path,
        text,
        Some(files),
        parsed,
        configuration,
        &TessellationOptions::default(),
    )
}

/// The text of the file `reference` names from the design at `path` ([`resolve_path`]) in `files`.
pub(crate) fn project_file(path: &str, reference: &str, files: &Files) -> Option<String> {
    files.get(&resolve_path(path, reference, files)).cloned()
}

/// [`project_file`], else the file in the thread's workspace ([`values_host::workspace`]).
pub(crate) fn workspace_file(path: &str, reference: &str, files: &Files) -> Option<String> {
    project_file(path, reference, files)
        .or_else(|| project_file(path, reference, &*values_host::workspace()?))
}

pub(crate) fn parse_part_in_files(
    path: &str,
    text: &str,
    files: &Files,
) -> runmat_cad::syntax::Parsed<PartDocument> {
    runmat_cad::syntax::grammar_parse_in(
        &runmat_cad::syntax::PART,
        path,
        text,
        &module_scope(path, text, files),
    )
}

/// Every regeneration of a part file goes through here, so this is where a part's own files are
/// read: its gauge and bend tables and its library files, in `files`, else in the thread's
/// workspace ([`values_host::workspace`]).
fn regenerate_parsed(
    path: &str,
    text: &str,
    files: Option<&Files>,
    parsed: runmat_cad::syntax::Parsed<PartDocument>,
    configuration: Option<&str>,
    tessellation: &TessellationOptions,
) -> Result<RegeneratedPart, Vec<Diagnostic>> {
    let Some(document) = parsed.document else {
        return Err(syntax_diagnostics(path, text, &parsed.diagnostics));
    };
    let none = Files::new();
    let read = |reference: &str| workspace_file(path, reference, files.unwrap_or(&none));
    let (document, file_problems) = with_part_files(&document, &read);
    let kernel = crate::kernel::make();
    let request = RegenRequest {
        configuration: configuration.map(runmat_cad::ids::ConfigurationName::new),
    };
    // Values that call `.m` functions run through the host's runner (values_host).
    let used = std::cell::Cell::new(false);
    let mut result = values_host::with_evaluator(path, |dynamic| {
        let watched = part_cache::Watched::new(dynamic, &used);
        let ctx = RegenContext {
            kernel: kernel.as_ref(),
            tessellator: Some(kernel.as_ref()),
            solver: &ConstraintSketchSolver,
            units: &Units,
            dynamic: &watched,
            lock: None,
            catalog: None,
            policy: Default::default(),
            slots: None,
        };
        regenerate(&document, &ctx, &request, &mut RegenCache::default())
    });
    result.diagnostics.attach_spans(&parsed.spans);
    file_problems.report(&document, &mut result);
    // The part as the configuration makes it: its feature parameters, part number and
    // properties, for every reader of the regenerated part (title blocks, exports).
    let document = match &request.configuration {
        Some(name) => document.in_configuration(Some(name)),
        None => document,
    };
    let mut index = build_index(&document, &result, None);
    // The file behind each value's `.m` function, for the Properties panel and hover.
    values_host::resolve_let_files(path, &mut index.lets);
    let mut display = part_display(&result, kernel.as_ref(), tessellation);
    display.sketches = sketch_display(&document, &result);
    display.origin_planes = runmat_cad::display::origin_plane_display();
    display.references = runmat_cad::display::references::reference_display(
        &document,
        &result,
        display.bounds.as_ref(),
    );
    // The part draws in its first output's color, else that output's material appearance, the
    // CAD grey without either.
    let output = document.parts.first();
    let material = output
        .and_then(|p| p.material.as_ref())
        .or_else(|| document.parts.iter().find_map(|p| p.material.as_ref()));
    display.appearance = Some(runmat_cad::appearance::part_appearance(
        material.map(|m| m.0.as_str()),
        output.and_then(|p| p.color.as_deref()),
        &document.material_looks,
    ));
    runmat_cad::appearance::color_output_bodies(&document, &result, &mut display);
    // 3D annotations placed on this rebuild's geometry, and their Outline rows.
    display.annotations = crate::annotate::annotation_display(&document, &result, &display);
    index.annotations = crate::annotate::annotation_rows(&document, &display.annotations);
    Ok(RegeneratedPart {
        document,
        spans: parsed.spans,
        result,
        kernel,
        index,
        display,
        dynamic: used.get(),
    })
}

/// The standard profile sizes and the entries of the `library/` files beside `path`.
pub fn library_entries(path: &str, files: &Files) -> Vec<runmat_cad::model::library::LibraryEntry> {
    use runmat_cad::model::library;
    let base = format!("{}/", folder(path));
    let mut out = library::standard_entries();
    for file in library_files(path, files) {
        out.extend(library::file_entries(&file[base.len()..], &files[&file]));
    }
    out
}

/// The part files in the `library/` folders beside `path`.
fn library_files(path: &str, files: &Files) -> Vec<String> {
    use runmat_cad::model::library::{FOLDER, PROFILES};
    let folders = [FOLDER, PROFILES].map(|f| format!("{}/{f}/", folder(path)));
    let inside = |file: &str| {
        let rest = folders.iter().find_map(|f| file.strip_prefix(f.as_str()));
        rest.is_some_and(|rest| !rest.contains('/') && rest.ends_with(".part"))
    };
    files.keys().filter(|f| inside(f)).cloned().collect()
}

/// What couldn't be read of the files a part is made from ([`with_part_files`]).
pub struct PartFileProblems {
    tables: Vec<String>,
    libraries: Vec<String>,
}

/// `document` with what it takes from its own files, each read by `read` from the reference the
/// part writes: its gauge and bend table in every sheet body's rules, and its library features
/// and parts. A part regenerates from this document.
pub fn with_part_files(
    document: &PartDocument,
    read: &dyn Fn(&str) -> Option<String>,
) -> (PartDocument, PartFileProblems) {
    let (document, tables) = runmat_cad::model::sheet_metal::tables::resolve(document, read);
    let (document, libraries) = runmat_cad::model::library::resolve(&document, read);
    (document, PartFileProblems { tables, libraries })
}

impl PartFileProblems {
    /// Adds them, and the part's own setting problems, to its regeneration's diagnostics.
    pub fn report(self, document: &PartDocument, result: &mut RegenResult) {
        document_problems(document, self.tables, self.libraries, result);
    }
}

/// The part's own setting problems in its regeneration's diagnostics: sheet-metal tables that
/// can't be read, and on an ASME part each GD&T tolerance whose characteristic ASME Y14.5-2018
/// withdrew ([`runmat_cad::drawing::standard::DrawingStandard::refusal`]).
fn document_problems(
    document: &PartDocument,
    tables: Vec<String>,
    libraries: Vec<String>,
    result: &mut RegenResult,
) {
    use runmat_cad::diagnostics::{Cause, DiagCode, Severity, Site, Subject};
    let standard = document.settings.as_ref().and_then(|s| s.standard);
    let refused = document.pmi.tolerances.iter().filter_map(|t| {
        let why = standard?.refusal(t.characteristic)?;
        Some(format!("tolerance `{}`: {why}", t.name))
    });
    let invalid = libraries.into_iter().chain(refused);
    let coded = tables
        .into_iter()
        .map(|m| (DiagCode::RegenTableUnread, m))
        .chain(invalid.map(|m| (DiagCode::RegenInvalid, m)));
    for (code, message) in coded {
        result.diagnostics.push(
            code,
            Severity::Warning,
            Site::of(Subject::Document),
            message,
            Cause::Root,
            Vec::new(),
        );
    }
}

/// What a compile output calls [`runmat_cad::diagnostics::DiagCode::RegenTableUnread`].
const TABLE_UNREAD: &str = "cad.regen.table_unread";

/// The gauge and bend tables the part `document` at `path` names and `files` doesn't give it, one
/// message each: a table that isn't there or can't be read, or one without the gauge the part
/// asks for. Such a part is built from the numbers written in its features. Empty for a part that
/// names no table.
pub fn unread_tables(path: &str, document: &PartDocument, files: &Files) -> Vec<String> {
    let read = |reference: &str| workspace_file(path, reference, files);
    runmat_cad::model::sheet_metal::tables::resolve(document, &read).1
}

/// [`unread_tables`] as what a drawing or an export says, naming the part and the table file:
/// "sheet.part can't read tables/shop.csv", or the reason a table that is there can't be used.
pub(crate) fn table_faults(path: &str, document: &PartDocument, files: &Files) -> Vec<String> {
    use runmat_cad::model::sheet_metal::tables;
    let part = path.rsplit('/').next().unwrap_or(path);
    let tables = document.sheet_metal.as_ref().map(tables::files);
    let gone: Vec<String> = tables
        .unwrap_or_default()
        .into_iter()
        .filter(|file| workspace_file(path, file, files).is_none())
        .collect();
    let mut faults = Vec::new();
    for why in unread_tables(path, document, files) {
        let fault = match gone.iter().find(|file| why.contains(&format!("`{file}`"))) {
            Some(file) => format!("{part} can't read {file}"),
            None => format!("{part}: {why}"),
        };
        if !faults.contains(&fault) {
            faults.push(fault);
        }
    }
    faults
}

pub fn compile_part(path: &str, text: &str) -> Result<CompiledPart, Vec<Diagnostic>> {
    compile_part_in(path, text, None)
}

/// [`compile_part`] in the named configuration `configuration`: the projection's document is
/// the part as that configuration makes it, and its index names the configuration.
pub fn compile_part_in(
    path: &str,
    text: &str,
    configuration: Option<&str>,
) -> Result<CompiledPart, Vec<Diagnostic>> {
    compiled_part(
        path,
        regenerate_part_in(path, text, configuration, &TessellationOptions::default())?,
    )
}

/// [`compile_part_in`] with `files` as the workspace when the thread has no host to lend its
/// own: the part's module imports (materials, constants, profiles) resolve either way.
pub fn compile_part_in_files(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<CompiledPart, Vec<Diagnostic>> {
    compiled_part(
        path,
        if values_host::has_host() {
            regenerate_part_in(path, text, configuration, &TessellationOptions::default())?
        } else {
            regenerate_part_configured_in_files(path, text, files, configuration)?
        },
    )
}

fn compiled_part(path: &str, part: RegeneratedPart) -> Result<CompiledPart, Vec<Diagnostic>> {
    // What each feature reference resolves to on this kernel, for the Source view's reference
    // hovers (the editor's language server forwards them; `setDesignEntities`).
    let facts = runmat_cad::index::reference_facts(&part.document, &part.result);
    let projection = json!({ "document": &part.document, "index": &part.index, "facts": facts });
    Ok(CompiledPart {
        diagnostics: regen_diagnostics(path, &part),
        document: part.document,
        index: part.index,
        projection,
        display: part.display,
    })
}

/// A regeneration's diagnostics as the compile output reports them: each at its source span
/// (the whole file when it has none), a cascade error (one caused by an earlier failure) as a
/// warning.
pub fn regen_diagnostics(path: &str, part: &RegeneratedPart) -> Vec<Diagnostic> {
    use runmat_cad::diagnostics::{Cause, Severity};
    part.result
        .diagnostics
        .diagnostics
        .iter()
        .map(|d| Diagnostic {
            code: d.code.to_string(),
            path: path.to_owned(),
            start: d.span.as_ref().map_or(0, |s| s.start as usize),
            end: d.span.as_ref().map_or(0, |s| s.end as usize),
            severity: match (d.severity, &d.cause) {
                (Severity::Error, Cause::Cascade { .. }) => "warning",
                (Severity::Error, _) => "error",
                (Severity::Warning, _) => "warning",
                (Severity::Info, _) => "info",
            }
            .into(),
            message: d.message.clone(),
        })
        .collect()
}

/// The datum frames, planes, axes and points a part publishes, from its regeneration, its
/// published single faces and vertices as frames (what a mate's connectors anchor to), and its
/// published edge sets as paths: what an assembly attaches to (a skeleton's interface) and what
/// a cam or path mate follows.
fn published_datums(
    part: &RegeneratedPart,
) -> BTreeMap<runmat_cad::ids::PublishName, runmat_cad::assembly::source::PublishedGeometry> {
    use runmat_cad::assembly::source::PublishedGeometry as G;
    use runmat_cad::model::datum::{DatumRef, DatumValue};
    use runmat_cad::model::items::PublishTarget;
    let mut out = BTreeMap::new();
    for p in &part.document.publishes {
        let PublishTarget::Datum {
            datum: DatumRef::Feature { feature },
        } = &p.target
        else {
            continue;
        };
        let Some(value) = part.result.state.datums.get(feature) else {
            continue;
        };
        let g = match value {
            DatumValue::Frame { frame } => G::Frame { frame: *frame },
            DatumValue::Plane { frame } => G::Plane { frame: *frame },
            DatumValue::Axis { point, direction } => G::Axis {
                point: *point,
                direction: *direction,
            },
            DatumValue::Point { at } => G::Point { at: *at },
        };
        out.insert(p.name.clone(), g);
    }
    out.extend(published_frames::published_frames(part));
    out.extend(published_paths::published_paths(part));
    out
}

fn bbox(display: &PartDisplay) -> Option<Aabb> {
    display.bounds.as_ref().map(|b| Aabb {
        min: b.min.map(f64::from),
        max: b.max.map(f64::from),
    })
}

/// An assembly resolved over the parts and sub-assemblies in `files`.
/// An assembly resolved from its text and `files`: every definition it uses, each part file
/// regenerated once (its document and display), the resolved occurrence tree, and what went
/// wrong on the way.
pub struct AssemblyResolution {
    pub source: MemorySource,
    pub displays: BTreeMap<String, PartDisplay>,
    pub documents: BTreeMap<String, PartDocument>,
    pub resolved: runmat_cad::assembly::resolve::ResolvedAssembly,
    pub problems: Vec<Diagnostic>,
    /// The errors of each regenerated part that has any, at their places in the part's file.
    pub part_errors: BTreeMap<String, Vec<Diagnostic>>,
    /// Each regenerated part file's digest ([`part_cache::digest`] of its cache key), by file.
    pub digests: BTreeMap<String, String>,
    /// What each part file that reads others reads ([`read_files`]), by file: part of the key of
    /// everything regenerated from its document.
    pub reads: BTreeMap<String, String>,
    /// The definitions placed without their model, by file, with the reason (a file not in the
    /// workspace, a board whose layout doesn't compile). Their occurrences draw as their box,
    /// and their Outline rows carry the reason ([`unbuilt::mark_rows`]).
    pub unbuilt: BTreeMap<String, String>,
}

/// A part file an assembly uses that failed to compile: resolution's "not in the project" text
/// for it, and what the assembly says in its place.
struct FailedPart {
    missing: String,
    message: String,
}

/// The part file `key` at `text` regenerated for an assembly in the workspace `files` (kept by
/// `cache_key`, which holds the texts of the modules it imports: [`assembly_part_key`]): its
/// document, display with coarser levels, published datums and diagnostics.
fn assembly_part_entry(
    key: &str,
    text: &str,
    files: &Files,
    cache_key: String,
) -> Result<std::rc::Rc<part_cache::AssemblyPart>, Vec<Diagnostic>> {
    part_cache::assembly_part(cache_key, || {
        let parsed = parse_part_in_files(key, text, files);
        regenerate_parsed(key, text, Some(files), parsed, None, &ASSEMBLY_TESSELLATION).map(
            |part| {
                let diagnostics = regen_diagnostics(key, &part);
                let publishes = published_datums(&part);
                // Coarser tessellations for the canvas's level of detail.
                let levels = runmat_cad::display::display_levels(
                    &part.result,
                    part.kernel.as_ref(),
                    &ASSEMBLY_TESSELLATION,
                );
                let mut display = part.display;
                display.levels = levels;
                let entry = part_cache::AssemblyPart {
                    diagnostics,
                    publishes,
                    display,
                    document: part.document,
                };
                (entry, part.dynamic)
            },
        )
    })
}

/// The cache key of part `path` at `text` regenerated for an assembly: its text, the text of
/// every module it imports ([`module_closure`]), so an edit to a material's color or density
/// regenerates the parts that import it, and the other files it `reads` ([`read_files`]).
pub(crate) fn assembly_part_key(path: &str, text: &str, files: &Files, reads: &str) -> String {
    let mut key = part_cache::assembly_key(path, text, &ASSEMBLY_TESSELLATION);
    key.push_str(&imported_modules(path, text, files));
    key.push_str(reads);
    key
}

/// Everything among `files` that the part file `path` is built from besides its own text, as the
/// end of a cache key: the modules it imports and the files it reads ([`read_files`]).
pub(crate) fn part_sources(path: &str, text: &str, files: &Files) -> String {
    imported_modules(path, text, files) + &read_files(path, text, files)
}

/// The texts of the modules `path` imports ([`module_closure`]), as a part of a cache key.
fn imported_modules(path: &str, text: &str, files: &Files) -> String {
    let mut key = String::new();
    for (module, module_text) in module_closure(path, text, files) {
        key.push('\0');
        key.push_str(&module);
        key.push('\0');
        key.push_str(module_text);
    }
    key
}

/// The STEP files, library files and gauge and bend tables the part file `path` reads among
/// `files`, each by its path and the digest of its content, as the end of a cache key: empty for
/// a part that reads none. The files a library file reads count too.
pub(crate) fn read_files(path: &str, text: &str, files: &Files) -> String {
    use sha2::{Digest, Sha256};
    let [read, _] = reads::part_files(path, text, files);
    read.into_iter()
        .map(|file| {
            let digest = hex::encode(Sha256::digest(files[&file].as_bytes()));
            format!("\0{file}\0{digest}")
        })
        .collect()
}

/// The part `path`'s [`dependencies`], kept by its path and text: an assembly asks for every part
/// it places each time it is checked, and listing them parses the part.
fn part_dependencies(path: &str, text: &str) -> Rc<Vec<String>> {
    use sha2::{Digest, Sha256};
    /// Texts whose lists are held before the lists start again.
    const HELD: usize = 1024;
    thread_local! {
        static LISTS: RefCell<BTreeMap<[u8; 32], Rc<Vec<String>>>> =
            const { RefCell::new(BTreeMap::new()) };
    }
    let mut hash = Sha256::new();
    hash.update((path.len() as u64).to_le_bytes());
    hash.update(path.as_bytes());
    hash.update(text.as_bytes());
    let key: [u8; 32] = hash.finalize().into();
    if let Some(list) = LISTS.with(|l| l.borrow().get(&key).cloned()) {
        return list;
    }
    let list = Rc::new(dependencies(path, text));
    LISTS.with(|l| {
        let mut lists = l.borrow_mut();
        if lists.len() >= HELD {
            lists.clear();
        }
        lists.insert(key, list.clone());
    });
    list
}

/// The `.module` files `path` imports, in turn (a module's own imports too), with their texts
/// among `files`, by path.
pub fn module_closure<'a>(path: &str, text: &str, files: &'a Files) -> Vec<(String, &'a str)> {
    let mut out: BTreeMap<String, &'a str> = BTreeMap::new();
    let mut queue = module_imports(path, text);
    while let Some(module) = queue.pop() {
        if out.contains_key(&module) {
            continue;
        }
        let Some(module_text) = files.get(&module) else {
            continue;
        };
        queue.extend(module_imports(&module, module_text));
        out.insert(module, module_text.as_str());
    }
    out.into_iter().collect()
}

/// The `.module` files `path` imports by path.
fn module_imports(path: &str, text: &str) -> Vec<String> {
    runmat_cad::modules::dependencies(path, text)
        .into_iter()
        .filter(|d| d.ends_with(".module"))
        .collect()
}

/// Resolves the assembly `path` from its text; syntax errors are the `Err` diagnostics.
pub fn resolve_assembly(
    path: &str,
    text: &str,
    files: &Files,
) -> Result<AssemblyResolution, Vec<Diagnostic>> {
    resolve_assembly_in(path, text, files, None)
}

/// [`resolve_assembly`] in the top assembly's named configuration `configuration` (its input
/// values and suppressed children apply; the default when `None`).
pub fn resolve_assembly_in(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<AssemblyResolution, Vec<Diagnostic>> {
    let scope = module_scope(path, text, files);
    let parsed = parse_assembly_in(path, text, &scope);
    let Some(top) = parsed.document else {
        return Err(syntax_diagnostics(path, text, &parsed.diagnostics));
    };
    if let Some(c) = configuration {
        if !top.configurations.iter().any(|k| k.name.as_str() == c) {
            return Err(vec![Diagnostic {
                code: "cad.asm.unknown_configuration".into(),
                path: path.to_owned(),
                start: 0,
                end: 0,
                severity: "error".into(),
                message: format!("{path} has no configuration `{c}`"),
            }]);
        }
    }
    let mut source = MemorySource::default();
    let mut displays: BTreeMap<String, PartDisplay> = BTreeMap::new();
    let mut documents: BTreeMap<String, PartDocument> = BTreeMap::new();
    let mut problems = Vec::new();
    let mut part_errors: BTreeMap<String, Vec<Diagnostic>> = BTreeMap::new();
    let mut digests: BTreeMap<String, String> = BTreeMap::new();
    let mut reads: BTreeMap<String, String> = BTreeMap::new();
    let mut unbuilt: BTreeMap<String, String> = BTreeMap::new();
    // Part files that failed to compile: reported as such, instead of "not in the project".
    let mut failed_parts: Vec<FailedPart> = Vec::new();
    let top_path = top.path.clone();
    // Breadth-first over sub-assemblies, each definition once.
    let mut queue: Vec<(String, AssemblyDocument)> = vec![(path.to_owned(), top)];
    let mut done: BTreeSet<String> = BTreeSet::new();
    let mut refused_poses = crate::board_pose::Refused::new();
    let mut pins = releases::PinnedLoads::default();
    while let Some((at, doc)) = queue.pop() {
        // Released revisions: each file's store, and the pinned revisions' texts.
        pins.load(
            &at,
            &doc,
            files,
            &scope,
            &mut releases::Sink {
                source: &mut source,
                displays: &mut displays,
                documents: &mut documents,
                digests: &mut digests,
                reads: &mut reads,
                problems: &mut problems,
                queue: &mut queue,
            },
        );
        for def in definitions(&doc) {
            let key = def.file.0.clone();
            if !done.insert(key.clone()) {
                continue;
            }
            let file = resolve_path(&at, &key, files);
            let Some(text) = files.get(&file) else {
                let reason = format!("{file} isn't open or in the workspace");
                problems.push(unbuilt::diagnostic(path, &doc, &def, &reason, false));
                unbuilt.insert(key.clone(), reason);
                continue;
            };
            match def.kind {
                // A probe leaves a board the cache doesn't hold for its caller to find.
                DefinitionKind::Circuit if crate::board::left_out(&file, files) => continue,
                DefinitionKind::Circuit => match crate::board::board_display(&file, files) {
                    Ok(display) => {
                        let configured = ConfiguredSummary {
                            bbox: bbox(&display),
                            artifact: format!("text:{key}"),
                            ..Default::default()
                        };
                        let mut summary = DefinitionSummary::new(def.clone());
                        summary.digest = format!("text:{}", text.len());
                        // The parts list names the board by its layout's part number and
                        // laminate.
                        let part = crate::board::board_part(&file, files);
                        summary.part_number = part.part_number;
                        summary.material = part.material.map(runmat_cad::ids::MaterialRef::new);
                        crate::board_pose::add_board(
                            &mut source,
                            summary,
                            configured,
                            &file,
                            files,
                            &mut refused_poses,
                        );
                        displays.insert(key.clone(), display);
                        if let Some(d) = crate::board::board_digest(&file, files) {
                            digests.insert(key.clone(), d);
                        }
                    }
                    Err(reason) => {
                        // The board's outline box stands in, so the occurrence still shows
                        // where it is and explodes with its steps.
                        let bbox = crate::board::board_box(&file, files);
                        problems.push(unbuilt::diagnostic(
                            path,
                            &doc,
                            &def,
                            &reason,
                            bbox.is_some(),
                        ));
                        if bbox.is_some() {
                            let configured = ConfiguredSummary {
                                bbox,
                                artifact: format!("text:{key}"),
                                ..Default::default()
                            };
                            source.add_part(DefinitionSummary::new(def.clone()), configured);
                        }
                        unbuilt.insert(key.clone(), reason);
                    }
                },
                DefinitionKind::Assembly => {
                    let parsed = parse_assembly_in(&file, text, &scope);
                    match parsed.document {
                        Some(sub) => {
                            queue.push((file.clone(), sub.clone()));
                            source.add_assembly(sub);
                        }
                        None => {
                            let found = syntax_diagnostics(&file, text, &parsed.diagnostics);
                            let first = found.first().map_or("", |d| d.message.as_str());
                            problems.push(Diagnostic {
                                code: "cad.xref.publisher_broken".into(),
                                path: file.clone(),
                                start: 0,
                                end: 0,
                                severity: "error".into(),
                                message: format!("{key} has errors: {first}"),
                            });
                            failed_parts.push(FailedPart {
                                missing: runmat_cad::assembly::source::SourceError::NotFound {
                                    file: runmat_cad::ids::FilePath::new(&key),
                                }
                                .to_string(),
                                message: format!("{key} has errors, so it draws nothing: {first}"),
                            });
                        }
                    }
                }
                _ => {
                    let read = read_files(&file, text, files);
                    let cache_key = assembly_part_key(&key, text, files, &read);
                    if !read.is_empty() {
                        reads.insert(key.clone(), read);
                    }
                    digests.insert(key.clone(), part_cache::digest(&cache_key));
                    // A probe leaves a part the cache doesn't hold for its caller to find.
                    if part_cache::skip(&cache_key) {
                        continue;
                    }
                    match assembly_part_entry(&key, text, files, cache_key) {
                        Ok(part) => {
                            // A part that regenerates with errors (a feature the kernel refused)
                            // says so on the assembly, at the assembly's top, and so does one
                            // whose gauge or bend table can't be read.
                            let errors = part.diagnostics.iter().filter(|d| d.severity == "error");
                            let errors: Vec<Diagnostic> = errors.cloned().collect();
                            if !errors.is_empty() {
                                part_errors.insert(key.clone(), errors);
                            }
                            for d in &part.diagnostics {
                                let code = match (d.severity.as_str(), d.code.as_str()) {
                                    ("error", _) => "cad.xref.publisher_broken",
                                    (_, TABLE_UNREAD) => "cad.xref.publisher_table",
                                    _ => continue,
                                };
                                problems.push(Diagnostic {
                                    code: code.into(),
                                    path: path.to_owned(),
                                    start: 0,
                                    end: 0,
                                    severity: d.severity.clone(),
                                    message: format!("{key}: {}", d.message),
                                });
                            }
                            let (summary, configured) =
                                releases::part_summary(&def, &part, &key, text);
                            source.add_part(summary, configured);
                            displays.insert(key.clone(), part.display.clone());
                            documents.insert(key.clone(), part.document.clone());
                        }
                        Err(mut d) => {
                            // A part that doesn't compile places nothing. Resolution reports its
                            // file as missing; that report is reworded below to say why.
                            let first = d
                                .iter()
                                .find(|e| e.severity == "error")
                                .map(|e| e.message.clone())
                                .unwrap_or_default();
                            problems.append(&mut d);
                            // Its occurrences are placed without their model: their Outline rows
                            // say why, as for a file not in the workspace.
                            unbuilt.insert(key.clone(), format!("{key} doesn't compile: {first}"));
                            failed_parts.push(FailedPart {
                                missing: runmat_cad::assembly::source::SourceError::NotFound {
                                    file: runmat_cad::ids::FilePath::new(&key),
                                }
                                .to_string(),
                                message: format!(
                                    "{key} doesn't compile, so it draws nothing: {first}"
                                ),
                            });
                        }
                    }
                }
            }
        }
    }
    let top_doc = parse_assembly_in(path, text, &scope)
        .document
        .expect("parsed above");
    // Two designs of one kind and name in a folder, and folders that use each other.
    for problem in scope.problems() {
        problems.push(Diagnostic {
            code: "cad.import.conflict".into(),
            path: path.to_owned(),
            start: 0,
            end: 0,
            severity: "error".into(),
            message: runmat_cad::modules::problem_text(&problem),
        });
    }
    source.add_assembly(top_doc);
    let ctx = ResolveContext {
        source: &source,
        units: &Units,
        dynamic: &NoDynamicValues,
        lock: None,
        catalog: None,
        tables: None,
        gauge: None,
    };
    let request = ResolveRequest {
        configuration: configuration.map(runmat_cad::ids::ConfigurationName::new),
        ..ResolveRequest::default()
    };
    let mut resolved = resolve(&top_path, &request, &ctx);
    // Resolution sees a part that failed to compile as a missing file. Its diagnostic (code and
    // span on the `use` line) is reworded at the source, so the index, the language server and
    // the Desktop all say the part doesn't compile.
    for failed in &failed_parts {
        let mut found = false;
        for d in resolved
            .diagnostics
            .diagnostics
            .iter_mut()
            .filter(|d| d.message.contains(&failed.missing))
        {
            d.message = failed.message.clone();
            found = true;
        }
        if !found {
            problems.push(Diagnostic {
                code: "cad.xref.publisher_broken".into(),
                path: path.to_owned(),
                start: 0,
                end: 0,
                severity: "error".into(),
                message: failed.message.clone(),
            });
        }
    }
    for message in crate::board_pose::refusals(&resolved, &refused_poses) {
        problems.push(Diagnostic {
            code: "cad.asm.board_pose".into(),
            path: path.to_owned(),
            start: 0,
            end: 0,
            severity: "error".into(),
            message,
        });
    }
    // What resolution could not do (a placement whose frame is missing, a pattern that does
    // not expand) is shown on the assembly, not dropped.
    for d in &resolved.diagnostics.diagnostics {
        problems.push(Diagnostic {
            code: d.code.to_string(),
            path: path.to_owned(),
            start: 0,
            end: 0,
            severity: match d.severity {
                runmat_cad::diagnostics::Severity::Error => "error",
                runmat_cad::diagnostics::Severity::Warning => "warning",
                runmat_cad::diagnostics::Severity::Info => "info",
            }
            .into(),
            message: d.message.clone(),
        });
    }
    Ok(AssemblyResolution {
        source,
        displays,
        documents,
        resolved,
        problems,
        part_errors,
        digests,
        reads,
        unbuilt,
    })
}

/// Compiles the assembly `path`: its index (the projection), its display, and diagnostics.
pub fn compile_assembly(
    path: &str,
    text: &str,
    files: &Files,
) -> Result<(Value, Value, Vec<Diagnostic>), Vec<Diagnostic>> {
    compile_assembly_known(path, text, files, None, &BTreeSet::new())
}

/// [`compile_assembly`] for a caller that holds the part displays whose digests are in `known`:
/// each prototype carries its part's `digest`, and a known one is sent `reused` without its
/// part display ([`prototype_reuse`]). `configuration` is the top assembly's active
/// configuration (the Desktop's Configuration menu); `None` compiles it as written.
pub fn compile_assembly_known(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    known: &BTreeSet<String>,
) -> Result<(Value, Value, Vec<Diagnostic>), Vec<Diagnostic>> {
    compile_assembly_with(path, text, files, configuration, known, |_| ())
}

/// An assembly's projection, display, diagnostics and hierarchical parts list.
pub struct CompiledAssemblyWithIndentedBom {
    pub index: Value,
    pub display: Value,
    pub diagnostics: Vec<Diagnostic>,
    pub indented_bom: Vec<runmat_cad::assembly::bom::IndentedRow>,
    /// The parts in it and what is wrong with them, for a drawing's own problems.
    pub parts: crate::drawing::shown::Parts,
}

/// [`compile_assembly`] with the assembly's indented BOM (sub-assemblies as lines with their
/// contents under them), for a drawing's top-level and indented parts lists.
pub fn compile_assembly_indented(
    path: &str,
    text: &str,
    files: &Files,
) -> Result<CompiledAssemblyWithIndentedBom, Vec<Diagnostic>> {
    let mut rows = Vec::new();
    let mut parts = crate::drawing::shown::Parts::default();
    let (index, display, problems) =
        compile_assembly_with(path, text, files, None, &BTreeSet::new(), |assembly| {
            rows =
                runmat_cad::assembly::bom::indented_bom(&assembly.resolved, Some(&assembly.source));
            parts.documents = assembly.documents.clone();
            parts.errors = assembly.part_errors.clone();
            parts.unbuilt = assembly.unbuilt.clone();
            let tree = &assembly.resolved;
            parts.placed = (0..tree.nodes.len() as u32)
                .filter(|id| tree.node(*id).parent.is_some())
                .filter(|id| runmat_cad::assembly::representation::exported(tree, *id))
                .map(|id| (tree.path(id), tree.node(id).source_key()))
                .collect();
        })?;
    Ok(CompiledAssemblyWithIndentedBom {
        index,
        display,
        diagnostics: problems,
        indented_bom: rows,
        parts,
    })
}

/// [`compile_assembly_known`], handing the resolved tree and its source to `also` first.
fn compile_assembly_with(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    known: &BTreeSet<String>,
    also: impl FnOnce(&AssemblyResolution),
) -> Result<(Value, Value, Vec<Diagnostic>), Vec<Diagnostic>> {
    let resolution = resolve_assembly_in(path, text, files, configuration)?;
    also(&resolution);
    let AssemblyResolution {
        mut source,
        displays,
        documents,
        resolved,
        problems,
        digests,
        reads,
        unbuilt,
        ..
    } = resolution;
    let index = build_assembly_index(&resolved, Some(&source));
    let configured = crate::configured::configured_displays(&resolved, &documents, &reads, files);
    // Assembly features (cuts, holes, weld beads) change the components they affect.
    let assembly = runmat_cad::syntax::parse_assembly_in(
        path,
        text,
        &crate::runtime::module_scope(path, text, files),
    )
    .document;
    let mut operated = match &assembly {
        Some(doc) if !doc.operations.is_empty() => {
            crate::operated::operated_displays(&resolved, doc, &documents, &reads)
        }
        _ => Default::default(),
    };
    // Components at a part's analysis representation draw that representation.
    let represented = crate::representation::assembly_displays(
        &resolved,
        &documents,
        &digests,
        files,
        &mut operated,
    );
    let mut problems = problems;
    problems.extend(represented.into_iter().map(|(name, why)| Diagnostic {
        code: "cad.asm.representation_unavailable".into(),
        path: path.to_owned(),
        start: 0,
        end: 0,
        severity: "warning".into(),
        message: format!("component `{name}` draws its full part: {why}"),
    }));
    // Each at its `operation <name>` statement.
    problems.extend(operated.problems.iter().map(|(name, why)| {
        let word = format!("operation {name}");
        let at = text.find(&word).unwrap_or(0);
        Diagnostic {
            code: "cad.asm.operation_failed".into(),
            path: path.to_owned(),
            start: utf16(text, at),
            end: utf16(text, at + if at == 0 { 0 } else { word.len() }),
            severity: "error".into(),
            message: format!("assembly feature `{name}`: {why}"),
        }
    }));
    let mut display = runmat_cad::display::assembly_display_operated(
        &resolved,
        &source,
        &displays,
        &configured,
        &operated.displays,
    );
    let prototype_digests = prototype_reuse::prototype_digests(
        &resolved,
        &documents,
        &digests,
        &operated.digests,
        &reads,
        files,
    );
    let reused = prototype_reuse::omit_known(&mut display, &prototype_digests, known);
    let mut display = serde_json::to_value(&display).unwrap_or(Value::Null);
    prototype_reuse::mark(&mut display, &prototype_digests, &reused);
    let mut index = serde_json::to_value(&index).unwrap_or(Value::Null);
    unbuilt::mark_rows(&mut index, &unbuilt);
    offered::mark_rows(&mut index, &resolved, &documents, files);
    if let Some(row) = index.as_object_mut() {
        row.insert(
            "exploded".into(),
            crate::exploded::exploded_views(&resolved, &source),
        );
        row.insert(
            "motion".into(),
            crate::motion::motion_studies(&resolved, &mut source, &documents, files),
        );
        row.insert(
            "positions".into(),
            crate::motion::mate_positions(&resolved, &source),
        );
    }
    Ok((index, display, problems))
}

/// [`compile_assembly`]'s index and diagnostics without its display: for readers of the
/// assembly's structure (the design tools' check, inspect and change diff). A product's display
/// as JSON is the largest thing a compile makes, and the browser host's heap is bounded.
pub fn assembly_index(
    path: &str,
    text: &str,
    files: &Files,
) -> Result<(Value, Vec<Diagnostic>), Vec<Diagnostic>> {
    let AssemblyResolution {
        mut source,
        resolved,
        problems,
        unbuilt,
        documents,
        ..
    } = resolve_assembly(path, text, files)?;
    let mut index =
        serde_json::to_value(build_assembly_index(&resolved, Some(&source))).unwrap_or(Value::Null);
    unbuilt::mark_rows(&mut index, &unbuilt);
    offered::mark_rows(&mut index, &resolved, &documents, files);
    if let Some(row) = index.as_object_mut() {
        row.insert(
            "exploded".into(),
            crate::exploded::exploded_views(&resolved, &source),
        );
        row.insert(
            "motion".into(),
            crate::motion::motion_studies(&resolved, &mut source, &documents, files),
        );
        row.insert(
            "positions".into(),
            crate::motion::mate_positions(&resolved, &source),
        );
    }
    Ok((index, problems))
}

/// `compile` as JSON.
pub fn compile_json(path: &str, text: &str, files: &Files) -> String {
    compile_json_in(path, text, files, None)
}

/// The `options` the compile entry takes: `{ "configuration": "<name>" }` compiles a part in
/// that configuration (the Desktop's active configuration); empty or `"default"` is the part
/// as written.
pub fn compile_options(options: &str) -> Option<String> {
    let value: Value = serde_json::from_str(options).ok()?;
    value
        .get("configuration")
        .and_then(Value::as_str)
        .filter(|c| !c.is_empty() && *c != "default")
        .map(str::to_owned)
}

/// [`compile_json`] with a part's active configuration.
pub fn compile_json_in(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> String {
    compile_json_known(path, text, files, configuration, &BTreeSet::new())
}

/// [`compile_json_in`] for a caller that holds the part displays whose digests are in `known`
/// (an assembly sends those prototypes `reused`; see [`compile_assembly_known`]). The answer's
/// `reads` are the files it was built from ([`reads`]).
pub fn compile_json_known(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    known: &BTreeSet<String>,
) -> String {
    let mut out = compile_answer(path, text, files, configuration, known);
    // Beside the answer's own fields, which are written already.
    if let (Some(reads), true) = (reads::json_of(path, text, files), out.ends_with('}')) {
        out.pop();
        out.push_str(&format!(",\"reads\":{reads}}}"));
    }
    out
}

fn compile_answer(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    known: &BTreeSet<String>,
) -> String {
    if path.ends_with(".drawing") {
        return crate::drawing::compile_json(path, text, files);
    }
    let out = if is_assembly(path) {
        match compile_assembly_known(path, text, files, configuration, known) {
            Ok((mut index, display, diagnostics)) => {
                crate::repairs::label_candidates(&mut index["diagnostics"]);
                // Built from the values held: `json!` would serialize a copy of the assembly's
                // display, which runs to hundreds of thousands of values.
                let mut out = serde_json::Map::new();
                out.insert(
                    "projection".into(),
                    crate::drawing::tagged("assembly", index),
                );
                out.insert(
                    "display".into(),
                    crate::drawing::tagged("assembly", display),
                );
                out.insert("diagnostics".into(), json!(diagnostics));
                out.insert("kernel".into(), json!(crate::kernel::name()));
                return crate::drawing::json_text(&Value::Object(out));
            }
            Err(diagnostics) => json!({ "diagnostics": diagnostics }),
        }
    } else {
        match compile_part_in_files(path, text, files, configuration) {
            Ok(mut part) => {
                crate::repairs::label_candidates(&mut part.projection["index"]["diagnostics"]);
                // What the part's library panels search: standard sizes and the project's
                // library files.
                part.projection["index"]["library"] = json!(library_entries(path, files));
                let mut out = json!({
                    "projection": { "kind": "part", "data": part.projection },
                    "display": { "kind": "part", "data": part.display },
                    "diagnostics": part.diagnostics,
                    "kernel": crate::kernel::name(),
                });
                // The analysis representation the Desktop draws on request.
                if let (Some(name), Some(map)) =
                    (crate::representation::requested(), out.as_object_mut())
                {
                    crate::representation::apply(path, text, configuration, &name, map);
                }
                out
            }
            Err(diagnostics) => json!({ "diagnostics": diagnostics }),
        }
    };
    out.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const BRACKET: &str = include_str!("../../tests/corpus/documents/bracket.part");

    #[test]
    fn a_part_compiles_from_its_text_to_a_projection_and_a_mesh() {
        let out: Value =
            serde_json::from_str(&compile_json("/p/bracket.part", BRACKET, &Files::new())).unwrap();
        assert_eq!(out["projection"]["kind"], "part");
        assert!(out["projection"]["data"]["index"]["features"]
            .as_array()
            .is_some_and(|f| !f.is_empty()));
        let bodies = out["display"]["data"]["bodies"].as_array().unwrap();
        assert!(!bodies.is_empty(), "the bracket has a body");
        let faces = bodies[0]["faces"].as_array().unwrap();
        assert!(!faces.is_empty());
        assert!(out["display"]["data"]["bounds"].is_object());
    }

    #[test]
    fn syntax_errors_are_diagnostics_at_utf16_offsets() {
        let out: Value = serde_json::from_str(&compile_json(
            "/p/x.part",
            "part x {\n  feature ±\n}\n",
            &Files::new(),
        ))
        .unwrap();
        assert!(out.get("projection").is_none());
        let d = &out["diagnostics"][0];
        assert_eq!(d["path"], "/p/x.part");
        assert!(d["start"].as_u64().unwrap() > 0);
    }

    #[test]
    fn an_assembly_draws_its_parts_from_their_text() {
        let assembly = "import { bracket } from \".\"\n\nassembly rig {\n    instance a : bracket\n    instance b : bracket = {\n        placement = offset(translation = [100 mm, 0 mm, 0 mm])\n    }\n}\n";
        // The parts are named in the assembly's folder: the host lists `/p/` and reads them, and
        // the release store beside them, which pinned revisions are read from.
        assert_eq!(
            dependencies("/p/rig.assembly", assembly),
            ["/p/", "/p/.runmat/releases/"]
        );
        let files: Files = [("/p/bracket.part".to_owned(), BRACKET.to_owned())].into();
        let out: Value =
            serde_json::from_str(&compile_json("/p/rig.assembly", assembly, &files)).unwrap();
        if out.get("projection").is_none() {
            panic!("{}", out["diagnostics"]);
        }
        assert_eq!(out["projection"]["kind"], "assembly");
        let occ = out["display"]["data"]["occurrences"].as_array().unwrap();
        assert_eq!(occ.len(), 2, "{}", out["diagnostics"]);
        let protos = out["display"]["data"]["prototypes"].as_array().unwrap();
        assert_eq!(protos.len(), 1, "one prototype for both occurrences");
        assert_eq!(protos[0]["shape"], "mesh");
    }

    /// Assemblies inside assemblies, through the files map (the Desktop's and the OCCT host's
    /// entry): a sub-assembly configured by input, two levels deep, in this folder and another.
    #[test]
    fn nested_assemblies_resolve_through_the_files_map() {
        let block = "part block {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [20 mm, 0 mm])\n        l2 = line(start = l1.end, end = [20 mm, 10 mm])\n        l3 = line(start = l2.end, end = [0 mm, 10 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature box = extrude(profile = sketch.s, distance = 5 mm)\n    output block = { body = feature.box.body }\n}\n";
        let unit = "import { block } from \"../lib\"\n\nassembly unit {\n    input gap : length = 10 mm\n    instance a : block\n    instance b : block = {\n        placement = offset(translation = [input.gap, 0 mm, 0 mm])\n    }\n}\n";
        let station = "import { unit } from \".\"\n\nassembly station {\n    instance u : unit = {\n        inputs = { gap = 50 mm }\n    }\n}\n";
        let top = "import { station, unit } from \"./sub\"\n\nassembly rig {\n    instance left : station\n    instance right : station = {\n        placement = offset(translation = [0 mm, 200 mm, 0 mm])\n    }\n    instance loose : unit\n}\n";
        let files: Files = [
            ("/p/lib/block.part".to_owned(), block.to_owned()),
            ("/p/sub/unit.assembly".to_owned(), unit.to_owned()),
            ("/p/sub/station.assembly".to_owned(), station.to_owned()),
            ("/p/rig.assembly".to_owned(), top.to_owned()),
        ]
        .into();
        for (path, text) in &files {
            if !path.ends_with(".assembly") {
                continue;
            }
            let out: Value = serde_json::from_str(&compile_json(path, text, &files)).unwrap();
            let errors: Vec<&Value> = out["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|d| d["severity"] == "error")
                .collect();
            assert!(errors.is_empty(), "{path}: {errors:?}");
            let want = match path.as_str() {
                "/p/rig.assembly" => 6,
                "/p/sub/station.assembly" | "/p/sub/unit.assembly" => 2,
                _ => unreachable!(),
            };
            let occ = out["display"]["data"]["occurrences"].as_array().unwrap();
            assert_eq!(occ.len(), want, "{path}: {}", out["diagnostics"]);
        }
    }

    #[test]
    fn paths_resolve_against_the_referencing_file() {
        let files: Files = [("/p/library/clip.part".to_owned(), String::new())].into();
        assert_eq!(
            resolve_path("/p/rig.assembly", "./a.part", &files),
            "/p/a.part"
        );
        assert_eq!(
            resolve_path("/p/sub/rig.assembly", "../a.part", &files),
            "/p/a.part"
        );
        assert_eq!(
            resolve_path("/p/sub/rig.assembly", "library/clip.part", &files),
            "/p/library/clip.part"
        );
    }

    #[test]
    fn a_reference_with_a_windows_root_is_absolute() {
        let files: Files = [("C:/p/library/clip.part".to_owned(), String::new())].into();
        for (from, reference, resolved) in [
            ("C:/p/rig.assembly", "./a.part", "C:/p/a.part"),
            ("C:/p/rig.assembly", "C:/p/sub/a.part", "C:/p/sub/a.part"),
            ("C:/p/rig.assembly", "D:/q/../a.part", "D:/a.part"),
            (
                "C:/p/sub/rig.assembly",
                "library/clip.part",
                "C:/p/library/clip.part",
            ),
        ] {
            assert_eq!(
                resolve_path(from, reference, &files),
                resolved,
                "{reference}"
            );
        }
    }
}

//! `.drawing` files compiled from their own text: the drawing document checked against the
//! parts and assemblies its views show, and those models' displays, which the sheet canvas
//! projects into each view.
//!
//! - **Models.** Every view names a model file; each is compiled from the text in `files`
//!   (parts on the reference kernel, assemblies over their parts), once per file.
//! - **Checking.** [`build_drawing_index`] runs against [`CompiledModels`]: a reference by name
//!   resolves when the drawn model has a body or face of that name; occurrence paths resolve
//!   against the assembly's resolved tree; properties read the part's output (`part_number`,
//!   `material`, its declared properties). References built from other references
//!   (`edges_between`, pieces) resolve when every name inside them does.
//! - **Lines.** A part's views are projected by the kernel's exact hidden-line removal
//!   ([`crate::hlr::exact`], OCCT); assemblies, and kernels without it, project their display
//!   meshes ([`crate::hlr`]).
//! - **Output.** `{ projection: { kind: "drawing", data }, models: { <file as written>:
//!   <display> }, diagnostics }`; a view whose model is missing or doesn't compile is reported
//!   as a warning and the sheet draws its frame without geometry.

pub mod auto;
mod cuts;
mod holes;
pub mod layout;
pub(crate) mod occurrences;
pub mod progress;
pub(crate) mod props;
pub mod title;
pub(crate) mod values;
mod view_picks;

use crate::runtime::{
    compile_assembly_indented, resolve_path, CompiledAssemblyWithIndentedBom, Diagnostic, Files,
    RegeneratedPart,
};
use runmat_cad::assembly::bom::Bom;
use runmat_cad::assembly::model::RelPath;
use runmat_cad::drawing::index::build_drawing_index;
use runmat_cad::drawing::{DrawingDocument, ModelRef, ModelReferences};
use runmat_cad::ids::{FeatureId, FilePath, PropertyName};
use runmat_cad::model::sheet_metal::FlatLayout;
use runmat_cad::model::PartDocument;
use runmat_cad::refs::name::EntityName;
use runmat_cad::refs::reference::Reference;
use runmat_cad::syntax::parse_drawing_in;
use runmat_language::semantic::workspace_path;
use serde_json::{json, Value};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// A grid line's plane as the sheet draws it: its anchor and the box it spans (mm).
type GridPlane = ([f64; 3], [[f64; 3]; 2]);

/// A part's PMI names: tolerances, sizes and locations (what a dimension's `pmi` may name), and datums.
type PmiNames = (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>);

/// An exploded view's moved occurrences: display path → exploded world transform (the rotation's
/// rows, then the translation, in metres).
type ExplodedPose = BTreeMap<String, Value>;

/// What the drawn models are, as checking reads them.
#[derive(Default)]
pub struct CompiledModels {
    /// File as the drawing wrote it → every body and face name, serialized.
    names: BTreeMap<String, BTreeSet<String>>,
    /// File → property name → text.
    properties: BTreeMap<String, BTreeMap<String, String>>,
    /// File → occurrence paths (assemblies).
    occurrences: BTreeMap<String, BTreeSet<String>>,
    /// Assembly file → each exploded view it declares → the occurrences that view moves, each
    /// with its exploded world transform (the display's layout).
    exploded: BTreeMap<String, BTreeMap<String, ExplodedPose>>,
    /// File → (tolerances, sizes and locations, datums) the part's PMI declares.
    pmi: BTreeMap<String, PmiNames>,
    /// File → each PMI tolerance's geometric characteristic, by name.
    characteristics: BTreeMap<String, BTreeMap<String, runmat_cad::pmi::Characteristic>>,
    /// File → the assembly's flat BOM (its index's), for BOM tables and balloons.
    boms: BTreeMap<String, Bom>,
    /// File → the assembly's indented BOM, for top-level and indented parts lists.
    indented: BTreeMap<String, Vec<runmat_cad::assembly::bom::IndentedRow>>,
    /// Assembly file → BOM item definition file → its properties (parts lists' description).
    item_properties: BTreeMap<String, BTreeMap<String, BTreeMap<String, String>>>,
    /// Part file → flat pattern or unfold feature → its layout, the outline as cut.
    flats: BTreeMap<String, BTreeMap<FeatureId, FlatLayout>>,
    /// Part file → each structural-member feature's cut list, in feature order.
    cut_lists: BTreeMap<String, Vec<(String, Vec<runmat_cad::model::weldment::CutListRow>)>>,
    /// The project root (the folder holding `runmat.toml`), which parts lists print files from.
    root: Option<String>,
    /// Assembly occurrences the annotations name, their faces placed in the assembly, by
    /// [`values::scoped_key`].
    scoped: BTreeMap<String, Value>,
    /// Occurrences grids read, by [`values::scoped_key`]: each datum their part publishes →
    /// the datum feature it names.
    published: BTreeMap<String, BTreeMap<String, String>>,
}

fn names_in(reference: &Value, out: &mut Vec<Value>) {
    match reference {
        Value::Object(o) => {
            if let Some(name) = o.get("name") {
                if o.contains_key("kind") {
                    out.push(name.clone());
                    return;
                }
            }
            for v in o.values() {
                names_in(v, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|v| names_in(v, out)),
        _ => {}
    }
}

impl ModelReferences for CompiledModels {
    fn resolve(
        &self,
        model: &ModelRef,
        reference: &Reference,
    ) -> Result<Vec<Vec<EntityName>>, String> {
        let file = model.file.as_str();
        let Some(known) = self.names.get(file) else {
            return Err(format!("{file} isn't compiled"));
        };
        let mut names = Vec::new();
        names_in(
            &serde_json::to_value(reference).unwrap_or(Value::Null),
            &mut names,
        );
        for name in &names {
            if !known.contains(&name.to_string()) {
                return Err(format!("names {name}, which {file} doesn't have"));
            }
        }
        if let Reference::Name { name, .. } = reference {
            return Ok(vec![vec![name.clone()]]);
        }
        Ok(vec![Vec::new()])
    }
    fn property(&self, model: &ModelRef, name: &PropertyName) -> Option<String> {
        self.properties
            .get(model.file.as_str())?
            .get(name.as_str())
            .cloned()
    }
    fn occurrence(&self, model: &ModelRef, path: &RelPath) -> bool {
        self.occurrences
            .get(model.file.as_str())
            .is_some_and(|o| o.contains(&path.to_string()))
    }
    fn resolve_in(
        &self,
        model: &ModelRef,
        path: &RelPath,
        reference: &Reference,
    ) -> Result<Vec<Vec<EntityName>>, String> {
        let file = model.file.as_str();
        let Some(scoped) = self
            .scoped
            .get(&values::scoped_key(file, &path.to_string()))
        else {
            return Err(format!(
                "can't be read: `{path}` has no faces in {file} (it draws as a box)"
            ));
        };
        let mut names = Vec::new();
        names_in(
            &serde_json::to_value(reference).unwrap_or(Value::Null),
            &mut names,
        );
        for name in names {
            let text = serde_json::from_value::<EntityName>(name)
                .ok()
                .and_then(|n| {
                    runmat_cad::syntax::refs::print_reference(&Reference::Name {
                        kind: runmat_cad::refs::name::TopoKind::Face,
                        name: n,
                    })
                });
            if !text.is_some_and(|t| occurrences::has_face(scoped, &t)) {
                return Err(format!("names a face the part of `{path}` doesn't have"));
            }
        }
        if let Reference::Name { name, .. } = reference {
            return Ok(vec![vec![name.clone()]]);
        }
        Ok(vec![Vec::new()])
    }
    fn published_datums(&self, model: &ModelRef, path: &RelPath) -> Option<BTreeSet<String>> {
        self.published
            .get(&values::scoped_key(model.file.as_str(), &path.to_string()))
            .map(|p| p.keys().cloned().collect())
    }
    fn pmi(&self, model: &ModelRef) -> PmiNames {
        self.pmi
            .get(model.file.as_str())
            .cloned()
            .unwrap_or_default()
    }
    fn tolerance_characteristic(
        &self,
        model: &ModelRef,
        name: &str,
    ) -> Option<runmat_cad::pmi::Characteristic> {
        self.characteristics
            .get(model.file.as_str())?
            .get(name)
            .copied()
    }
    fn bom(&self, model: &ModelRef) -> Option<Bom> {
        self.boms.get(model.file.as_str()).cloned()
    }
    fn indented_bom(
        &self,
        model: &ModelRef,
    ) -> Option<Vec<runmat_cad::assembly::bom::IndentedRow>> {
        self.indented.get(model.file.as_str()).cloned()
    }
    fn exploded_views(&self, model: &ModelRef) -> BTreeSet<String> {
        self.exploded
            .get(model.file.as_str())
            .map(|views| views.keys().cloned().collect())
            .unwrap_or_default()
    }
    fn flat_layout(&self, model: &ModelRef, feature: &FeatureId) -> Option<FlatLayout> {
        self.flats.get(model.file.as_str())?.get(feature).cloned()
    }
    fn cut_lists(
        &self,
        model: &ModelRef,
    ) -> Option<Vec<(String, Vec<runmat_cad::model::weldment::CutListRow>)>> {
        self.cut_lists.get(model.file.as_str()).cloned()
    }
    fn item_property(
        &self,
        model: &ModelRef,
        item: &runmat_cad::assembly::bom::BomItem,
        name: &PropertyName,
    ) -> Option<String> {
        let items = self.item_properties.get(model.file.as_str())?;
        let definition = item.definition.to_string();
        items
            .get(&props::item_key(&definition, &item.configuration))
            .or_else(|| items.get(&definition))?
            .get(name.as_str())
            .cloned()
    }

    /// The defining file relative to the project root, or to the drawn model's folder in a
    /// workspace with no `runmat.toml`.
    fn item_definition(
        &self,
        model: &ModelRef,
        item: &runmat_cad::assembly::bom::BomItem,
    ) -> String {
        let file = item.definition.file.as_str();
        let base = self
            .root
            .clone()
            .unwrap_or_else(|| workspace_path::folder_of(model.file.as_str()).to_owned());
        let relative = match file.strip_prefix(base.as_str()) {
            Some(rest) if !base.is_empty() && rest.starts_with('/') => &rest[1..],
            _ => file,
        };
        match &item.definition.part {
            Some(p) => format!("{relative}#{p}"),
            None => relative.to_owned(),
        }
    }
}

fn model_files(path: &str, text: &str, files: &Files) -> Vec<String> {
    let scope = crate::runtime::module_scope(path, text, files);
    let Some(doc) = parse_drawing_in(path, text, &scope).document else {
        return Vec::new();
    };
    let mut seen = BTreeSet::new();
    doc.views
        .iter()
        .map(|v| v.model.file.as_str().to_owned())
        .filter(|f| seen.insert(f.clone()))
        .collect()
}

/// The folders and model files a drawing's views can name (`runmat_cad::modules::dependencies`),
/// and the SVG files its title-block logos read.
pub fn dependencies(path: &str, text: &str) -> Vec<String> {
    let mut out = runmat_cad::modules::dependencies(path, text);
    // The SVG files its title-block logos draw.
    for file in title::image_files(path, text) {
        if !out.contains(&file) {
            out.push(file);
        }
    }
    out
}

/// [`dependencies`] resolved among `files`: the model files the views show in place of the
/// folders they're named in, and the title-block images.
pub fn dependency_files(path: &str, text: &str, files: &Files) -> Vec<String> {
    let mut out: Vec<String> = dependencies(path, text)
        .into_iter()
        .filter(|d| !d.ends_with('/'))
        .collect();
    for file in model_files(path, text, files) {
        let at = resolve_path(path, &file, files);
        if !out.contains(&at) {
            out.push(at);
        }
    }
    out
}

/// `compile` for a `.drawing`, as JSON.
pub fn compile_json(path: &str, text: &str, files: &Files) -> String {
    compile_json_in(path, text, files, None)
}

/// [`compile_json`] with every part the drawing shows regenerated in the named configuration
/// `configuration` (a product family's sheet per configuration).
pub fn compile_json_in(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> String {
    let scope = crate::runtime::module_scope(path, text, files);
    let parsed = parse_drawing_in(path, text, &scope);
    // A new, empty file is an empty drawing named after the file: the editor shows its empty
    // prompt (Auto-drawing, add a view), not a syntax error.
    let empty = text.trim().is_empty().then(|| DrawingDocument {
        path: FilePath::new(path),
        formats: Vec::new(),
        sheets: Vec::new(),
        views: Vec::new(),
        annotations: Vec::new(),
        tables: Vec::new(),
    });
    let Some(document) = parsed.document.or(empty) else {
        let diagnostics: Vec<Value> = parsed
            .diagnostics
            .iter()
            .map(|d| json!({ "path": path, "start": d.span.start, "end": d.span.end, "severity": "error", "message": d.message }))
            .collect();
        return json!({ "diagnostics": diagnostics }).to_string();
    };
    let mut models = CompiledModels {
        root: scope.root.clone(),
        ..CompiledModels::default()
    };
    let mut displays = serde_json::Map::new();
    let mut documents: BTreeMap<String, PartDocument> = BTreeMap::new();
    // Each drawn part as regenerated, its bodies on the kernel that made them.
    let mut exact: BTreeMap<String, Rc<RegeneratedPart>> = BTreeMap::new();
    // Each drawn model's input, which its views' projections are kept by (progress.rs).
    let mut model_keys: BTreeMap<String, String> = BTreeMap::new();
    let stage = progress::stage();
    let mut problems: Vec<Diagnostic> = Vec::new();
    let warn = |code: &str, message: String| Diagnostic {
        code: code.to_string(),
        path: path.to_owned(),
        start: 0,
        end: 0,
        severity: "warning".into(),
        message,
    };
    let fail = |code: &str, message: String| Diagnostic {
        severity: "error".into(),
        ..warn(code, message)
    };
    for file in model_files(path, text, files) {
        let at = resolve_path(path, &file, files);
        let Some(source) = files.get(&at) else {
            problems.push(warn(
                "cad.xref.unknown_file",
                format!("{file} isn't in the workspace, so its views are empty"),
            ));
            continue;
        };
        // The sheet stage paints the sheets before any model is regenerated. A part's declared
        // properties come from its text, so the title block and notes read as they will.
        if stage == progress::Stage::Sheet {
            if let Some(props) = at
                .ends_with(".part")
                .then(|| progress::declared_properties(&at, source, configuration))
                .flatten()
            {
                models.properties.insert(file.clone(), props);
            }
            continue;
        }
        if at.ends_with(".assembly") {
            model_keys.insert(
                file.clone(),
                progress::model_key(&at, source, None, Some(files)),
            );
            match compile_assembly_indented(&at, source, files) {
                Ok(CompiledAssemblyWithIndentedBom {
                    index,
                    display,
                    diagnostics,
                    indented_bom: indented,
                }) => {
                    // The assembly's errors leave its views without what failed to build: the
                    // drawing says so, with the first error, the way the assembly's editor does.
                    let errors: Vec<&Diagnostic> = diagnostics
                        .iter()
                        .filter(|d| d.severity == "error")
                        .collect();
                    if let Some(first) = errors.first() {
                        problems.push(fail(
                            "cad.xref.publisher_broken",
                            format!(
                                "{file} has {} error{}, so its views leave out what didn't build; the first, in {}: {}",
                                errors.len(),
                                if errors.len() == 1 { "" } else { "s" },
                                first.path,
                                first.message
                            ),
                        ));
                    }
                    let table = |d: &&Diagnostic| d.code == "cad.xref.publisher_table";
                    problems.extend(diagnostics.iter().filter(table).cloned());
                    models.indented.insert(file.clone(), indented);
                    let occ = index["occurrences"]
                        .as_array()
                        .map(|rows| {
                            rows.iter()
                                .filter_map(|r| r["path"].as_str().map(str::to_owned))
                                .collect()
                        })
                        .unwrap_or_default();
                    models.occurrences.insert(file.clone(), occ);
                    models
                        .exploded
                        .insert(file.clone(), exploded_poses(&index["exploded"]));
                    if let Ok(bom) = serde_json::from_value::<Bom>(index["bom"].clone()) {
                        models
                            .item_properties
                            .insert(file.clone(), props::item_properties(&at, &bom, files));
                        models.boms.insert(file.clone(), bom);
                    }
                    models.names.insert(file.clone(), BTreeSet::new());
                    displays.insert(file.clone(), tagged("assembly", display));
                }
                Err(_) => problems.push(warn(
                    "cad.xref.publisher_broken",
                    format!("{file} doesn't compile, so its views are empty"),
                )),
            }
            continue;
        }
        model_keys.insert(
            file.clone(),
            progress::part_key(&at, source, configuration, files),
        );
        match progress::regenerated_part(&at, source, configuration, files) {
            Ok(part) => {
                // A part's errors leave its views without what its failed features make: the
                // drawing says so, as it does for an assembly.
                let found = crate::runtime::regen_diagnostics(&at, &part);
                let errors: Vec<&Diagnostic> =
                    found.iter().filter(|d| d.severity == "error").collect();
                if let Some(first) = errors.first() {
                    let line = crate::exchange::line_of(source, first.start as u32);
                    problems.push(fail(
                        "cad.xref.publisher_broken",
                        format!(
                            "{file} has {} error{}, so its views leave out what didn't build; the first, on line {line}: {}",
                            errors.len(),
                            if errors.len() == 1 { "" } else { "s" },
                            first.message
                        ),
                    ));
                }
                for table in crate::runtime::unread_tables(&at, &part.document, files) {
                    problems.push(warn("cad.xref.publisher_table", format!("{file}: {table}")));
                }
                let mut names = BTreeSet::new();
                for body in &part.index.bodies {
                    for name in body.names.iter().chain(body.faces.iter().flatten()) {
                        names.insert(
                            serde_json::to_value(name)
                                .unwrap_or(Value::Null)
                                .to_string(),
                        );
                    }
                }
                models.names.insert(file.clone(), names);
                let props = props::output_properties(&part.document);
                models.properties.insert(file.clone(), props);
                let pmi = &part.document.pmi;
                models.pmi.insert(
                    file.clone(),
                    (
                        pmi.tolerances.iter().map(|t| t.name.clone()).collect(),
                        pmi.sizes
                            .iter()
                            .map(|t| t.name.clone())
                            .chain(pmi.locations.iter().map(|t| t.name.clone()))
                            .collect(),
                        pmi.datums.iter().map(|d| d.label.clone()).collect(),
                    ),
                );
                models.characteristics.insert(
                    file.clone(),
                    pmi.tolerances
                        .iter()
                        .map(|t| (t.name.clone(), t.characteristic))
                        .collect(),
                );
                let flats = part
                    .document
                    .features
                    .iter()
                    .filter_map(|f| {
                        Some((
                            f.id.clone(),
                            crate::exchange::flat::flat_layout_of(&part, &f.id)?,
                        ))
                    })
                    .collect();
                models.flats.insert(file.clone(), flats);
                let cut_lists: Vec<_> = part
                    .document
                    .features
                    .iter()
                    .filter_map(|f| match part.result.state.records.get(&f.id)? {
                        runmat_cad::regen::records::FeatureRecord::Weldment {
                            cut_list, ..
                        } if !cut_list.is_empty() => Some((f.id.to_string(), cut_list.clone())),
                        _ => None,
                    })
                    .collect();
                models.cut_lists.insert(file.clone(), cut_lists);
                documents.insert(file.clone(), part.document.clone());
                displays.insert(
                    file.clone(),
                    json!({ "kind": "part", "data": part.display }),
                );
                exact.insert(file.clone(), part);
            }
            Err(_) => problems.push(warn(
                "cad.xref.publisher_broken",
                format!("{file} doesn't compile, so its views are empty"),
            )),
        }
    }
    // The models as the output carries them (in the browser host, mesh arrays as references to
    // the bytes beside the JSON). The drawing measures and projects their numbers in place: its
    // readers take each mesh array through `wire::numbers`, which reads a reference from the
    // bytes, so no inline copy of an assembly's display (tens of megabytes) is held.
    let models_out = displays;
    let displays = &models_out;
    // The occurrences the annotations name: their faces placed in the assembly, and the datums
    // a grid's part publishes.
    for a in &document.annotations {
        let Some(view) = document.views.iter().find(|v| v.name == a.view) else {
            continue;
        };
        let file = view.model.file.as_str();
        let Some(display) = displays.get(file) else {
            continue;
        };
        use runmat_cad::drawing::AnnotationKind as K;
        let paths: Vec<&RelPath> = match &a.kind {
            K::Dimension { occurrences, .. } => occurrences.iter().collect(),
            K::Level {
                occurrence,
                on: Some(_),
                ..
            } if !occurrence.is_empty() => vec![occurrence],
            K::Level {
                occurrence,
                datum: Some(_),
                ..
            }
            | K::Grids { occurrence, .. } => {
                let key = values::scoped_key(file, &occurrence.to_string());
                models.published.entry(key).or_insert_with(|| {
                    occurrences::file_of(display, &occurrence.to_string())
                        .map(|part| {
                            let assembly = resolve_path(path, file, files);
                            published_datums(&resolve_path(&assembly, &part, files), files)
                        })
                        .unwrap_or_default()
                });
                Vec::new()
            }
            _ => Vec::new(),
        };
        for occurrence in paths {
            let key = values::scoped_key(file, &occurrence.to_string());
            if let Entry::Vacant(slot) = models.scoped.entry(key) {
                if let Some(s) = occurrences::scoped(display, &occurrence.to_string()) {
                    slot.insert(s);
                }
            }
        }
    }
    let index = build_drawing_index(
        &document,
        &models,
        &values::Values {
            displays,
            documents: &documents,
            units: document
                .formats
                .iter()
                .map(|f| f.units)
                .find(|u| !u.is_mm())
                .unwrap_or_default(),
            scoped: &models.scoped,
        },
    );
    let mut data = serde_json::to_value(&index).unwrap_or(Value::Null);
    // Each view's edges, visible and hidden, from the drawn model's display.
    let views = serde_json::to_value(&document.views).unwrap_or(Value::Null);
    let mut hlr = serde_json::Map::new();
    // A view's lines: exact on the part's kernel when it projects, else from the display.
    // `hidden`: whether the view draws hidden lines (a view that doesn't keeps none).
    // `tangent`: how the view draws tangent edges (`crate::hlr::tangent_edges`).
    let lines_of = |file: &str,
                    display: &Value,
                    axes: &crate::hlr::Axes,
                    hidden: bool,
                    tangent: runmat_cad::drawing::TangentEdges|
     -> crate::hlr::ViewLines {
        exact
            .get(file)
            .and_then(|part| {
                let bodies: Vec<_> = part
                    .result
                    .state
                    .bodies
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| {
                        !runmat_cad::display::is_flat_pattern_body(&part.result, *index)
                            || lists_body(display, *index)
                    })
                    .map(|(_, b)| (&b.handle, runmat_cad::regen::kernel::Transform::IDENTITY))
                    .collect();
                crate::hlr::exact::view_lines(part.kernel.as_ref(), &bodies, display, axes, tangent)
            })
            .unwrap_or_else(|| crate::hlr::view_lines_drawn(display, axes, hidden))
    };
    for view in views.as_array().into_iter().flatten() {
        let (Some(name), Some(file)) = (view["name"].as_str(), view["model"]["file"].as_str())
        else {
            continue;
        };
        if let Some(full) = displays.get(file) {
            // The part's views draw the folded sheet; its flat pattern has a view of its own.
            let folded = (!shows_flat_pattern(&views, view))
                .then(|| without_flat_pattern(full))
                .flatten();
            let full = folded.as_ref().unwrap_or(full);
            // A view's projection is kept by its model's input and its definition (progress.rs).
            // A view this stage leaves pending comes anyway when the cache holds it; otherwise
            // it is only asked for, so a probe fetches it with the others.
            let sheet_scale = document
                .sheets
                .iter()
                .find(|s| view["sheet"] == s.name.as_str())
                .map(|s| s.scale)
                .filter(|s| s.1 != 0)
                .map(|s| s.0 as f64 / s.1 as f64);
            let key = model_keys
                .get(file)
                .map(|model| progress::view_key(model, &views, name, sheet_scale.unwrap_or(1.0)));
            if !stage.projects(name)
                && !key
                    .as_deref()
                    .is_some_and(crate::runtime::part_cache::holds)
            {
                if let Some(key) = &key {
                    crate::runtime::part_cache::want(key);
                }
                continue;
            }
            // A model with nothing to draw projects no lines: an error, not an empty view.
            if draws_nothing(full) {
                problems.push(fail(
                    "cad.drawing.view",
                    format!("view `{name}` draws nothing: {file} has no geometry to project"),
                ));
            }
            let shows_hidden =
                !matches!(view["display"].as_str(), Some("visible_lines" | "shaded"));
            let tangent = crate::hlr::tangent_edges(&views, name);
            let project = || -> Value {
                // The occurrences the view leaves out (`exclude`), and everything under them.
                let excluded: Vec<String> = document
                    .views
                    .iter()
                    .find(|v| v.name == name)
                    .map(|v| v.exclude.iter().map(|x| x.to_string()).collect())
                    .unwrap_or_default();
                let shown = without_occurrences(full, &excluded);
                // The exploded state the view shows: its moved occurrences at their exploded
                // transforms.
                let pose = document
                    .views
                    .iter()
                    .find(|v| v.name == name)
                    .and_then(|v| Some((v.exploded.as_ref()?, &v.model)))
                    .and_then(|(e, m)| Some((e, models.exploded.get(m.file.as_str())?.get(e)?)));
                let posed = pose
                    .and_then(|(_, moved)| with_transforms(shown.as_ref().unwrap_or(full), moved));
                let display = posed.as_ref().or(shown.as_ref()).unwrap_or(full);
                let kind = &view["kind"];
                let parent = kind["from"].as_str().unwrap_or("");
                let parent_axes = crate::hlr::axes(crate::hlr::orientation(&views, parent, 0));
                // The projection each view's lines are drawn in, so the sheet places dimensions and
                // callouts in the same frame (a section's and an auxiliary view's differ from their
                // parent's orientation).
                let mut drawn_in: Option<crate::hlr::Axes> = Some(parent_axes);
                let entry = match kind["view"].as_str() {
                    // A section through the plane the view names, seen across the parent's cutting
                    // line: the parent's right stays right and its depth becomes up.
                    Some("section") => {
                        drawn_in = Some(section_axes(
                            &parent_axes,
                            section_sides(&document, name).0,
                            section_sides(&document, name).1,
                        ));
                        section_entry(display, &document, name, &parent_axes, &views, parent)
                    }
                    // A detail: the parent's lines, clipped by the sheet to the circle around the
                    // centre the view names.
                    // A detail of a section shows the cut (its hatch and the faces beyond it), seen
                    // as the section sees it.
                    Some("detail") => {
                        let parent_kind = views
                            .as_array()
                            .and_then(|vs| vs.iter().find(|v| v["name"] == parent))
                            .map(|v| &v["kind"]);
                        let (axes, mut lines) = match parent_kind {
                            Some(pk) if pk["view"] == "section" => {
                                let from = pk["from"].as_str().unwrap_or("");
                                let from_axes =
                                    crate::hlr::axes(crate::hlr::orientation(&views, from, 0));
                                let mut cut = section_entry(
                                    display, &document, parent, &from_axes, &views, from,
                                );
                                if let Value::Object(o) = &mut cut {
                                    o.remove("cut");
                                }
                                (
                                    {
                                        let (other, vertical) = section_sides(&document, parent);
                                        section_axes(&from_axes, other, vertical)
                                    },
                                    cut,
                                )
                            }
                            _ => (
                                parent_axes,
                                serde_json::to_value(lines_of(
                                    file,
                                    display,
                                    &parent_axes,
                                    shows_hidden,
                                    tangent,
                                ))
                                .unwrap_or(Value::Null),
                            ),
                        };
                        let center = document
                            .views
                            .iter()
                            .find(|v| v.name == name)
                            .and_then(|v| match &v.kind {
                                runmat_cad::drawing::ViewKind::Detail {
                                    center, radius, ..
                                } => Some((center, radius)),
                                _ => None,
                            })
                            .and_then(|(center, radius)| {
                                Some((point_of(display, center)?, radius_mm(radius)?))
                            });
                        drawn_in = Some(axes);
                        if let (Some((c, r)), Value::Object(o)) = (center, &mut lines) {
                            o.insert(
                                "detail".into(),
                                json!({ "center": [dot(c, axes.u), dot(c, axes.v)], "radius": r }),
                            );
                            o.insert("picks".into(), view_picks::picks(display, &axes));
                        }
                        lines
                    }
                    // A flat pattern: the developed sheet (outline as cut, bend lines and notes,
                    // the bend table), in the layout's millimetres.
                    Some("flat_pattern") => {
                        let sheet = document
                            .views
                            .iter()
                            .find(|v| v.name == name)
                            .and_then(|v| {
                                let runmat_cad::drawing::ViewKind::FlatPattern { feature, .. } =
                                    &v.kind
                                else {
                                    return None;
                                };
                                let layout = models.flat_layout(&v.model, feature)?;
                                // A bend table listing the view draws beside it, as the view's own flag does.
                                let listed = document.tables.iter().any(|t| {
                                    matches!(&t.kind, runmat_cad::drawing::TableKind::Bend { view } if *view == v.name)
                                });
                                let mut kind = v.kind.clone();
                                if let runmat_cad::drawing::ViewKind::FlatPattern { bend_table, .. } = &mut kind {
                                    *bend_table |= listed;
                                }
                                runmat_cad::drawing::flat_pattern::view_sheet(&kind, &layout)
                            });
                        drawn_in = None;
                        json!({ "visible": [], "hidden": [], "flat": sheet })
                    }
                    // An auxiliary view: square to the face its edge shows edge-on in the parent.
                    Some("auxiliary") => {
                        let axes = document
                            .views
                            .iter()
                            .find(|v| v.name == name)
                            .and_then(|v| match &v.kind {
                                runmat_cad::drawing::ViewKind::Auxiliary { edge, .. } => {
                                    runmat_cad::syntax::refs::print_reference(edge)
                                }
                                _ => None,
                            })
                            .and_then(|r| view_picks::auxiliary_axes(display, &parent_axes, &r))
                            .unwrap_or(parent_axes);
                        drawn_in = Some(axes);
                        let mut lines = serde_json::to_value(lines_of(
                            file,
                            display,
                            &axes,
                            shows_hidden,
                            tangent,
                        ))
                        .unwrap_or(Value::Null);
                        if let Value::Object(o) = &mut lines {
                            o.insert("picks".into(), view_picks::picks(display, &axes));
                        }
                        lines
                    }
                    // A broken-out section: the parent's lines with the cut inside its boundary.
                    Some("broken_out") => {
                        let parent_lines =
                            lines_of(file, display, &parent_axes, shows_hidden, tangent);
                        let cut = document
                            .views
                            .iter()
                            .find(|v| v.name == name)
                            .and_then(|v| match &v.kind {
                                runmat_cad::drawing::ViewKind::BrokenOut {
                                    boundary,
                                    depth,
                                    ..
                                } => Some((boundary.clone(), radius_mm(depth)?)),
                                _ => None,
                            });
                        let lines = match cut {
                            Some((boundary, depth)) => view_picks::broken_out(
                                display,
                                &parent_axes,
                                &parent_lines,
                                &boundary,
                                depth,
                            ),
                            None => parent_lines,
                        };
                        let mut lines = serde_json::to_value(lines).unwrap_or(Value::Null);
                        if let Value::Object(o) = &mut lines {
                            o.insert("picks".into(), view_picks::picks(display, &parent_axes));
                        }
                        lines
                    }
                    _ => {
                        let axes = crate::hlr::axes(crate::hlr::orientation(&views, name, 0));
                        drawn_in = Some(axes);
                        let mut lines = serde_json::to_value(lines_of(
                            file,
                            display,
                            &axes,
                            shows_hidden,
                            tangent,
                        ))
                        .unwrap_or(Value::Null);
                        // What a click on each line means (the face it shows edge-on, or the edge).
                        if let Value::Object(o) = &mut lines {
                            o.insert("picks".into(), view_picks::picks(display, &axes));
                        }
                        lines
                    }
                };
                let mut entry = entry;
                if let (Some(a), Value::Object(o)) = (drawn_in, &mut entry) {
                    o.insert(
                        "axes".into(),
                        json!({ "u": a.u, "v": a.v, "depth": a.depth }),
                    );
                }
                // As few points as the sheet needs at the view's scale; hidden lines only where
                // the view draws them.
                let ratio = |v: &Value| {
                    v.as_array()
                        .filter(|a| a.len() == 2)
                        .and_then(|a| Some(a[0].as_f64()? / a[1].as_f64().filter(|d| *d != 0.0)?))
                };
                let scale = ratio(&view["scale"]).or(sheet_scale).unwrap_or(1.0);
                crate::hlr::thin::thin(&mut entry, scale, shows_hidden);
                // How it drew tangent edges, its own setting or its orientation's default, so the
                // view's Properties show what the sheet draws.
                if let Value::Object(o) = &mut entry {
                    o.insert("tangent_edges".into(), tangent.word().into());
                    // The exploded state it drew, so the sheet places balloons on the moved
                    // occurrences and the view's Properties show the state.
                    if let Some((e, moved)) = pose {
                        o.insert(
                            "exploded".into(),
                            json!({ "name": e, "occurrences": moved }),
                        );
                    }
                }
                entry
            };
            // Where the view shows the components its balloons name, kept apart from the lines, so
            // a new balloon doesn't project the view again.
            let on = progress::balloon_components(&document, name);
            let balloon_key = key.as_deref().map(|key| progress::balloon_key(key, &on));
            let entry = match key {
                Some(key) => match crate::runtime::part_cache::view_lines(key, project) {
                    Some(entry) => entry,
                    // A probe left it out: the page fetches it, then compiles again.
                    None => continue,
                },
                None => project(),
            };
            let mut entry = entry;
            if !on.is_empty() && full["kind"] == "assembly" {
                if let Value::Object(o) = &mut entry {
                    let shown = || balloon_points(full, &document, &models, name, &on, o, &hlr);
                    let found = match balloon_key {
                        Some(key) => crate::runtime::part_cache::view_lines(key, shown),
                        None => Some(shown()),
                    };
                    if let Some(found) = found {
                        o.insert("balloons".into(), found);
                    }
                }
            }
            hlr.insert(name.to_owned(), entry);
        }
    }
    // Where each dimension's references sit in the model (mm): the sheet measures between them.
    let mut anchors = serde_json::Map::new();
    // And how far each planar reference reaches (its box, mm), so extension lines start at the
    // feature's end nearest the dimension line. Holes and edges have none: their extension
    // lines leave the anchor (a hole's centre line).
    let mut extents = serde_json::Map::new();
    let mut radii = serde_json::Map::new();
    // An angular dimension's two planar faces' normals, so the sheet draws its arc between the
    // lines the faces show edge-on.
    let mut normals = serde_json::Map::new();
    // A diameter or radius dimension's cylinder: its axis, radius and the span of its face along
    // the axis (mm, from the anchor), so a view that shows the cylinder side-on dimensions it
    // across its two outline lines.
    let mut cylinders = serde_json::Map::new();
    // Door swings by annotation id (leaf and arc, mm in the assembly), and grids' planes.
    let mut swings = serde_json::Map::new();
    let mut grid_texts: BTreeMap<String, Vec<GridPlane>> = BTreeMap::new();
    // Level marks on datums: their height (mm), which the compile prints as the mark's text.
    let mut level_texts: BTreeMap<String, f64> = BTreeMap::new();
    // Linear dimensions on one line: the line's length (mm), which the compile prints as the
    // dimension's text.
    let mut line_texts: BTreeMap<String, f64> = BTreeMap::new();
    for a in &document.annotations {
        let Some(view) = document.views.iter().find(|v| v.name == a.view) else {
            continue;
        };
        let Some(display) = displays.get(view.model.file.as_str()) else {
            continue;
        };
        let file = view.model.file.as_str();
        let scoped = |path: &RelPath| {
            models
                .scoped
                .get(&values::scoped_key(file, &path.to_string()))
        };
        match &a.kind {
            // A level mark starts at its face's height.
            runmat_cad::drawing::AnnotationKind::Level {
                on,
                datum,
                occurrence,
                ..
            } => {
                let at = if occurrence.is_empty() {
                    Some(display)
                } else {
                    scoped(occurrence)
                };
                let point = match (on, datum) {
                    (Some(on), _) => at.and_then(|d| point_of(d, on)),
                    (None, Some(datum)) => {
                        let feature = models
                            .published
                            .get(&values::scoped_key(file, &occurrence.to_string()))
                            .and_then(|p| p.get(datum))
                            .cloned()
                            .unwrap_or_else(|| datum.clone());
                        let plane = occurrences::datum_planes(
                            display,
                            &occurrence.to_string(),
                            std::slice::from_ref(&feature),
                        )
                        .pop()
                        .flatten();
                        if let Some((c, _)) = plane {
                            level_texts.insert(a.id.clone(), c[2]);
                        }
                        plane.map(|(c, _)| c)
                    }
                    _ => None,
                };
                if let Some(p) = point {
                    anchors.insert(a.id.clone(), json!([p]));
                }
                continue;
            }
            // Grids: each datum plane's centre and box, measured as a chain between neighbours.
            runmat_cad::drawing::AnnotationKind::Grids {
                occurrence, datums, ..
            } => {
                let features: Vec<String> = datums
                    .iter()
                    .map(|d| {
                        models
                            .published
                            .get(&values::scoped_key(file, &occurrence.to_string()))
                            .and_then(|p| p.get(d))
                            .cloned()
                            .unwrap_or_else(|| d.clone())
                    })
                    .collect();
                let planes: Option<Vec<_>> =
                    occurrences::datum_planes(display, &occurrence.to_string(), &features)
                        .into_iter()
                        .collect();
                let Some(planes) = planes else {
                    problems.push(warn(
                        "cad.drawing.view",
                        format!(
                            "grids `{}`: `{occurrence}` draws no plane for one of {}",
                            a.id,
                            datums.join(", ")
                        ),
                    ));
                    continue;
                };
                anchors.insert(
                    a.id.clone(),
                    json!(planes.iter().map(|(c, _)| c).collect::<Vec<_>>()),
                );
                extents.insert(
                    a.id.clone(),
                    json!(planes.iter().map(|(_, b)| b).collect::<Vec<_>>()),
                );
                grid_texts.insert(a.id.clone(), planes);
                continue;
            }
            runmat_cad::drawing::AnnotationKind::DoorSwing { door, hinge, swing } => {
                if let Some(s) = occurrences::door_swing(display, &door.to_string(), *hinge, *swing)
                {
                    swings.insert(a.id.clone(), s);
                }
                continue;
            }
            _ => {}
        }
        // Frames, datum symbols, finish marks and note leaders point at what they annotate.
        if let Some(target) =
            values::leader_target(&a.kind, documents.get(view.model.file.as_str()))
        {
            if let Some(p) = point_of(display, &target) {
                anchors.insert(a.id.clone(), json!([p]));
                extents.insert(a.id.clone(), json!([extent_of(display, &target)]));
                // A cylinder's radius (mm), so the leader ends on the bore, not its boss.
                if let Some(r) = values::radius_of(display, &target) {
                    radii.insert(a.id.clone(), json!(r));
                }
            }
            continue;
        }
        let no_occurrences = Vec::new();
        let (references, condition, on) = match &a.kind {
            runmat_cad::drawing::AnnotationKind::Dimension {
                references,
                condition,
                occurrences,
                ..
            } => (references, *condition, occurrences),
            runmat_cad::drawing::AnnotationKind::Centerline { between } => (
                between,
                runmat_cad::drawing::ArcCondition::Center,
                &no_occurrences,
            ),
            _ => continue,
        };
        // Each reference's model: the drawn part, or its occurrence of the drawn assembly.
        let models_of: Option<Vec<&Value>> = (0..references.len())
            .map(|i| {
                if on.is_empty() {
                    Some(display)
                } else {
                    scoped(on.get(i)?)
                }
            })
            .collect();
        let Some(models_of) = models_of else {
            continue;
        };
        let display = models_of.first().copied().unwrap_or(display);
        // A linear dimension on one line (a face the view shows edge-on): the line's two ends,
        // and its length as the compile's text for it.
        if let Some((ends, length)) = one_line(&a.kind, references, display, &hlr, &view.name) {
            anchors.insert(a.id.clone(), json!(ends));
            extents.insert(a.id.clone(), json!([null, null]));
            line_texts.insert(a.id.clone(), length);
            continue;
        }
        let points: Option<Vec<[f64; 3]>> = references
            .iter()
            .zip(&models_of)
            .map(|(r, d)| point_of(d, r))
            .collect();
        if let Some(mut points) = points {
            values::arc_anchors(display, references, &mut points, condition);
            anchors.insert(a.id.clone(), json!(points));
            let boxes: Vec<Value> = references
                .iter()
                .zip(&models_of)
                .map(|(r, d)| extent_of(d, r))
                .collect();
            extents.insert(a.id.clone(), Value::Array(boxes));
            if let (
                runmat_cad::drawing::AnnotationKind::Dimension {
                    style:
                        runmat_cad::drawing::DimensionStyle::Diameter
                        | runmat_cad::drawing::DimensionStyle::Radius,
                    ..
                },
                [r],
                [p],
            ) = (&a.kind, references.as_slice(), points.as_slice())
            {
                if let Some(c) = cylinder_of(display, r, *p) {
                    cylinders.insert(a.id.clone(), c);
                }
                // The arc's radius (mm), so the leader's arrow ends on the arc, not at its
                // centre (a fillet or corner arc has no center mark to take it from).
                if let Some(rad) = values::radius_of(display, r) {
                    radii.insert(a.id.clone(), json!(rad));
                }
            }
            if matches!(
                &a.kind,
                runmat_cad::drawing::AnnotationKind::Dimension {
                    style: runmat_cad::drawing::DimensionStyle::Angular,
                    ..
                }
            ) {
                let ns: Vec<Value> = references.iter().map(|r| normal_of(display, r)).collect();
                normals.insert(a.id.clone(), Value::Array(ns));
            }
        }
    }
    if !stage.partial() {
        problems.extend(cuts::sections_that_cut_nothing(
            path,
            &document,
            &hlr,
            &parsed.spans,
        ));
    }
    let titles = title::title_layouts(path, &document, &index.title_blocks, files, &mut problems);
    // Each sheet's drafting style from its format's standard: text height, arrows, extension
    // lines, dimension offsets, figure orientation and line weights. Exports and the Desktop
    // sheet draw annotations by it.
    let styles: serde_json::Map<String, Value> = document
        .sheets
        .iter()
        .filter_map(|sheet| {
            let format = document.formats.iter().find(|f| f.name == sheet.format)?;
            Some((
                sheet.name.clone(),
                serde_json::to_value(format.standard.style()).ok()?,
            ))
        })
        .collect();
    if let Value::Object(o) = &mut data {
        o.insert("title_layouts".into(), titles);
        o.insert("styles".into(), Value::Object(styles));
        o.insert("hlr".into(), Value::Object(hlr));
        // Views still to come (a staged compile, progress.rs): the sheet draws them as pending.
        if stage.partial() {
            o.insert("pending".into(), Value::Bool(true));
        }
        o.insert("anchors".into(), Value::Object(anchors));
        o.insert("extents".into(), Value::Object(extents));
        o.insert("radii".into(), Value::Object(radii));
        o.insert("normals".into(), Value::Object(normals));
        o.insert("cylinders".into(), Value::Object(cylinders));
        o.insert("swings".into(), Value::Object(swings));
        // A grid row's text: the distance between each grid and the next, along the line
        // through their centres.
        if let Some(Value::Object(texts)) = o.get_mut("text") {
            let units = document
                .formats
                .iter()
                .map(|f| f.units)
                .find(|u| !u.is_mm())
                .unwrap_or_default();
            for (id, planes) in &grid_texts {
                let bays: Vec<String> = planes
                    .windows(2)
                    .map(|w| {
                        let d: f64 = (0..3).map(|i| (w[1].0[i] - w[0].0[i]).powi(2)).sum();
                        units.length(d.sqrt())
                    })
                    .collect();
                texts.insert(id.clone(), Value::String(bays.join(" · ")));
            }
            for (id, z) in &level_texts {
                texts.insert(
                    id.clone(),
                    Value::String(format!("EL. {}", units.elevation(*z))),
                );
            }
            for (id, length) in &line_texts {
                let reference = document.annotations.iter().any(|a| {
                    a.id == *id
                        && matches!(
                            a.kind,
                            runmat_cad::drawing::AnnotationKind::Dimension {
                                reference: true,
                                ..
                            }
                        )
                });
                let value = units.length(*length);
                let text = if reference {
                    format!("({value})")
                } else {
                    value
                };
                texts.insert(id.clone(), Value::String(text));
            }
        }
        o.insert(
            "hole_tables".into(),
            holes::hole_tables(&document, &exact, displays),
        );
    }
    // The sheets laid out once, here: the Desktop's sheet and every export draw this layout.
    let mut layouts = layout::layouts(&data, displays);
    // A staged sheet draws nothing for a view still to come but its label (progress.rs).
    if stage.partial() {
        progress::hold_back_pending(
            &mut layouts,
            &document,
            data["hlr"].as_object().unwrap_or(&serde_json::Map::new()),
        );
    }
    if let Value::Object(o) = &mut data {
        o.insert("layouts".into(), layouts);
    }
    // The models' numbers as JSON values and the regenerated parts are done with: free them
    // before the answer is written, the step that holds the most at once.
    drop(exact);
    drop(documents);
    let mut answer = serde_json::Map::new();
    answer.insert("projection".into(), tagged("drawing", data));
    // A staged compile's sheet draws from its layout alone; the models come with the last stage.
    if !stage.partial() {
        answer.insert("models".into(), Value::Object(models_out));
    }
    answer.insert(
        "diagnostics".into(),
        serde_json::to_value(&problems).unwrap_or(Value::Null),
    );
    json_text(&Value::Object(answer))
}

/// The datums the part file `at` publishes, each with the datum feature it names (a skeleton's
/// `grid_1` → `grid_1`).
fn published_datums(at: &str, files: &Files) -> BTreeMap<String, String> {
    let Some(source) = files.get(at) else {
        return BTreeMap::new();
    };
    let Some(document) = runmat_cad::syntax::parse_part(at, source).document else {
        return BTreeMap::new();
    };
    document
        .publishes
        .iter()
        .filter_map(|p| {
            let feature = serde_json::to_value(&p.target).ok()?["datum"]["feature"]
                .as_str()?
                .to_owned();
            Some((p.name.to_string(), feature))
        })
        .collect()
}

/// `{ "kind": kind, "data": data }`, holding `data` as it is: `json!` would serialize a copy of
/// it, and a drawing's data and an assembly's display run to hundreds of thousands of values.
pub(crate) fn tagged(kind: &str, data: Value) -> Value {
    let mut out = serde_json::Map::new();
    out.insert("kind".into(), Value::from(kind));
    out.insert("data".into(), data);
    Value::Object(out)
}

/// `value` as compact JSON text, written once into a buffer of its exact size. Growing the
/// buffer by doubling holds the old and the new buffer while it copies, up to three times the
/// text (an assembly drawing's text runs to tens of megabytes). One byte more is left for the
/// NUL the host adds when it hands the text out as a C string.
pub(crate) fn json_text(value: &Value) -> String {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    if serde_json::to_writer(&mut count, value).is_err() {
        return value.to_string();
    }
    let mut out = Vec::with_capacity(count.0 + 1);
    match serde_json::to_writer(&mut out, value).map(|()| String::from_utf8(out)) {
        Ok(Ok(text)) => text,
        _ => value.to_string(),
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn radius_mm(v: &runmat_cad::value::ValueExpr) -> Option<f64> {
    runmat_cad::units::length_mm(v)
}

/// A model point (mm) a reference names: a cylindrical face's axis at its middle, a face's
/// centre, or where two faces meet (`edges_between`, also after a blend rounded it away).
/// A planar reference's box `[min, max]` (mm), or null for cylinders and edges.
/// A planar face's normal, or null for any other reference.
fn normal_of(display: &Value, reference: &runmat_cad::refs::reference::Reference) -> Value {
    runmat_cad::syntax::refs::print_reference(reference)
        .and_then(|text| values::face(display, &text).map(|(_, surface)| surface["normal"].clone()))
        .filter(Value::is_array)
        .unwrap_or(Value::Null)
}

/// A cylindrical reference's axis, radius and the span of its face along the axis from `at`
/// (mm): `{ axis, radius, span: [from, to] }`.
fn cylinder_of(
    display: &Value,
    reference: &runmat_cad::refs::reference::Reference,
    at: [f64; 3],
) -> Option<Value> {
    let text = runmat_cad::syntax::refs::print_reference(reference)?;
    let (pts, surface) = values::face(display, &text)?;
    let (_, d, r) = values::cylinder(surface)?;
    let along = |p: &[f64; 3]| (0..3).map(|i| (p[i] - at[i]) * d[i]).sum::<f64>();
    let lo = pts.iter().map(along).fold(f64::MAX, f64::min);
    let hi = pts.iter().map(along).fold(f64::MIN, f64::max);
    (lo <= hi).then(|| json!({ "axis": d, "radius": r, "span": [lo, hi] }))
}

/// A linear dimension with one reference, a planar face the view shows edge-on as a line: the
/// line's two ends (mm) and its length, measured in the view's axes as the sheet draws it.
fn one_line(
    kind: &runmat_cad::drawing::AnnotationKind,
    references: &[Reference],
    display: &Value,
    hlr: &serde_json::Map<String, Value>,
    view: &str,
) -> Option<([[f64; 3]; 2], f64)> {
    let runmat_cad::drawing::AnnotationKind::Dimension {
        style: runmat_cad::drawing::DimensionStyle::Linear,
        pmi: None,
        ..
    } = kind
    else {
        return None;
    };
    let [reference] = references else {
        return None;
    };
    let axes = &hlr.get(view)?["axes"];
    let (u, v) = (values::vec3(&axes["u"])?, values::vec3(&axes["v"])?);
    values::line_in_view(display, reference, u, v)
}

fn extent_of(display: &Value, reference: &runmat_cad::refs::reference::Reference) -> Value {
    let Some(text) = runmat_cad::syntax::refs::print_reference(reference) else {
        return Value::Null;
    };
    let Some((pts, surface)) = values::face(display, &text) else {
        return Value::Null;
    };
    if values::cylinder(surface).is_some() || pts.is_empty() {
        return Value::Null;
    }
    let lo = [0, 1, 2].map(|i| pts.iter().map(|p| p[i]).fold(f64::MAX, f64::min));
    let hi = [0, 1, 2].map(|i| pts.iter().map(|p| p[i]).fold(f64::MIN, f64::max));
    json!([lo, hi])
}

pub(crate) fn point_of(
    display: &Value,
    reference: &runmat_cad::refs::reference::Reference,
) -> Option<[f64; 3]> {
    use runmat_cad::refs::reference::Reference as R;
    let text = |r: &R| runmat_cad::syntax::refs::print_reference(r);
    let mean = |pts: &[[f64; 3]]| {
        let n = pts.len().max(1) as f64;
        [0, 1, 2].map(|i| pts.iter().map(|p| p[i]).sum::<f64>() / n)
    };
    if let R::EdgesBetween { a, b, .. } = reference {
        let (pa, _) = values::face(display, &text(a.as_ref())?)?;
        let (pb, _) = values::face(display, &text(b.as_ref())?)?;
        let mut best = (f64::MAX, [0.0; 3]);
        for p in &pa {
            for q in &pb {
                let d = (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>();
                if d < best.0 {
                    best = (d, [0, 1, 2].map(|i| (p[i] + q[i]) / 2.0));
                }
            }
        }
        return (best.0 < f64::MAX).then_some(best.1);
    }
    let (pts, surface) = values::face(display, &text(reference)?)?;
    if let Some((p, d, _)) = values::cylinder(surface) {
        let c = mean(&pts);
        let t = dot([c[0] - p[0], c[1] - p[1], c[2] - p[2]], d);
        return Some([0, 1, 2].map(|i| p[i] + d[i] * t));
    }
    Some(mean(&pts))
}

/// A section view's lines and hatch, and its cutting line on the parent view (at `v` in the
/// parent's view millimetres, with the label and the direction the arrows point).
/// A section's axes, seen across its parent's cutting line: the parent's right stays right and
/// its depth becomes up.
/// A section that keeps the other side looks the other way: toward the parent's bottom, the
/// parent's right still right and its depth down (a floor plan cut through a front elevation is
/// seen from above). A vertical cut looks toward the parent's right (the other side: its left),
/// with the parent's viewer side up: a vertical cut through a roof plan looks along the building
/// with the roof up.
fn section_axes(parent: &crate::hlr::Axes, other_side: bool, vertical: bool) -> crate::hlr::Axes {
    let neg = |a: [f64; 3]| a.map(|x| -x);
    if vertical {
        let depth = if other_side { neg(parent.u) } else { parent.u };
        let v = neg(parent.depth);
        // Right-handed like every view: u = depth × v.
        let u = [
            depth[1] * v[2] - depth[2] * v[1],
            depth[2] * v[0] - depth[0] * v[2],
            depth[0] * v[1] - depth[1] * v[0],
        ];
        return crate::hlr::Axes { u, v, depth };
    }
    if other_side {
        return crate::hlr::Axes {
            u: parent.u,
            v: parent.depth,
            depth: neg(parent.v),
        };
    }
    crate::hlr::Axes {
        u: parent.u,
        v: neg(parent.depth),
        depth: parent.v,
    }
}

/// How the section view `name` cuts: (keeps the other side, vertical cutting line).
fn section_sides(document: &runmat_cad::drawing::DrawingDocument, name: &str) -> (bool, bool) {
    document
        .views
        .iter()
        .find(|v| v.name == name)
        .and_then(|v| match v.kind {
            runmat_cad::drawing::ViewKind::Section {
                keep_other_side,
                vertical,
                ..
            } => Some((keep_other_side, vertical)),
            _ => None,
        })
        .unwrap_or((false, false))
}

fn section_entry(
    display: &Value,
    document: &runmat_cad::drawing::DrawingDocument,
    name: &str,
    parent: &crate::hlr::Axes,
    views: &Value,
    from: &str,
) -> Value {
    let Some((plane, label, offset, other_side, vertical)) = document
        .views
        .iter()
        .find(|v| v.name == name)
        .and_then(|v| match &v.kind {
            runmat_cad::drawing::ViewKind::Section {
                plane,
                label,
                offset,
                keep_other_side,
                vertical,
                ..
            } => Some((
                plane,
                label.clone(),
                offset.as_ref(),
                *keep_other_side,
                *vertical,
            )),
            _ => None,
        })
    else {
        return Value::Null;
    };
    let _ = views;
    use runmat_cad::model::{DatumRef, PlaneRef};
    let p0 = match plane {
        PlaneRef::Face { face } => point_of(display, face),
        // Every origin plane passes through the model's origin.
        PlaneRef::Datum {
            datum: DatumRef::OriginPlane { .. },
        } => Some([0.0; 3]),
        PlaneRef::Datum { .. } => None,
    };
    let Some(mut p0) = p0 else {
        return Value::Null;
    };
    // The cutting line's normal on the parent: its up, or its right for a vertical cut. The
    // offset moves the cut along it.
    let normal = if vertical { parent.u } else { parent.v };
    if let Some(offset) = offset {
        let Some(d) = radius_mm(offset) else {
            return Value::Null;
        };
        p0 = [0, 1, 2].map(|i| p0[i] + normal[i] * d);
    }
    let axes = section_axes(parent, other_side, vertical);
    let mut lines =
        serde_json::to_value(crate::hlr::section_lines(display, &axes, p0)).unwrap_or(Value::Null);
    if let Value::Object(o) = &mut lines {
        o.insert(
            "cut".into(),
            json!({ "view": from, "at": dot(p0, normal), "vertical": vertical, "label": label, "toward": [dot(axes.depth, parent.u), dot(axes.depth, parent.v)] }),
        );
        // What a click on the section's lines means, for the edges the cut leaves.
        o.insert(
            "picks".into(),
            view_picks::section_picks(display, &axes, p0),
        );
    }
    lines
}

#[cfg(test)]
pub(crate) mod tests;

/// Whether `view` is a flat pattern's view, or a detail of one.
fn shows_flat_pattern(views: &Value, view: &Value) -> bool {
    let flat = |v: &Value| v["kind"]["view"] == "flat_pattern";
    flat(view)
        || views
            .as_array()
            .into_iter()
            .flatten()
            .any(|v| v["name"] == view["kind"]["from"] && flat(v))
}

/// Whether the part display lists the regeneration's body `index`.
fn lists_body(display: &Value, index: usize) -> bool {
    display["data"]["bodies"]
        .as_array()
        .is_some_and(|bodies| bodies.iter().any(|b| b["index"] == index))
}

/// A part display without its flat pattern; `None` when it has none, or nothing else.
fn without_flat_pattern(display: &Value) -> Option<Value> {
    let data = display["data"].as_object()?;
    let bodies = data.get("bodies")?.as_array()?;
    let model: Vec<Value> = bodies
        .iter()
        .filter(|b| b["flat_pattern"] != true)
        .cloned()
        .collect();
    if model.is_empty() || model.len() == bodies.len() {
        return None;
    }
    let mut kept: serde_json::Map<String, Value> = data
        .iter()
        .filter(|(key, _)| *key != "bodies")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    kept.insert("bodies".into(), Value::Array(model));
    Some(tagged("part", Value::Object(kept)))
}

/// Whether a model's display holds no geometry a view could project: an assembly none of whose
/// occurrences places a meshed or boxed prototype, or a part with no bodies.
fn draws_nothing(display: &Value) -> bool {
    let data = &display["data"];
    if display["kind"] == "assembly" {
        let prototypes = data["prototypes"].as_array();
        let drawn = |i: Option<u64>| {
            i.and_then(|i| prototypes?.get(i as usize))
                .is_some_and(|p| matches!(p["shape"].as_str(), Some("mesh" | "box")))
        };
        !data["occurrences"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|o| drawn(o["prototype"].as_u64()))
    } else {
        data["bodies"].as_array().is_none_or(Vec::is_empty)
    }
}

/// Each exploded view in an assembly index's `exploded` array (`crate::exploded`) → the
/// occurrences it moves, by display path, with their exploded transforms.
fn exploded_poses(views: &Value) -> BTreeMap<String, ExplodedPose> {
    views
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| {
            let moved = v["occurrences"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|o| Some((o["path"].as_str()?.to_owned(), o["transform"].clone())))
                .collect();
            Some((v["name"].as_str()?.to_owned(), moved))
        })
        .collect()
}

/// An assembly display with the occurrences `moved` names at those transforms (an exploded
/// state); `None` when it moves nothing.
fn with_transforms(display: &Value, moved: &ExplodedPose) -> Option<Value> {
    if moved.is_empty() || display["kind"] != "assembly" {
        return None;
    }
    let mut out = display.clone();
    for occ in out["data"]["occurrences"].as_array_mut()? {
        if let Some(t) = occ["path"].as_str().and_then(|p| moved.get(p)) {
            occ["transform"] = t.clone();
        }
    }
    Some(out)
}

/// Where view `name`, whose projection is `entry`, shows each component in `on`: component path →
/// `{ points, hidden }` ([`crate::hlr::shown`]), in the frame the view's lines are drawn in.
/// `hlr`: the views projected so far (a detail of a section shows its parent's cut).
fn balloon_points(
    display: &Value,
    document: &runmat_cad::drawing::DrawingDocument,
    models: &CompiledModels,
    name: &str,
    on: &[String],
    entry: &serde_json::Map<String, Value>,
    hlr: &serde_json::Map<String, Value>,
) -> Value {
    let axis = |k: &str| values::vec3(&entry.get("axes")?[k]);
    let (Some(u), Some(v), Some(depth)) = (axis("u"), axis("v"), axis("depth")) else {
        return Value::Null;
    };
    let axes = crate::hlr::Axes { u, v, depth };
    let Some(view) = document.views.iter().find(|v| v.name == name) else {
        return Value::Null;
    };
    // The cut's height on its parent view, and which way along it the section looks, give the
    // cutting plane's depth in the section.
    let parent = match &view.kind {
        runmat_cad::drawing::ViewKind::Detail { from, .. } => {
            hlr.get(from.as_str()).and_then(|p| p.get("cut"))
        }
        _ => None,
    };
    let cut = entry.get("cut").or(parent).and_then(|cut| {
        let along = usize::from(cut["vertical"] != true);
        Some(cut["at"].as_f64()? * cut["toward"][along].as_f64()?)
    });
    let nothing = BTreeMap::new();
    let moved = view
        .exploded
        .as_ref()
        .and_then(|state| models.exploded.get(view.model.file.as_str())?.get(state))
        .unwrap_or(&nothing);
    let excluded: Vec<String> = view.exclude.iter().map(|x| x.to_string()).collect();
    let pose = crate::hlr::shown::Pose {
        moved,
        excluded: &excluded,
    };
    serde_json::to_value(crate::hlr::shown::shown(display, &axes, cut, on, &pose))
        .unwrap_or(Value::Null)
}

/// An assembly display without the occurrences at these paths or under them; `None` when the
/// view leaves nothing out.
fn without_occurrences(display: &Value, paths: &[String]) -> Option<Value> {
    if paths.is_empty() || display["kind"] != "assembly" {
        return None;
    }
    let mut out = display.clone();
    let occurrences = out["data"]["occurrences"].as_array_mut()?;
    occurrences.retain(|occ| {
        let path = occ["path"].as_str().unwrap_or("");
        !paths
            .iter()
            .any(|x| path == x || path.starts_with(&format!("{x}/")))
    });
    Some(out)
}

#[cfg(test)]
mod cut_list_tests;

#[cfg(test)]
mod exploded_tests;

#[cfg(test)]
mod exclude_tests {
    use super::{draws_nothing, without_occurrences};
    use serde_json::json;

    #[test]
    fn a_model_whose_occurrences_place_no_geometry_draws_nothing() {
        let assembly = |shape: &str| {
            json!({ "kind": "assembly", "data": {
                "prototypes": [{ "shape": "empty" }, { "shape": shape }],
                "occurrences": [{ "path": "a", "prototype": 0 }, { "path": "b", "prototype": 1 }]
            } })
        };
        assert!(draws_nothing(&assembly("empty")));
        assert!(!draws_nothing(&assembly("mesh")));
        assert!(!draws_nothing(&assembly("box")));
        assert!(draws_nothing(
            &json!({ "kind": "part", "data": { "bodies": [] } })
        ));
        assert!(!draws_nothing(
            &json!({ "kind": "part", "data": { "bodies": [{ "faces": [] }] } })
        ));
    }

    #[test]
    fn a_view_leaves_out_excluded_occurrences_and_everything_under_them() {
        let display = json!({ "kind": "assembly", "data": { "prototypes": [], "occurrences": [
            { "path": "housing" }, { "path": "lid" }, { "path": "lid_screw1" }, { "path": "pair/s1" }, { "path": "pair/s2" }, { "path": "pairs" }
        ] } });
        let shown = without_occurrences(&display, &["lid".into(), "pair".into()]).unwrap();
        let paths: Vec<_> = shown["data"]["occurrences"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["path"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(paths, ["housing", "lid_screw1", "pairs"]);
        assert!(without_occurrences(&display, &[]).is_none());
    }
}

#[cfg(test)]
mod section_side_tests {
    use super::section_axes;

    #[test]
    fn a_horizontal_cut_that_keeps_the_other_side_is_a_plan_seen_from_above() {
        let front = crate::hlr::axes("front");
        // As drawn by default: seen from below, the model above the cut.
        let up = section_axes(&front, false, false);
        assert_eq!((up.v, up.depth), ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]));
        // Keeping the other side: seen from above with north up, the model below the cut.
        let plan = section_axes(&front, true, false);
        assert_eq!(plan.u, [1.0, 0.0, 0.0]);
        assert_eq!((plan.v, plan.depth), ([0.0, 1.0, 0.0], [0.0, 0.0, -1.0]));
    }

    #[test]
    fn a_vertical_cut_through_a_plan_looks_along_the_building_with_the_roof_up() {
        let top = crate::hlr::axes("top");
        // Looking east, south on the right.
        let east = section_axes(&top, false, true);
        assert_eq!(east.depth, [1.0, 0.0, 0.0]);
        assert_eq!(east.v, [0.0, 0.0, 1.0]);
        assert_eq!(east.u, [0.0, -1.0, 0.0]);
        // The other side: looking west, north on the right.
        let west = section_axes(&top, true, true);
        assert_eq!(west.depth, [-1.0, 0.0, 0.0]);
        assert_eq!(west.u, [0.0, 1.0, 0.0]);
    }
}

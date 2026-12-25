//! `design.inspect`: a design's structure by name, so a client can address geometry and
//! circuitry the way the editor's Outline does.

use crate::check::display_value;
use crate::{kind_of, name_matches, text_of, DesignKind, Files, ToolError};
use runmat_cad::evaluate::{AnalysisRequest, AnalysisResult};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// A run's input values (`set`), shared with the other tools that regenerate a design.
#[path = "run_set.rs"]
pub mod run_set;
// Nested here while lib.rs holds another lane's work in progress.
#[cfg(feature = "m-values")]
pub mod m_values;
mod frame;
pub(crate) mod stance;
mod surface;
pub use surface::Ray;

/// What to read. Parts: `faces`, `regions`, `published`, `inputs`, `features`, `bodies`,
/// `mass`, `surface` (named, with `rays`). Assemblies: `occurrences`, `mates`, `bom`, `mass`,
/// `interference`, `surface` (named; `changed` and `rays`) and `stance` (named, with `contact`).
/// Circuits: `components`, `nets`,
/// `net_classes`, `bom`, `sheets`, `erc_power`, and with a board `rooms`, `footprints`, `layers`,
/// `unplaced` and `eco`. Drawings: `sheets`, `views`, `annotations`, `models` (the inputs of
/// the parts the views show).
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InspectInput {
    /// Workspace path of the design file.
    pub path: String,
    /// The sections to return; every section the file has when absent.
    #[serde(default)]
    pub sections: Option<Vec<String>>,
    /// Keep rows whose name, reference, path or designator matches (`*` globs; otherwise a
    /// case-insensitive substring). A filter that is a row's whole name or reference keeps only
    /// the rows it names exactly, so `feature.body.face.end` doesn't also return the faces
    /// whose references mention it.
    #[serde(default)]
    pub filter: Option<String>,
    /// Density for mass properties, kg/m³; with it, every body takes this density, in an
    /// assembly every part occurrence at any depth of sub-assemblies. Without it
    /// each part uses its own `density` property or material, as the Evaluate tab does. No
    /// density is assumed: a part with neither has its mass, centre of mass and inertia
    /// reported as unknown, with the reason (naming the material it looked for) in `notes`.
    #[serde(default)]
    pub density: Option<f64>,
    /// Input values for this run, by input name (`{"thickness": "3.5 mm"}`): the part or
    /// assembly regenerates with them; the file is not changed. An unknown name is an
    /// `unknown_input` error listing the declared inputs.
    #[serde(default)]
    pub set: Option<BTreeMap<String, String>>,
    /// At most this many rows per section (default 200).
    #[serde(default)]
    pub limit: Option<usize>,
    /// Assemblies, with the `interference` section: the occurrences a change added or moved
    /// (names or paths; `*` globs). Only the pairs one of them is in are checked, so the answer
    /// lists the overlaps the change brings and leaves out those the assembly already had
    /// between other parts.
    #[serde(default)]
    pub changed: Option<Vec<String>>,
    /// The `surface` section's rays: where each line from a point along a direction meets the
    /// bodies, with the face and its normal there. Give every ray a seating needs in one call.
    #[serde(default)]
    pub rays: Option<Vec<Ray>>,
    /// Assemblies, with the `stance` section: the components the assembly stands on (skid
    /// tubes, feet; names or paths, `*` globs). The section reports every other component's
    /// clearance above the ground under them, whether the centre of mass lies inside their
    /// support with its margin and tip-over angle to each edge, and the stance against the
    /// overall size. `ok` needs every component clear of the ground and a tip-over angle of
    /// at least 30° on every edge.
    #[serde(default)]
    pub contact: Option<Vec<String>>,
    /// With `stance`: the assembly's up direction (default `[0, 0, 1]`); the ground is square to it.
    #[serde(default)]
    pub up: Option<Vec<f64>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct InspectOutput {
    pub path: String,
    pub kind: DesignKind,
    /// Section name → rows.
    pub sections: BTreeMap<String, Value>,
    /// Section name → rows before `filter` and `limit`.
    pub totals: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

struct Sections<'a> {
    input: &'a InspectInput,
    out: InspectOutput,
}

impl Sections<'_> {
    /// The caller named this section (an expensive one isn't part of "every section").
    fn named(&self, name: &str) -> bool {
        self.input
            .sections
            .as_ref()
            .is_some_and(|s| s.iter().any(|x| x == name))
    }
    fn wants(&self, name: &str) -> bool {
        self.input
            .sections
            .as_ref()
            .is_none_or(|s| s.iter().any(|x| x == name))
    }
    /// Adds `rows`, keeping those whose `key` text matches the filter.
    fn add(&mut self, name: &str, rows: Vec<Value>, keys: &[&str]) {
        if !self.wants(name) {
            return;
        }
        self.out.totals.insert(name.to_owned(), rows.len());
        let limit = self.input.limit.unwrap_or(200);
        // Whether one of the row's key texts passes `test`.
        let any_key = |r: &Value, test: &dyn Fn(&str) -> bool| {
            keys.iter().any(|k| match &r[*k] {
                Value::String(s) => test(s),
                Value::Array(a) => a.iter().any(|x| x.as_str().is_some_and(test)),
                _ => false,
            })
        };
        let filter = self.input.filter.as_deref().filter(|f| !f.is_empty());
        let exact = |s: &str| filter.is_some_and(|f| !f.contains('*') && s.eq_ignore_ascii_case(f));
        let only_exact = rows.iter().any(|r| any_key(r, &exact));
        let kept: Vec<Value> = rows
            .into_iter()
            .filter(|r| {
                filter.is_none()
                    || if only_exact {
                        any_key(r, &exact)
                    } else {
                        any_key(r, &|s| name_matches(filter, s))
                    }
            })
            .take(limit)
            .collect();
        self.out
            .sections
            .insert(name.to_owned(), Value::Array(kept));
    }
    fn value(&mut self, name: &str, v: Value) {
        if self.wants(name) {
            self.out.sections.insert(name.to_owned(), v);
        }
    }
}

pub fn inspect(input: &InspectInput, files: &Files) -> Result<InspectOutput, ToolError> {
    match input.set.as_ref().filter(|set| !set.is_empty()) {
        Some(set) => inspect_files(input, &run_set::with_inputs(&input.path, files, set)?),
        None => inspect_files(input, files),
    }
}

fn inspect_files(input: &InspectInput, files: &Files) -> Result<InspectOutput, ToolError> {
    let kind = kind_of(&input.path)?;
    let text = text_of(files, &input.path)?;
    let mut s = Sections {
        input,
        out: InspectOutput {
            path: input.path.clone(),
            kind,
            sections: BTreeMap::new(),
            totals: BTreeMap::new(),
            notes: Vec::new(),
        },
    };
    match kind {
        DesignKind::Part => part(&mut s, &input.path, text, files)?,
        DesignKind::Assembly => assembly(&mut s, &input.path, text, files)?,
        DesignKind::Drawing => drawing(&mut s, &input.path, text, files),
        DesignKind::Circuit | DesignKind::Layout | DesignKind::Module => {
            circuit(&mut s, &input.path, text, files)?
        }
    }
    Ok(s.out)
}

fn names(v: &impl Serialize) -> Vec<String> {
    match serde_json::to_value(v).unwrap_or(Value::Null) {
        Value::Array(a) => a
            .iter()
            .map(|x| match x {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect(),
        Value::String(s) => vec![s],
        other => vec![other.to_string()],
    }
}

/// Area, centroid and mean normal of a face's triangles (metres).
fn face_geometry(positions: &[f32], triangles: &[u32]) -> (f64, [f64; 3], [f64; 3]) {
    let p = |i: u32| {
        let i = i as usize * 3;
        [
            positions[i] as f64,
            positions[i + 1] as f64,
            positions[i + 2] as f64,
        ]
    };
    let mut area = 0.0;
    let mut c = [0.0; 3];
    let mut n = [0.0; 3];
    for t in triangles.chunks_exact(3) {
        let (a, b, d) = (p(t[0]), p(t[1]), p(t[2]));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let x = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let twice = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        area += twice / 2.0;
        for k in 0..3 {
            c[k] += (a[k] + b[k] + d[k]) / 3.0 * twice / 2.0;
            n[k] += x[k];
        }
    }
    if area > 0.0 {
        c = c.map(|v| v / area);
    }
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l > 0.0 {
        n = n.map(|v| v / l);
    }
    (area, c, n)
}

fn round(v: f64, places: i32) -> f64 {
    let f = 10f64.powi(places);
    (v * f).round() / f
}

fn mm3(p: [f64; 3]) -> [f64; 3] {
    p.map(|v| round(v * 1e3, 4))
}

fn mass_value(m: &runmat_cad::evaluate::MassProperties, density: f64) -> Value {
    json!({
        "density": density,
        "density_source": "input",
        "volume_mm3": round(m.volume * 1e9, 3),
        "mass_kg": round(m.volume * density, 6),
        "centroid_mm": mm3(m.centroid),
        // About the centroid, kg·mm².
        "inertia_kg_mm2": m.inertia.map(|row| row.map(|v| round(v * density * 1e6, 6))),
    })
}

fn part(s: &mut Sections, path: &str, text: &str, files: &Files) -> Result<(), ToolError> {
    // In the workspace's files, so the part's materials read their densities from its modules.
    let part =
        runmat_cad_wasm::runtime::regenerate_part_in_files(path, text, files).map_err(|d| {
            ToolError::new(
                "not_compiled",
                format!(
                    "{path} has syntax errors (design.check lists them): {}",
                    d.first().map(|d| d.message.as_str()).unwrap_or("")
                ),
            )
        })?;
    let mut faces = Vec::new();
    for body in &part.display.bodies {
        for face in &body.faces {
            let (area, centroid, normal) = face_geometry(&face.positions, &face.triangles);
            let reference = face.reference.clone().unwrap_or_else(|| {
                format!(
                    "feature.{}.face[{}:{}]",
                    face.features.first().map(String::as_str).unwrap_or("body"),
                    body.index,
                    face.index
                )
            });
            faces.push(json!({
                "reference": reference,
                "names": face.names,
                "body": body.index,
                "face": face.index,
                "features": face.features,
                "area_mm2": round(area * 1e6, 3),
                "centroid_mm": mm3(centroid),
                "normal": normal.map(|v| round(v, 4)),
            }));
        }
    }
    s.add("faces", faces, &["reference", "names"]);
    let regions = part
        .index
        .regions
        .iter()
        .map(|r| {
            json!({
                "name": r.name.to_string(),
                "kind": serde_json::to_value(r.kind).unwrap_or(Value::Null),
                "entities": names(&r.entities),
                "ok": r.ok,
            })
        })
        .collect();
    s.add("regions", regions, &["name", "entities"]);
    let published = part
        .index
        .publishes
        .iter()
        .map(|p| {
            json!({
                "name": p.name.to_string(),
                "auto": p.auto,
                "ok": p.ok,
                "entities": names(&p.entities),
            })
        })
        .collect();
    s.add("published", published, &["name", "entities"]);
    let inputs = part
        .index
        .inputs
        .iter()
        .map(|i| {
            json!({
                "name": i.name.to_string(),
                "kind": i.kind,
                "si": i.si,
                "display": i.si.map(|v| display_value(v, &i.kind)),
                "error": i.error,
            })
        })
        .collect();
    s.add("inputs", inputs, &["name"]);
    let features = part
        .index
        .features
        .iter()
        .map(|f| {
            json!({
                "id": f.id.0,
                "kind": f.kind,
                "status": serde_json::to_value(&f.status).unwrap_or(Value::Null),
                "references": f.references.iter().map(|r| json!({
                    "param": r.param, "display": r.display, "status": r.status,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    s.add("features", features, &["id", "kind"]);
    let bodies = part
        .index
        .bodies
        .iter()
        .map(|b| {
            json!({
                "names": names(&b.names),
                "faces": b.faces.len(),
                "edges": b.edge_count,
                "vertices": b.vertex_count,
            })
        })
        .collect();
    s.add("bodies", bodies, &["names"]);
    if s.wants("mass") {
        // The density given, else the part's own (its `density` property or material); never a
        // default.
        let density = match s.input.density {
            Some(d) => Ok((d, None)),
            None => part
                .document
                .parts
                .first()
                .ok_or_else(|| "it has no output".to_owned())
                .and_then(|o| {
                    runmat_cad::model::materials::part_density(o, &part.document.material_densities)
                })
                .map(|(d, source)| (d, Some(source))),
        };
        let handles: Vec<_> = runmat_cad::display::model_bodies(&part.result)
            .iter()
            .map(|(_, b)| &b.handle)
            .collect();
        let mass = if handles.is_empty() {
            Value::Null
        } else {
            match part
                .kernel
                .analyze(&AnalysisRequest::MassProperties { density: 1.0 }, &handles)
            {
                Ok(AnalysisResult::MassProperties(m)) => {
                    let extent = frame::extent_mm(
                        part.display
                            .bodies
                            .iter()
                            .filter(|b| !b.flat_pattern)
                            .flat_map(|b| b.faces.iter().map(|f| f.positions.as_slice())),
                    );
                    match &density {
                        Ok((density, source)) => {
                            let mut value = mass_value(&m, *density);
                            if let Some(source) = source {
                                value["density_source"] = json!(source);
                            }
                            // The body's own frame: its principal axes (the first is a long
                            // body's long axis) and its extent, both in the part's coordinates.
                            value["principal_axes"] =
                                frame::principal_axes(m.inertia, density * 1e6);
                            value["extent_mm"] = extent;
                            value
                        }
                        Err(reason) => {
                            s.out
                                .notes
                                .push(format!("mass: {path}: mass unknown: {reason}"));
                            // The geometry stays measured: volume, its centroid, the principal
                            // axes' directions and the extent. Mass, centre of mass and the
                            // moments of inertia need a density, so they are unknown.
                            let mut axes = frame::principal_axes(m.inertia, 1.0);
                            for axis in axes.as_array_mut().into_iter().flatten() {
                                axis["moment_kg_mm2"] = Value::Null;
                            }
                            json!({
                                "density": null,
                                "volume_mm3": round(m.volume * 1e9, 3),
                                "volume_centroid_mm": mm3(m.centroid),
                                "mass_kg": null,
                                "centroid_mm": null,
                                "inertia_kg_mm2": null,
                                "principal_axes": axes,
                                "extent_mm": extent,
                                "unknown": reason,
                            })
                        }
                    }
                }
                Ok(_) => Value::Null,
                Err(e) => {
                    s.out.notes.push(format!("mass properties: {e:?}"));
                    Value::Null
                }
            }
        };
        s.value("mass", mass);
    }
    if s.named("surface") {
        let value = surface::surface(s.input.rays.as_deref(), path, text, &Files::new(), None)?;
        s.value("surface", value);
    }
    Ok(())
}

fn assembly(s: &mut Sections, path: &str, text: &str, files: &Files) -> Result<(), ToolError> {
    let (index, problems) =
        runmat_cad_wasm::runtime::assembly_index(path, text, files).map_err(|d| {
            ToolError::new(
                "not_compiled",
                format!(
                    "{path} has syntax errors (design.check lists them): {}",
                    d.first().map(|d| d.message.as_str()).unwrap_or("")
                ),
            )
        })?;
    // Info notes about other files (each unlocked sub-assembly) belong to `design.check`.
    let elsewhere = crate::check::info_about_other_files(&index, path);
    for p in problems {
        let about_elsewhere = p.severity == "info" && elsewhere.contains(&p.message);
        if !about_elsewhere && !s.out.notes.contains(&p.message) {
            s.out.notes.push(p.message);
        }
    }
    let rows = |v: &Value| v.as_array().cloned().unwrap_or_default();
    s.add(
        "occurrences",
        rows(&index["occurrences"]),
        &["path", "file", "name"],
    );
    s.add("mates", rows(&index["mates"]), &["name", "a", "b", "kind"]);
    let bom = &index["bom"];
    let bom_rows = bom["rows"]
        .as_array()
        .or_else(|| bom.as_array())
        .cloned()
        .unwrap_or_default();
    s.add(
        "bom",
        bom_rows,
        &["item", "file", "part_number", "description"],
    );
    s.add("fasteners", rows(&index["fasteners"]), &["name"]);
    let occurrence_paths: Vec<String> = rows(&index["occurrences"])
        .iter()
        .filter_map(|o| o["path"].as_str().map(str::to_owned))
        .collect();
    // Interference: occurrences whose exact bodies share material, the Evaluate tab's check.
    // Only when asked for by name: it intersects every pair of bodies (or a change's pairs).
    if s.named("interference") {
        let mut values = serde_json::Map::new();
        if let Some(changed) = &s.input.changed {
            let paths = surface::occurrences_named(changed, &occurrence_paths)?;
            values.insert("changed".into(), json!(paths));
            s.out.notes.push(format!(
                "interference: only the pairs {} {} in were checked; overlaps the assembly already had between other parts aren't listed",
                paths.join(", "),
                if paths.len() == 1 { "is" } else { "are" }
            ));
        }
        let mut value = evaluated_with(path, text, files, "evaluate.interference", values)
            .unwrap_or_else(|e| {
                s.out.notes.push(format!("interference: {e}"));
                Value::Null
            });
        overlap_volumes_in_mm3(&mut value);
        s.value("interference", value);
    }
    if s.named("surface") {
        let value = surface::surface(
            s.input.rays.as_deref(),
            path,
            text,
            files,
            Some(&occurrence_paths),
        )?;
        s.value("surface", value);
    }
    if s.named("stance") {
        let value = stance::stance(
            path,
            text,
            files,
            s.input.contact.as_deref(),
            s.input.up.as_deref(),
        )?;
        s.value("stance", value);
    }
    if s.wants("mass") && s.input.density.is_none() {
        // Each part's own material (or density property), as the Evaluate tab's mass properties.
        let value = evaluated(path, text, files, "evaluate.mass-properties").unwrap_or_else(|e| {
            s.out.notes.push(format!("mass properties: {e}"));
            Value::Null
        });
        s.value("mass", value);
    } else if let Some(density) = s.input.density.filter(|_| s.wants("mass")) {
        // Every part occurrence, in sub-assemblies at any depth, at the given density.
        let value =
            match runmat_cad_wasm::mass::assembly_mass_at(path, text, files, None, Some(density)) {
                Ok(report) => override_mass_value(&report, density, &mut s.out.notes),
                Err(e) => {
                    s.out.notes.push(format!("mass properties: {e}"));
                    json!({
                        "density": density,
                        "mass_kg": null,
                        "centroid_mm": null,
                        "parts_counted": 0,
                        "unknown": e,
                    })
                }
            };
        s.value("mass", value);
    }
    Ok(())
}

/// An assembly's mass at one density: the total, its centre of mass and inertia, and each
/// occurrence counted. When a part can't be weighed (it has no solid body, or the kernel
/// can't integrate it), the total is unknown and `unknown` says why; when no part is
/// counted at all, `unknown` says that too. A zero mass is never reported for parts it
/// couldn't count.
fn override_mass_value(
    report: &runmat_cad_wasm::mass::MassReport,
    density: f64,
    notes: &mut Vec<String>,
) -> Value {
    for p in &report.problems {
        let note = format!("mass: {p}");
        if !notes.contains(&note) {
            notes.push(note);
        }
    }
    let counted: Vec<&runmat_cad_wasm::mass::PartMass> =
        report.parts.iter().filter(|p| p.mass.is_some()).collect();
    let unknown = if counted.is_empty() {
        Some(match report.problems.first() {
            Some(first) => format!(
                "no part occurrence could be weighed ({} problems); {first}",
                report.problems.len()
            ),
            None => "the assembly places no part occurrences with solid bodies".to_owned(),
        })
    } else {
        report.unknown.clone()
    };
    let total = report.total.as_ref().filter(|_| !counted.is_empty());
    let parts: Vec<Value> = report
        .parts
        .iter()
        .map(|p| {
            json!({
                "path": p.path,
                "file": p.file,
                "volume_mm3": round(p.volume * 1e9, 3),
                "mass_kg": p.mass.map(|m| round(m, 6)),
                "centroid_mm": p.center.map(mm3),
            })
        })
        .collect();
    let mut value = json!({
        "density": density,
        "density_source": "input",
        "volume_mm3": report.volume.map(|v| round(v * 1e9, 3)),
        "mass_kg": total.map(|t| round(t.mass, 6)),
        "centroid_mm": total.map(|t| mm3(t.center)),
        "inertia_kg_mm2": total.map(|t| t.inertia.map(|row| row.map(|v| round(v * 1e6, 6)))),
        "parts_counted": counted.len(),
        "parts": parts,
    });
    if let Some(reason) = unknown {
        value["unknown"] = json!(reason);
    }
    value
}

/// An Evaluate command's result on an assembly: its one-line summary, the typed result and what
/// it couldn't evaluate.
fn evaluated(path: &str, text: &str, files: &Files, command: &str) -> Result<Value, String> {
    evaluated_with(path, text, files, command, Default::default())
}

fn evaluated_with(
    path: &str,
    text: &str,
    files: &Files,
    command: &str,
    values: serde_json::Map<String, Value>,
) -> Result<Value, String> {
    let request = runmat_cad_wasm::analyze::AnalyzeRequest {
        command: command.to_owned(),
        values,
        selection: Vec::new(),
    };
    let a = runmat_cad_wasm::analyze::analyze(path, text, files, &request)?;
    Ok(json!({ "summary": a.summary, "result": a.data, "problems": a.problems }))
}

fn drawing(s: &mut Sections, path: &str, text: &str, files: &Files) {
    let compiled: Value =
        serde_json::from_str(&runmat_cad_wasm::drawing::compile_json(path, text, files))
            .unwrap_or(Value::Null);
    let doc = &compiled["projection"]["data"]["document"];
    let rows = |v: &Value| v.as_array().cloned().unwrap_or_default();
    s.add("sheets", rows(&doc["sheets"]), &["name"]);
    s.add("views", rows(&doc["views"]), &["name"]);
    s.add("annotations", rows(&doc["annotations"]), &["id", "view"]);
    // The inputs of each part the views show, so a drawing's dimensions can be named by value.
    if s.wants("models") {
        let dir = path.rsplit_once('/').map_or("", |(d, _)| d);
        let mut models = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for view in rows(&doc["views"]) {
            let Some(file) = view["model"]["file"].as_str() else {
                continue;
            };
            let model = if file.starts_with('/') {
                file.to_owned()
            } else {
                format!("{dir}/{file}")
            };
            if !model.ends_with(".part") || !seen.insert(model.clone()) {
                continue;
            }
            let input = InspectInput {
                path: model.clone(),
                sections: Some(vec!["inputs".into()]),
                filter: None,
                density: None,
                set: None,
                limit: None,
                changed: None,
                rays: None,
                contact: None,
                up: None,
            };
            if let Ok(out) = inspect(&input, files) {
                models.push(json!({ "path": model, "inputs": out.sections.get("inputs").cloned().unwrap_or(Value::Null) }));
            }
        }
        s.value("models", Value::Array(models));
    }
}

fn circuit(s: &mut Sections, path: &str, text: &str, files: &Files) -> Result<(), ToolError> {
    let out = runmat_circuit::runtime::compile(
        path,
        text,
        files,
        &crate::circuit_values::circuit_options(path, text, files),
    );
    let Some(index) = out.index else {
        return Err(ToolError::new(
            "not_compiled",
            format!(
                "{path} doesn't compile (design.check lists why): {}",
                out.diagnostics
                    .first()
                    .map(|d| d.message.as_str())
                    .unwrap_or("")
            ),
        ));
    };
    let rows = |v: &dyn erased::Rows| v.rows();
    s.add(
        "components",
        rows(&index.components),
        &["designator", "path", "part", "value"],
    );
    s.add("nets", rows(&index.nets), &["name", "pins", "class"]);
    s.add("net_classes", rows(&index.net_classes), &["name"]);
    s.add("bom", rows(&index.bom), &["part", "designators"]);
    s.add("sheets", rows(&index.hierarchy), &["path", "sheet"]);
    // The open work a guide reads: ERC errors that no power source drives, and the changes
    // the board hasn't taken from the schematic.
    let power_errors: Vec<Value> = index
        .erc
        .iter()
        .filter(|c| c.code == "power-not-driven" && c.severity == "error")
        .filter_map(|c| serde_json::to_value(c).ok())
        .collect();
    s.out
        .totals
        .insert("erc power errors".into(), power_errors.len());
    s.value("erc_power", Value::Array(power_errors));
    if let Some(board) = &index.board {
        s.out
            .totals
            .insert("eco differences".into(), index.eco.total as usize);
        // The preview and the command use the same row ids.
        let eco = serde_json::to_value(&index.eco).unwrap_or(Value::Null);
        let eco_rows: Vec<Value> = eco["groups"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|g| g["rows"].as_array().cloned().unwrap_or_default())
            .map(|r| {
                let mut row = json!({ "id": r["id"], "kind": r["kind"], "item": r["item"], "status": r["status"] });
                for key in ["from", "to", "reason", "requires"] {
                    if !r[key].is_null() {
                        row[key] = r[key].clone();
                    }
                }
                row
            })
            .collect();
        s.value(
            "eco",
            json!({ "total": eco["total"], "errors": eco["errors"], "warnings": eco["warnings"], "rows": eco_rows, "applyInput": crate::edit::eco_apply_input(path, &index.eco) }),
        );
        let placed: std::collections::BTreeSet<&str> = board
            .footprints
            .iter()
            .map(|f| f.reference.as_str())
            .collect();
        let unplaced: Vec<Value> = index
            .components
            .iter()
            .filter(|c| c.fitting == "fitted" && !placed.contains(c.designator.as_str()))
            .map(|c| json!({ "designator": c.designator, "path": c.path, "part": c.part }))
            .collect();
        s.out
            .totals
            .insert("unplaced components".into(), unplaced.len());
        s.value("unplaced", Value::Array(unplaced));
        s.add("rooms", rows(&board.rooms), &["name", "members"]);
        s.add(
            "footprints",
            rows(&board.footprints),
            &["reference", "designator", "footprint"],
        );
        s.add("layers", rows(&board.layers), &["name"]);
    } else if s.wants("rooms") {
        s.out
            .notes
            .push("the circuit has no board yet, so it has no rooms or footprints".into());
    }
    Ok(())
}

mod erased {
    use serde::Serialize;
    use serde_json::Value;

    pub trait Rows {
        fn rows(&self) -> Vec<Value>;
    }

    impl<T: Serialize> Rows for Vec<T> {
        fn rows(&self) -> Vec<Value> {
            self.iter()
                .filter_map(|r| serde_json::to_value(r).ok())
                .collect()
        }
    }
}

/// The interference check measures each overlap in m³; the tool states it in mm³
/// (`volume_mm3`, to 0.1 mm³), the unit the parts are drawn in.
fn overlap_volumes_in_mm3(value: &mut Value) {
    let at = if value.pointer("/result/overlaps").is_some() {
        "/result/overlaps"
    } else {
        "/overlaps"
    };
    let Some(Value::Array(overlaps)) = value.pointer_mut(at) else {
        return;
    };
    for overlap in overlaps {
        let Some(row) = overlap.as_object_mut() else {
            continue;
        };
        if let Some(m3) = row.remove("volume").and_then(|v| v.as_f64()) {
            row.insert(
                "volume_mm3".into(),
                serde_json::json!((m3 * 1e10).round() / 10.0),
            );
        }
    }
}

#[cfg(test)]
mod overlap_unit_tests {
    use super::*;
    #[test]
    fn overlap_volumes_read_in_cubic_millimetres() {
        let mut value = serde_json::json!({ "result": { "overlaps": [{ "a": "body", "b": "clamp", "volume": 1.6925e-7 }] } });
        overlap_volumes_in_mm3(&mut value);
        assert_eq!(
            value["result"]["overlaps"][0],
            serde_json::json!({ "a": "body", "b": "clamp", "volume_mm3": 169.3 })
        );
    }
}

#[cfg(test)]
mod filter_unit_tests {
    use super::*;

    /// A face's reference names a face; a filleted plate's round face's reference mentions the
    /// face it rounds. The filter by the end face's reference returns the end face alone, and a
    /// part of a name still matches every row that contains it.
    #[test]
    fn a_whole_reference_keeps_only_the_row_it_names() {
        let rows = || {
            vec![
                serde_json::json!({ "reference": "feature.round.face.blend(feature.body.face.end, feature.body.face.side(s1.l9))", "names": [] }),
                serde_json::json!({ "reference": "feature.body.face.end", "names": ["top"] }),
                serde_json::json!({ "reference": "feature.body.face.side(s1.l9)", "names": [] }),
            ]
        };
        let kept = |filter: &str| {
            let input: InspectInput =
                serde_json::from_value(serde_json::json!({ "path": "/p.part", "filter": filter }))
                    .unwrap();
            let mut s = Sections {
                input: &input,
                out: InspectOutput {
                    path: input.path.clone(),
                    kind: DesignKind::Part,
                    sections: BTreeMap::new(),
                    totals: BTreeMap::new(),
                    notes: Vec::new(),
                },
            };
            s.add("faces", rows(), &["reference", "names"]);
            s.out.sections["faces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["reference"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(kept("feature.body.face.end"), ["feature.body.face.end"]);
        assert_eq!(kept("TOP"), ["feature.body.face.end"]);
        assert_eq!(kept("face.end").len(), 2);
        assert_eq!(kept("feature.body.face.*").len(), 2);
    }
}

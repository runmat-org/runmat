//! The example designs the matrix runs on, and each one's pickable entities.
//!
//! A project is a folder the repo ships for tests and docs, loaded whole (its `.m` files,
//! materials and sibling parts) and keyed `/<name>/<relative path>`, as the drone tests key it.
//! Each `.part` and `.assembly` in it is a design. Planning compiles each design on OCCT and
//! lists its entities by the canonical text the canvas and the Outline send as a pick.

use runmat_design_tools::Files;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The corpus: `(key, folder relative to crates/)`. A `*` folder adds each subfolder as its own
/// project.
const PROJECTS: &[(&str, &str)] = &[
    ("drone", "runmat-cad/wasm/tests/drone"),
    ("sim/*", "runmat-cad/wasm/tests/sim"),
    ("part_kinds", "runmat-cad/tests/fixtures/part_kinds"),
    ("showcase", "runmat-cad/tests/fixtures/showcase"),
    ("hand-built", "runmat-cad/tests/fixtures/hand-built"),
    ("disc_cam", "runmat-design-tools/tests/fixtures/disc_cam"),
];

/// Designs the matrix runs only with `RUNMAT_ACTION_MATRIX_HEAVY=1`: the whole drone resolves
/// and rebuilds every part twice a cell (over two minutes a cell, even in a release build). Its
/// sub-assemblies (arm, gimbal, motor station) are in every run.
pub const HEAVY: &[&str] = &["/drone/drone.assembly", "/drone/drone_folded.assembly"];

fn crates_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// One project: its key and folder.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    pub key: String,
    pub dir: PathBuf,
}

pub fn projects() -> Vec<Project> {
    let mut out = Vec::new();
    for (key, rel) in PROJECTS {
        let dir = crates_dir().join(rel);
        if let Some(prefix) = key.strip_suffix("/*") {
            let mut subs: Vec<_> = std::fs::read_dir(&dir)
                .unwrap_or_else(|e| panic!("corpus folder {dir:?}: {e}"))
                .flatten()
                .filter(|e| e.path().is_dir())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect();
            subs.sort();
            for sub in subs {
                out.push(Project {
                    key: format!("{prefix}/{sub}"),
                    dir: dir.join(&sub),
                });
            }
        } else {
            out.push(Project {
                key: (*key).to_owned(),
                dir,
            });
        }
    }
    out
}

/// Every text file of `project`, keyed `/<key>/<relative path>`.
pub fn files(project: &Project) -> Files {
    let mut files = Files::new();
    read_tree(&project.dir, &format!("/{}", project.key), &mut files);
    files
}

fn read_tree(dir: &Path, at: &str, files: &mut Files) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if e.path().is_dir() {
            read_tree(&e.path(), &format!("{at}/{name}"), files);
        } else if let Ok(text) = std::fs::read_to_string(e.path()) {
            files.insert(format!("{at}/{name}"), text);
        }
    }
}

/// The design files of a project's file map.
pub fn designs(files: &Files) -> Vec<String> {
    files
        .keys()
        .filter(|p| p.ends_with(".part") || p.ends_with(".assembly"))
        .cloned()
        .collect()
}

/// An entity a command can be run on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    /// `face`, `edge`, `vertex`, `body`, `sketch`, `sketch_entity`, `component`, `mate`.
    pub kind: String,
    /// The pick text: the canonical reference, or the Outline id.
    pub pick: String,
    /// The body it lies on (`body:<index>`), for a command's required body field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,
    /// The sketch it lies in, for sketch tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sketch: Option<String>,
}

/// What planning learned of one design.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Plan {
    pub file: String,
    pub project: String,
    pub entities: Vec<Entity>,
    /// Faces, edges and vertices the display draws with no reference text: the canvas can't
    /// send them as picks, so no command can be run on them.
    pub unnamed: u32,
    /// Error diagnostics of the design as checked in.
    pub base_errors: Vec<String>,
    /// The design's facets, as the Desktop computes them for enablement (`sheet_metal`,
    /// `weldments`, `mates`, ...). A command whose enablement needs a facet the design lacks
    /// is greyed out, so its cells are not offered.
    #[serde(default)]
    pub facets: Vec<String>,
}

/// Compiles `file` on the installed kernel and lists its entities.
pub fn plan(project: &Project, files: &Files, file: &str) -> Plan {
    let text = &files[file];
    let mut plan = Plan {
        file: file.to_owned(),
        project: project.key.clone(),
        ..Plan::default()
    };
    if file.ends_with(".assembly") {
        match runmat_cad_wasm::runtime::assembly_index(file, text, files) {
            Ok((index, problems)) => {
                plan.base_errors = errors(&serde_json::to_value(&problems).unwrap_or_default());
                for row in index["occurrences"].as_array().into_iter().flatten() {
                    let (Some(uuid), Some(path)) = (row["uuid"].as_str(), row["path"].as_str())
                    else {
                        continue;
                    };
                    if path.is_empty() {
                        continue;
                    }
                    plan.entities.push(Entity {
                        kind: "component".into(),
                        pick: format!("occurrence:{uuid}"),
                        body: None,
                        sketch: None,
                    });
                }
                plan.facets = assembly_facets(&index, &plan.base_errors);
                for row in index["mates"].as_array().into_iter().flatten() {
                    let (Some(assembly), Some(name)) =
                        (row["assembly"].as_str(), row["name"].as_str())
                    else {
                        continue;
                    };
                    plan.entities.push(Entity {
                        kind: "mate".into(),
                        pick: format!("mate:{assembly}/{name}"),
                        body: None,
                        sketch: None,
                    });
                }
            }
            Err(d) => plan.base_errors = errors(&serde_json::to_value(&d).unwrap_or_default()),
        }
        return plan;
    }
    match runmat_cad_wasm::runtime::compile_part(file, text) {
        Ok(part) => {
            plan.base_errors = errors(&serde_json::to_value(&part.diagnostics).unwrap_or_default());
            let display = serde_json::to_value(&part.display).unwrap_or_default();
            entities_of(&display, &mut plan);
            let document = serde_json::to_value(&part.document).unwrap_or_default();
            plan.facets = part_facets(&document, &display, &plan.base_errors);
        }
        Err(d) => plan.base_errors = errors(&serde_json::to_value(&d).unwrap_or_default()),
    }
    plan
}

/// A part's facets, as the Desktop's `partFacets` computes them.
fn part_facets(document: &Value, display: &Value, errors: &[String]) -> Vec<String> {
    let kinds: Vec<&str> = document["features"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|f| f["kind"]["feature"].as_str())
        .collect();
    let mut facets = vec!["runtime"];
    if display["bodies"].as_array().is_some_and(|b| !b.is_empty()) {
        facets.push("bodies");
    }
    if kinds.contains(&"sketch") {
        facets.push("sketches");
    }
    if document["configurations"]
        .as_array()
        .is_some_and(|c| !c.is_empty())
    {
        facets.push("configurations");
    }
    if kinds.contains(&"sheet_metal") {
        facets.push("sheet_metal");
    }
    if kinds.contains(&"weldment") {
        facets.push("weldments");
    }
    if errors.is_empty() {
        facets.push("compiled");
    }
    facets.into_iter().map(str::to_owned).collect()
}

/// An assembly's facets, as the Desktop's `assemblyFacets` computes them. The index doesn't
/// list an assembly's sketches, so `sketches` counts as present.
fn assembly_facets(index: &Value, errors: &[String]) -> Vec<String> {
    let count = |key: &str| index[key].as_array().map_or(0, Vec::len);
    let mut facets = vec!["runtime", "sketches"];
    if count("occurrences") > 1 {
        facets.push("occurrences");
    }
    if count("mates") > 0 {
        facets.push("mates");
    }
    if count("exploded") > 0 {
        facets.push("exploded_views");
    }
    if errors.is_empty() {
        facets.push("compiled");
    }
    facets.into_iter().map(str::to_owned).collect()
}

fn entities_of(display: &Value, plan: &mut Plan) {
    for body in display["bodies"].as_array().into_iter().flatten() {
        let index = body["index"].as_u64().unwrap_or(0);
        let owner = format!("body:{index}");
        if body["reference"].is_string() {
            plan.entities.push(Entity {
                kind: "body".into(),
                pick: owner.clone(),
                body: Some(owner.clone()),
                sketch: None,
            });
        }
        for (kind, rows) in [("face", "faces"), ("edge", "edges"), ("vertex", "vertices")] {
            for row in body[rows].as_array().into_iter().flatten() {
                match row["reference"].as_str() {
                    Some(r) => plan.entities.push(Entity {
                        kind: kind.into(),
                        pick: r.to_owned(),
                        body: Some(owner.clone()),
                        sketch: None,
                    }),
                    None => plan.unnamed += 1,
                }
            }
        }
    }
    for sketch in display["sketches"].as_array().into_iter().flatten() {
        let Some(id) = sketch["id"].as_str() else {
            continue;
        };
        plan.entities.push(Entity {
            kind: "sketch".into(),
            pick: format!("sketch:{id}"),
            body: None,
            sketch: Some(id.to_owned()),
        });
        for e in sketch["entities"].as_array().into_iter().flatten() {
            if e["construction"] == true {
                continue;
            }
            if let Some(eid) = e["id"].as_str() {
                plan.entities.push(Entity {
                    kind: "sketch_entity".into(),
                    pick: format!("sketch.{id}.{eid}"),
                    body: None,
                    sketch: Some(id.to_owned()),
                });
            }
        }
    }
    // One entity can be drawn twice (an edge shared by two bodies' displays); pick it once.
    let mut seen = std::collections::BTreeSet::new();
    plan.entities
        .retain(|e| seen.insert((e.kind.clone(), e.pick.clone())));
}

/// The error diagnostics in a list of serialized diagnostics, as `code: message`.
pub fn errors(diagnostics: &Value) -> Vec<String> {
    let mut out: Vec<String> = diagnostics
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| {
            d["severity"]
                .as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("error"))
        })
        .map(|d| {
            let code = match &d["code"] {
                Value::String(s) => s.clone(),
                Value::Null => String::new(),
                other => other.to_string(),
            };
            let message = d["message"].as_str().unwrap_or_default();
            if code.is_empty() {
                message.to_owned()
            } else {
                format!("{code}: {message}")
            }
        })
        .collect();
    out.sort();
    out
}

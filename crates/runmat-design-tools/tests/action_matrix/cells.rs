//! The matrix's cells: one catalog command on one entity of one design, with the values the
//! command's form starts with, and how a cell's run is judged.
//!
//! A command runs on an entity kind when one of its selection fields accepts the kind, when
//! its enablement asks for a selection of the kind, or when the kind's right-click menu offers
//! it. The entity fills every visible selection field that accepts it (as a preselection fills
//! the form when the tool opens) and the first row of a list of picks that takes it, a required
//! single-body field takes the entity's own body, a required text field with no default takes
//! its placeholder (the example a person would type), a list starts with its minimum number of
//! rows at the item's default, and every other field takes its default (a choice without one
//! takes its first option). A choice field named `type` adds one variant cell per other option.
//!
//! A command the editor greys out on the design (its enablement needs a facet the design
//! lacks, such as sheet metal or structural members) is not offered on any of its entities.
//!
//! Commands the Desktop shell runs on its canvas (views, modes, the agent) have no file
//! change or answer to check and are left out. Evaluate, report and export commands that take
//! no selection run once per design (`file` cells).

use crate::corpus::{Entity, Plan};
use runmat_design_commands::EditorKind;
use runmat_design_tools::commands::{self, Handler};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// One cell, as the worker runs it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cell {
    /// `<file>|<command>[<variant>]|<entity kind>|<pick>`: the cell's name in the baseline.
    pub id: String,
    pub project: String,
    pub file: String,
    pub command: String,
    /// `type=<option>`, or empty for the form's defaults.
    pub variant: String,
    pub kind: String,
    pub pick: String,
    /// The entity's place among the design's entities of this kind (its letter in the
    /// baseline's outcome string for the design × command × kind).
    pub pos: usize,
    pub values: Map<String, Value>,
    pub selection: Vec<String>,
    /// The catalog marks the command unavailable, or the gap ledger lists it in this editor:
    /// the cell isn't run and counts as a missing handler with this reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<String>,
    /// No field of this form (in this variant) takes the entity, or the editor greys the
    /// command out on this design, so the editor never offers the pick: the cell isn't run and
    /// counts as refused up front, with this reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_offered: Option<String>,
}

/// The matrix's entity kind for a catalog selection kind.
fn kind_name(select: &str) -> Option<&'static str> {
    Some(match select {
        "face" => "face",
        "edge" => "edge",
        "vertex" => "vertex",
        "body" => "body",
        "sketch" => "sketch",
        "sketch_entity" => "sketch_entity",
        "occurrence" => "component",
        "mate" => "mate",
        _ => return None,
    })
}

fn predicate_kinds(p: &Value, out: &mut Vec<String>) {
    if p["when"] == "selection" {
        for k in p["kinds"].as_array().into_iter().flatten() {
            out.extend(k.as_str().and_then(kind_name).map(str::to_owned));
        }
    }
    for list in ["all", "any"] {
        for q in p[list].as_array().into_iter().flatten() {
            predicate_kinds(q, out);
        }
    }
}

/// The reason the editor greys the command out on a design with `facets`: the first facet
/// its enablement needs that the design lacks. Selection and mode leaves count as met (the
/// cell supplies the selection; sketch tools run in an open sketch).
fn unmet_facet(p: &Value, facets: &[String]) -> Option<String> {
    match p["when"].as_str() {
        Some("has") => {
            let facet = p["facet"].as_str().unwrap_or_default();
            (!facets.iter().any(|f| f == facet))
                .then(|| p["reason"].as_str().unwrap_or(facet).to_owned())
        }
        Some("all") => p["all"]
            .as_array()
            .into_iter()
            .flatten()
            .find_map(|q| unmet_facet(q, facets)),
        Some("any") => {
            let reasons: Vec<Option<String>> = p["any"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|q| unmet_facet(q, facets))
                .collect();
            if reasons.is_empty() || reasons.iter().any(Option::is_none) {
                None
            } else {
                reasons.into_iter().flatten().next()
            }
        }
        _ => None,
    }
}

fn unavailable(p: &Value) -> Option<String> {
    if p["when"] == "unavailable" {
        return Some(p["reason"].as_str().unwrap_or("unavailable").to_owned());
    }
    // Only a top-level or `all` leaf disables the command outright.
    p["all"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(unavailable)
}

/// A catalog command as the matrix reads it.
struct Command {
    id: String,
    descriptor: Value,
    kinds: Vec<String>,
    /// Kinds the command takes as its selection (enablement or right-click menu) rather than
    /// through a form field: its default form runs on them whatever its fields take.
    selection_kinds: Vec<String>,
    file_level: bool,
    missing: Option<String>,
}

fn commands_for(editor: EditorKind) -> Vec<Command> {
    let mut out = Vec::new();
    for c in &commands::catalog().commands {
        let Some(route) = commands::route(&c.id, editor) else {
            continue;
        };
        if route.handler == Handler::Shell {
            continue;
        }
        let descriptor = serde_json::to_value(c).expect("catalog descriptors serialize");
        let mut kinds = Vec::new();
        for field in descriptor["inputs"].as_array().into_iter().flatten() {
            if field["kind"] == "selection" {
                for k in field["accepts"].as_array().into_iter().flatten() {
                    kinds.extend(k.as_str().and_then(kind_name).map(str::to_owned));
                }
            }
        }
        let mut selection_kinds = Vec::new();
        predicate_kinds(&descriptor["enabled"], &mut selection_kinds);
        for k in descriptor["context"].as_array().into_iter().flatten() {
            selection_kinds.extend(k.as_str().and_then(kind_name).map(str::to_owned));
        }
        selection_kinds.sort();
        selection_kinds.dedup();
        kinds.extend(selection_kinds.iter().cloned());
        kinds.sort();
        kinds.dedup();
        let has_selection = descriptor["inputs"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|f| f["kind"] == "selection");
        let file_level = kinds.is_empty()
            && !has_selection
            && matches!(
                route.handler,
                Handler::Analyze | Handler::Report | Handler::Export
            );
        let missing = unavailable(&descriptor["enabled"]).or_else(|| {
            commands::is_gap(&c.id, editor).then(|| "listed in the gap ledger".to_owned())
        });
        out.push(Command {
            id: c.id.clone(),
            descriptor,
            kinds,
            selection_kinds,
            file_level,
            missing,
        });
    }
    out
}

fn shown(field: &Value, values: &Map<String, Value>) -> bool {
    let cond = &field["visible_when"];
    if cond.is_null() {
        return true;
    }
    let Some(other) = cond["field"].as_str() else {
        return true;
    };
    let value = values.get(other);
    if cond["filled"] == true {
        return value.is_some_and(|v| match v {
            Value::Array(a) => !a.is_empty(),
            Value::String(s) => !s.is_empty(),
            Value::Null => false,
            _ => true,
        });
    }
    let text = match value {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        _ => return false,
    };
    cond["any_of"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|v| v.as_str() == Some(text.as_str()))
}

/// The form's values for `entity` (none for a file cell), with `variant` set first, and
/// whether a shown selection field took the entity as a pick of its own kind.
fn form_values(
    descriptor: &Value,
    entity: Option<&Entity>,
    variant: Option<(&str, &str)>,
    open_sketch: Option<&str>,
) -> (Map<String, Value>, bool) {
    let mut taken = false;
    let mut values = Map::new();
    if let Some((field, option)) = variant {
        values.insert(field.to_owned(), json!(option));
    }
    let fields: Vec<&Value> = descriptor["inputs"]
        .as_array()
        .into_iter()
        .flatten()
        .collect();
    // Choices first: they decide which other fields are shown.
    for field in &fields {
        let id = field["id"].as_str().unwrap_or_default();
        if field["kind"] == "choice" && !values.contains_key(id) {
            let default = field["default"]
                .as_str()
                .or_else(|| field["options"][0]["value"].as_str());
            if let Some(d) = default {
                values.insert(id.to_owned(), json!(d));
            }
        }
        if field["kind"] == "boolean" && !values.contains_key(id) {
            values.insert(id.to_owned(), field["default"].clone());
        }
    }
    for field in &fields {
        let id = field["id"].as_str().unwrap_or_default();
        if values.contains_key(id) || !shown(field, &values) {
            continue;
        }
        match field["kind"].as_str() {
            Some("quantity") | Some("count") => {
                if !field["default"].is_null() {
                    values.insert(id.to_owned(), field["default"].clone());
                }
            }
            Some("text") => {
                // A required text with no default takes its placeholder: the example the
                // field shows, as a person would type it.
                let typed = field["default"].as_str().or_else(|| {
                    (field["required"] == true)
                        .then(|| field["placeholder"].as_str())
                        .flatten()
                });
                if let Some(d) = typed {
                    values.insert(id.to_owned(), json!(d));
                }
            }
            Some("list") => {
                // The list starts with its minimum number of rows: the entity in a row that
                // takes it, else the item's default.
                let item = &field["item"];
                let rows = field["min"].as_u64().unwrap_or(0).max(1) as usize;
                let takes = item["kind"] == "selection"
                    && item["accepts"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .any(|k| entity.is_some_and(|e| kind_name(k) == Some(e.kind.as_str())));
                if let (true, Some(e)) = (takes, entity) {
                    taken = true;
                    values.insert(id.to_owned(), json!([e.pick]));
                } else if field["min"].as_u64().unwrap_or(0) > 0 && !item["default"].is_null() {
                    values.insert(id.to_owned(), json!(vec![item["default"].clone(); rows]));
                }
            }
            Some("selection") => {
                let Some(entity) = entity else { continue };
                let accepts: Vec<&str> = field["accepts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                let multiple = field["multiple"] == true;
                let pick = if accepts
                    .iter()
                    .any(|k| kind_name(k) == Some(entity.kind.as_str()))
                {
                    taken = true;
                    Some(entity.pick.clone())
                } else if field["required"] == true && accepts.contains(&"body") {
                    entity.body.clone()
                } else if field["required"] == true && accepts.contains(&"sketch") {
                    entity.sketch.as_ref().map(|s| format!("sketch:{s}"))
                } else {
                    None
                };
                if let Some(p) = pick {
                    values.insert(id.to_owned(), if multiple { json!([p]) } else { json!(p) });
                }
            }
            _ => {}
        }
    }
    // Sketch tools run in an open sketch: the one the entity lies in, else the design's last
    // (a model face, edge or vertex picked while sketching; the last sketch comes after the
    // most features, so the fewest model picks are forward references).
    if let Some(sketch) = entity.and_then(|e| e.sketch.as_deref()).or(open_sketch) {
        values
            .entry("sketch".to_owned())
            .or_insert_with(|| json!(sketch));
    }
    (values, taken)
}

/// The `type` options other than the form's default: one variant cell each.
fn variants(descriptor: &Value) -> Vec<(String, String)> {
    let Some(field) = descriptor["inputs"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|f| f["id"] == "type" && f["kind"] == "choice")
    else {
        return Vec::new();
    };
    let options: Vec<&str> = field["options"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| o["value"].as_str())
        .collect();
    let default = field["default"].as_str().or(options.first().copied());
    options
        .into_iter()
        .filter(|o| Some(*o) != default)
        .map(|o| ("type".to_owned(), o.to_owned()))
        .collect()
}

/// Every cell of the matrix for the planned designs.
pub fn cells(plans: &[Plan]) -> Vec<Cell> {
    let parts = commands_for(EditorKind::Part);
    let assemblies = commands_for(EditorKind::Assembly);
    let mut out = Vec::new();
    for plan in plans {
        let commands = if plan.file.ends_with(".assembly") {
            &assemblies
        } else {
            &parts
        };
        let last_sketch = plan
            .entities
            .iter()
            .rfind(|e| e.kind == "sketch")
            .and_then(|e| e.sketch.clone());
        for c in commands {
            let open_sketch =
                c.id.starts_with("sketch.")
                    .then_some(last_sketch.as_deref())
                    .flatten();
            let mut forms: Vec<(String, Option<(String, String)>)> = vec![(String::new(), None)];
            forms.extend(
                variants(&c.descriptor)
                    .into_iter()
                    .map(|(f, o)| (format!("{f}={o}"), Some((f, o)))),
            );
            let greyed = unmet_facet(&c.descriptor["enabled"], &plan.facets);
            for (variant, set) in &forms {
                let set = set.as_ref().map(|(f, o)| (f.as_str(), o.as_str()));
                let name = if variant.is_empty() {
                    c.id.clone()
                } else {
                    format!("{}[{variant}]", c.id)
                };
                let mut push = |kind: &str, pick: &str, pos: usize, entity: Option<&Entity>| {
                    let (values, taken) = form_values(&c.descriptor, entity, set, open_sketch);
                    // The editor offers the pick when a shown field takes it, or when the
                    // command runs on a selection of its kind and the form is the default one.
                    let offered = entity.is_none()
                        || taken
                        || (variant.is_empty() && c.selection_kinds.iter().any(|k| k == kind));
                    out.push(Cell {
                        id: format!("{}|{name}|{kind}|{pick}", plan.file),
                        project: plan.project.clone(),
                        file: plan.file.clone(),
                        command: c.id.clone(),
                        variant: variant.clone(),
                        kind: kind.to_owned(),
                        pick: pick.to_owned(),
                        pos,
                        values,
                        selection: entity.map(|e| vec![e.pick.clone()]).unwrap_or_default(),
                        missing: c.missing.clone(),
                        not_offered: greyed.clone().or_else(|| {
                            (!offered).then(|| {
                                format!("no field of this form takes a {}", kind.replace('_', " "))
                            })
                        }),
                    });
                };
                if c.file_level {
                    push("file", "-", 0, None);
                }
                for kind in &c.kinds {
                    for (pos, e) in plan.entities.iter().filter(|e| &e.kind == kind).enumerate() {
                        push(&e.kind, &e.pick, pos, Some(e));
                    }
                }
            }
        }
    }
    out
}

/// Why a cell failed, coarsest first. `Pass` is the only success.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    Pass,
    /// No field of the form (in this variant) takes the entity, so the editor never offers the
    /// pick: a correct refusal, decided from the catalog without running the command.
    NotOffered,
    /// The command refused the input (a pick of the wrong kind, a value out of range, a
    /// required field the defaults leave empty). Its message says why.
    Refused,
    /// The edit was written and the kernel failed to build the new feature (OCCT's reason in
    /// the message), or a kernel analysis failed.
    KernelError,
    /// The edit was written and a feature fails to resolve or build for a reason other than
    /// the kernel (a reference that doesn't resolve, a dependency that fails).
    FeatureError,
    /// The edit was written and rebuilt, but the result is wrong: the text doesn't parse, no
    /// solid is left, the volume moved the wrong way or didn't change.
    InvalidResult,
    /// No handler runs the command (gap ledger, unavailable, or a dispatcher fall-through).
    MissingHandler,
    /// A panic inside the command or the rebuild. Always a bug.
    Panic,
    /// The cell ran past the time limit. Always a bug.
    Timeout,
    /// The worker process died (an abort or a signal) while running the cell. Always a bug.
    Crash,
}

impl Cause {
    pub fn as_str(self) -> &'static str {
        match self {
            Cause::Pass => "pass",
            Cause::NotOffered => "not_offered",
            Cause::Refused => "refused",
            Cause::KernelError => "kernel_error",
            Cause::FeatureError => "feature_error",
            Cause::InvalidResult => "invalid_result",
            Cause::MissingHandler => "missing_handler",
            Cause::Panic => "panic",
            Cause::Timeout => "timeout",
            Cause::Crash => "crash",
        }
    }

    pub const ALL: [Cause; 10] = [
        Cause::Pass,
        Cause::NotOffered,
        Cause::Refused,
        Cause::KernelError,
        Cause::FeatureError,
        Cause::InvalidResult,
        Cause::MissingHandler,
        Cause::Panic,
        Cause::Timeout,
        Cause::Crash,
    ];

    /// The cause's letter in the baseline's outcome strings.
    pub fn letter(self) -> char {
        match self {
            Cause::Pass => '.',
            Cause::NotOffered => '-',
            Cause::Refused => 'r',
            Cause::KernelError => 'k',
            Cause::FeatureError => 'f',
            Cause::InvalidResult => 'i',
            Cause::MissingHandler => 'm',
            Cause::Panic => 'P',
            Cause::Timeout => 'T',
            Cause::Crash => 'C',
        }
    }

    pub fn of_letter(c: char) -> Option<Cause> {
        Cause::ALL.iter().copied().find(|k| k.letter() == c)
    }

    /// A panic, timeout or crash: a bug wherever it shows.
    pub fn is_bug(self) -> bool {
        matches!(self, Cause::Panic | Cause::Timeout | Cause::Crash)
    }
}

/// One cell's outcome.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub cause: Cause,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    #[serde(default)]
    pub ms: u64,
}

impl Outcome {
    pub fn new(cause: Cause, reason: impl Into<String>) -> Self {
        let mut reason: String = reason.into();
        if reason.len() > 400 {
            let mut at = 400;
            while !reason.is_char_boundary(at) {
                at -= 1;
            }
            reason.truncate(at);
            reason.push('…');
        }
        Outcome {
            cause,
            reason,
            ms: 0,
        }
    }
}

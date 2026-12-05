//! Edit on a part feature reopens the command that made it, filled with the feature's inputs.
//!
//! [`lowered`] turns a command's form values into the feature it adds; it is the one mapping
//! from forms to features, and the edit dispatcher uses it to add and to change features.
//! [`feature_form`] reads it backwards: it takes the commands whose catalog edit adds the
//! feature's kind, fills their fields from what the feature holds (its references as picks,
//! its values, the fields' options and defaults) and keeps the values that lower to the same
//! feature exactly. A field's candidates come from its catalog kind, so a new command or field
//! round-trips without a mapping of its own; a feature that no command's form can write again
//! is refused with its reason, and the Desktop opens Properties on it instead. A 3D annotation
//! (`annotation:<id>`) reopens its Annotate command with the values Properties shows, and the
//! part's other named items theirs ([`crate::edit::part_items`]).

use crate::picks::Picks;
use runmat_cad::commands::{CommandDescriptor, EditOp, EditorKind, Field, FieldKind};
use runmat_cad::model::{AxisRef, FeatureKind, PartDocument, PlaneRef, PointRef};
use runmat_cad::refs::Reference;
use runmat_cad::syntax::edit::EditFailure;
use runmat_cad::syntax::refs::{print_axis, print_plane_or_face, print_point, print_reference};
use runmat_cad::syntax::value::print_value;
use runmat_cad::value::ValueExpr;
use serde::Serialize;
use serde_json::{json, Map, Value};

type Values = Map<String, Value>;

fn model(message: impl Into<String>) -> EditFailure {
    EditFailure::Model(message.into())
}

/// The features a part command adds from its form values, each with its id stem; `None` for a
/// command that adds no feature. Extrude, revolve and sweep add one per profile picked; an
/// offset Plane adds one per plane counted.
pub(crate) fn lowered(
    command: &str,
    values: &Values,
    picks: &Picks,
) -> Result<Option<Vec<(&'static str, Value)>>, EditFailure> {
    if let Some(kinds) = crate::features::profile_features(command, values, picks)? {
        return Ok(Some(kinds));
    }
    if let Some(kinds) = crate::features::plane_features(command, values, picks)? {
        return Ok(Some(kinds));
    }
    type Lower = fn(&str, &Values, &Picks) -> Result<Option<(&'static str, Value)>, EditFailure>;
    let chain: [Lower; 6] = [
        crate::direct_edits::direct_kind,
        crate::surface_edits::surface_kind,
        crate::weldment_edits::weldment_kind,
        crate::mold_edits::mold_kind,
        crate::sheet_metal_edits::sheet_metal_kind,
        crate::features::feature_kind,
    ];
    for lower in chain {
        if let Some(kind) = lower(command, values, picks)? {
            return Ok(Some(vec![kind]));
        }
    }
    Ok(None)
}

/// A command and the form values that make a feature again.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Form {
    pub command: String,
    pub values: Values,
}

thread_local! {
    /// The part editor's commands that add a feature, from the catalog.
    static ADDERS: Vec<CommandDescriptor> = runmat_cad::commands::catalog()
        .commands
        .into_iter()
        .filter(|c| {
            c.edit.op == EditOp::Add && c.edit.item.is_some() && c.editors.contains(&EditorKind::Part)
        })
        .collect();
}

/// The form of the command that makes feature `id` of the part, filled so that confirming it
/// writes the feature as it stands.
pub fn feature_form(path: &str, text: &str, id: &str) -> Result<Form, EditFailure> {
    let parsed = runmat_cad::syntax::parse_part(path, text);
    let document = parsed
        .document
        .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
    // A 3D annotation: its Annotate command's values, the ones Properties shows.
    if let Some(name) = id.strip_prefix(crate::annotate::ANNOTATION) {
        let annotation = document
            .pmi
            .annotations
            .iter()
            .find(|a| a.id == name)
            .ok_or_else(|| model(format!("the part has no annotation `{name}`")))?;
        let (command, values) = crate::annotate::form::values(&document, annotation)
            .ok_or_else(|| model(format!("`{name}` is edited in the source")))?;
        return Ok(Form {
            command: command.to_owned(),
            values,
        });
    }
    // A representation, publish, configuration, promoted part or annotation view.
    if crate::edit::part_items::is_item(id) {
        return crate::edit::part_items::form(&document, id);
    }
    let id = id.strip_prefix("feature:").unwrap_or(id);
    let feature = document
        .features
        .iter()
        .find(|f| f.id.0 == id)
        .ok_or_else(|| model(format!("the part has no feature `{id}`")))?;
    let target = serde_json::to_value(&feature.kind).map_err(|e| model(e.to_string()))?;
    let tag = target["feature"].as_str().unwrap_or_default().to_owned();
    let picks = Picks::new(&document, path, text);
    // A structural member reads straight into its form: the Size the search can't compose.
    if let Some(values) = crate::weldment_edits::member_form(&target) {
        let writes = lowered("weldment.structural-member", &values, &picks)
            .ok()
            .flatten()
            .and_then(|kinds| kinds.into_iter().next())
            .and_then(|(_, kind)| serde_json::from_value::<FeatureKind>(kind).ok());
        if writes.as_ref() == Some(&feature.kind) {
            return Ok(Form {
                command: "weldment.structural-member".into(),
                values,
            });
        }
    }
    // Members in a standard size or a sketch's region reopen in the Profile library.
    if let Some(values) = crate::edit::library::member_form(&target) {
        return Ok(Form {
            command: "weldment.profile-library".into(),
            values,
        });
    }
    let harvest = Harvest::of(&target, &document);
    let commands: Vec<CommandDescriptor> = ADDERS.with(|all| {
        let mut matching: Vec<CommandDescriptor> = all
            .iter()
            .filter(|c| c.edit.item.as_deref() == Some(tag.as_str()))
            .cloned()
            .collect();
        // A command whose variant the feature carries first (`boundary: true` is Boundary).
        matching.sort_by_key(|c| match &c.edit.variant {
            Some(v) if variant_matches(&target, &v.tag, &v.value) => 0,
            Some(_) => 2,
            None => 1,
        });
        matching
    });
    if commands.is_empty() {
        return Err(model(format!(
            "no command makes a {} feature; change `{id}` in Properties",
            tag.replace('_', " ")
        )));
    }
    for command in &commands {
        if let Ok(mut values) = search(command, &target, &picks, &harvest) {
            if command.inputs.iter().any(|f| f.id == "name") && command.id == "part.mate-connector"
            {
                values.insert("name".into(), json!(id));
            }
            return Ok(Form {
                command: command.id.clone(),
                values,
            });
        }
    }
    Err(model(format!(
        "`{id}` holds inputs the {} form can't show; change it in Properties",
        commands[0].label
    )))
}

fn variant_matches(target: &Value, tag: &str, value: &str) -> bool {
    match &target[tag] {
        Value::String(s) => s == value,
        Value::Bool(b) => b.to_string() == value,
        _ => false,
    }
}

/// What a feature holds, as field values could write it.
#[derive(Default)]
struct Harvest {
    /// Picks: references as their source text, features and sketches by Outline id.
    picks: Vec<String>,
    /// Lists of picks (a fillet's edges, a pattern's features).
    lists: Vec<Vec<String>>,
    /// Values as written (`{form: quantity, …}`).
    values: Vec<Value>,
    numbers: Vec<Value>,
    strings: Vec<String>,
    arrays: Vec<Value>,
}

impl Harvest {
    fn of(target: &Value, document: &PartDocument) -> Self {
        let mut h = Harvest::default();
        h.walk(target, document);
        h.picks.dedup();
        h
    }

    fn walk(&mut self, v: &Value, document: &PartDocument) {
        match v {
            Value::Object(o) => {
                if o.contains_key("form") && serde_json::from_value::<ValueExpr>(v.clone()).is_ok()
                {
                    push(&mut self.values, v.clone());
                    return;
                }
                for p in pick_texts(v, document) {
                    push(&mut self.picks, p);
                }
                for child in o.values() {
                    self.walk(child, document);
                }
            }
            Value::Array(items) => {
                push(&mut self.arrays, v.clone());
                // An item that is no pick itself may hold one (a hole position's `at`).
                let each: Vec<Vec<String>> = items
                    .iter()
                    .map(|i| match pick_texts(i, document) {
                        p if !p.is_empty() => p,
                        _ => i
                            .as_object()
                            .and_then(|o| {
                                o.values()
                                    .map(|v| pick_texts(v, document))
                                    .find(|p| !p.is_empty())
                            })
                            .unwrap_or_default(),
                    })
                    .collect();
                if !each.is_empty() && each.iter().all(|p| !p.is_empty()) {
                    push(&mut self.lists, each.iter().map(|p| p[0].clone()).collect());
                    // The same list in each element's other spelling (`feature:s1` and `sketch:s1`).
                    if each.iter().all(|p| p.len() > 1) {
                        push(&mut self.lists, each.iter().map(|p| p[1].clone()).collect());
                    }
                }
                for item in items {
                    self.walk(item, document);
                }
            }
            Value::String(s) => {
                for p in pick_texts(v, document) {
                    push(&mut self.picks, p);
                }
                push(&mut self.strings, s.clone());
            }
            Value::Number(_) => push(&mut self.numbers, v.clone()),
            _ => {}
        }
    }

    /// The values a field could hold, best first; the field's default comes from the catalog.
    fn candidates(&self, field: &Field) -> Vec<Value> {
        let mut out = Vec::new();
        candidates_of(&field.kind, self, &mut out);
        out
    }
}

fn candidates_of(kind: &FieldKind, h: &Harvest, out: &mut Vec<Value>) {
    match kind {
        FieldKind::Quantity { unit, .. } => {
            for v in &h.values {
                if v["form"] == "quantity" && v["unit"].as_str() == Some(unit.as_str()) {
                    push(out, v["value"].clone());
                }
                if let Some(edit) = value_edit(v) {
                    push(out, edit);
                }
            }
            // A plain number the feature keeps (an equation curve's parameter range).
            for n in &h.numbers {
                push(out, n.clone());
            }
        }
        FieldKind::Count { .. } => {
            for v in &h.values {
                if v["form"] == "number" {
                    push(out, v["value"].clone());
                }
                if let Some(edit) = value_edit(v) {
                    push(out, edit);
                }
            }
            for n in &h.numbers {
                if n.is_i64() || n.is_u64() {
                    push(out, n.clone());
                }
            }
        }
        FieldKind::Choice { options, .. } => {
            for o in options {
                push(out, json!(o.value));
            }
        }
        FieldKind::Boolean { .. } => {
            push(out, json!(true));
            push(out, json!(false));
        }
        FieldKind::Text { .. } => {
            for s in &h.strings {
                push(out, json!(s));
            }
            // An expression typed as text, printed back. A form writes a curve's parameter `t`
            // as the source's `input.t`, so the bare spelling is a candidate too.
            for v in &h.values {
                let Some(text) = serde_json::from_value::<ValueExpr>(v.clone())
                    .ok()
                    .and_then(|e| print_value(&e))
                else {
                    continue;
                };
                for name in h.strings.iter().filter(|s| is_word(s)) {
                    let bare = text.replace(&format!("input.{name}"), name);
                    if bare != text {
                        push(out, json!(bare));
                    }
                }
                push(out, json!(text));
            }
        }
        // A catalog part record is a circuit field; no part feature holds one.
        FieldKind::Part => {}
        FieldKind::Selection { multiple, .. } => {
            if *multiple {
                for l in &h.lists {
                    push(out, json!(l));
                }
            }
            for p in &h.picks {
                push(out, json!([p]));
            }
        }
        FieldKind::List { item, .. } => {
            // A list of picks (a hole's positions) takes the picks the feature lists.
            if matches!(**item, FieldKind::Selection { .. }) {
                for l in &h.lists {
                    push(out, json!(l));
                }
            }
            for a in &h.arrays {
                push(out, a.clone());
            }
            // A list of counts the feature keeps as records (a pattern's skipped instances,
            // `{instance: "linear", step: 2}`): each record's one integer.
            if matches!(**item, FieldKind::Count { .. }) {
                for a in &h.arrays {
                    let counts: Option<Vec<Value>> = a
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|i| match i {
                            Value::Number(n) if n.is_u64() => Some(i.clone()),
                            Value::Object(o) => {
                                let mut ints = o.values().filter(|v| v.is_u64());
                                let one = ints.next()?;
                                ints.next().is_none().then(|| one.clone())
                            }
                            _ => None,
                        })
                        .collect();
                    if let Some(counts) = counts.filter(|c| !c.is_empty()) {
                        push(out, Value::Array(counts));
                    }
                }
            }
        }
    }
}

/// Whether `s` is one identifier (a curve's parameter name).
fn is_word(s: &str) -> bool {
    let mut chars = s.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A value as the form's value editor holds it, its text printed.
fn value_edit(v: &Value) -> Option<Value> {
    let expr: ValueExpr = serde_json::from_value(v.clone()).ok()?;
    Some(
        json!({ "kind": "value", "value": v, "text": print_value(&expr)?, "scope": { "scope": "all" } }),
    )
}

fn push<T: PartialEq>(out: &mut Vec<T>, v: T) {
    if !out.contains(&v) {
        out.push(v);
    }
}

/// The picks a model value can be written as: a reference's text, a datum's, a sketch or
/// feature by its Outline id, a profile's regions.
pub(crate) fn pick_texts(v: &Value, document: &PartDocument) -> Vec<String> {
    let mut out = Vec::new();
    match v {
        Value::String(s) => {
            if let Some(f) = document.features.iter().find(|f| f.id.0 == *s) {
                out.push(format!("feature:{s}"));
                if matches!(f.kind, FeatureKind::Sketch(_)) {
                    out.push(format!("sketch:{s}"));
                }
            }
        }
        Value::Object(o) => {
            let typed = || -> Option<String> {
                if o.contains_key("ref") {
                    return print_reference(&serde_json::from_value::<Reference>(v.clone()).ok()?);
                }
                if o.contains_key("on") {
                    return print_plane_or_face(
                        &serde_json::from_value::<PlaneRef>(v.clone()).ok()?,
                    );
                }
                if o.contains_key("along") {
                    return print_axis(&serde_json::from_value::<AxisRef>(v.clone()).ok()?);
                }
                if o.contains_key("point") {
                    let point = serde_json::from_value::<PointRef>(v.clone()).ok()?;
                    return print_point(&point, &print_value);
                }
                None
            };
            if let Some(text) = typed() {
                // A feature's body or a datum also by its Outline id.
                for (prefix, stem) in [
                    ("feature.", ".body"),
                    ("plane.", ""),
                    ("axis.", ""),
                    ("point.", ""),
                ] {
                    if let Some(id) = text.strip_prefix(prefix).and_then(|r| r.strip_suffix(stem)) {
                        if !id.contains('.') && !id.contains('(') {
                            out.push(format!("feature:{id}"));
                        }
                    }
                }
                out.push(text);
            }
            // A profile: a whole sketch, or its regions by their loops.
            if let Some(sketch) = o.get("sketch").and_then(Value::as_str) {
                match o
                    .get("loops")
                    .and_then(Value::as_array)
                    .filter(|l| !l.is_empty())
                {
                    Some(loops) => {
                        let loops: Vec<String> = loops
                            .iter()
                            .filter_map(Value::as_array)
                            .map(|l| {
                                l.iter()
                                    .filter_map(Value::as_str)
                                    .collect::<Vec<_>>()
                                    .join(",")
                            })
                            .collect();
                        out.push(format!("sketch.{sketch}.region({})", loops.join(";")));
                    }
                    None if o.keys().all(|k| k == "sketch" || k == "loops") => {
                        out.push(format!("feature:{sketch}"));
                        out.push(format!("sketch:{sketch}"));
                    }
                    None => {}
                }
            }
        }
        _ => {}
    }
    out
}

/// The field's starting value: the catalog default, or empty.
fn default_of(field: &Field) -> Value {
    match &field.kind {
        FieldKind::Quantity { default, .. } => default.map(|d| json!(d)).unwrap_or(Value::Null),
        FieldKind::Count { default, .. } => default.map(|d| json!(d)).unwrap_or(Value::Null),
        FieldKind::Choice {
            options, default, ..
        } => default
            .clone()
            .or_else(|| options.first().map(|o| o.value.clone()))
            .map(Value::String)
            .unwrap_or(Value::Null),
        FieldKind::Boolean { default } => json!(default),
        FieldKind::Text { default, .. } => json!(default.clone().unwrap_or_default()),
        FieldKind::Selection { .. } | FieldKind::List { .. } => json!([]),
        FieldKind::Part => Value::Null,
    }
}

/// How far `values` lower from `target`: `None` when they don't lower, else the leaves that differ.
fn distance_of(
    command: &str,
    values: &Values,
    picks: &Picks,
    target: &Value,
) -> Result<usize, String> {
    let mut kinds = lowered(command, values, picks)
        .map_err(|e| e.to_string())?
        .ok_or("no feature")?;
    if kinds.len() != 1 {
        return Err("no single feature".into());
    }
    let (_, kind) = kinds.remove(0);
    // Through the model, so defaults read as the stored feature reads them.
    let mut kind = kind;
    keep_names(target, &mut kind);
    let kind: FeatureKind = serde_json::from_value(kind).map_err(|e| e.to_string())?;
    let kind = serde_json::to_value(&kind).map_err(|e| e.to_string())?;
    Ok(distance(&kind, target))
}

/// Named items keep their names through an edit: a list's items (a hole's positions `a`, `b`)
/// take the edited feature's names in order, as the form numbers them afresh (`p1`, `p2`), so
/// what refers to them by name still finds them.
pub(crate) fn keep_names(old: &Value, new: &mut Value) {
    match (old, new) {
        (Value::Object(o), Value::Object(n)) => {
            for (k, v) in n.iter_mut() {
                if let Some(ov) = o.get(k) {
                    keep_names(ov, v);
                }
            }
        }
        (Value::Array(o), Value::Array(n)) => {
            for (ov, nv) in o.iter().zip(n.iter_mut()) {
                if let (Some(key), Some(slot)) = (ov.get("key"), nv.get_mut("key")) {
                    *slot = key.clone();
                }
                keep_names(ov, nv);
            }
        }
        _ => {}
    }
}

fn leaves(v: &Value) -> usize {
    match v {
        Value::Object(o) => o.values().map(leaves).sum::<usize>().max(1),
        Value::Array(a) => a.iter().map(leaves).sum::<usize>().max(1),
        Value::Null => 0,
        _ => 1,
    }
}

fn distance(a: &Value, b: &Value) -> usize {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let mut d = 0;
            for (k, v) in x {
                d += distance(v, y.get(k).unwrap_or(&Value::Null));
            }
            for (k, v) in y {
                if !x.contains_key(k) {
                    d += leaves(v);
                }
            }
            d
        }
        (Value::Array(x), Value::Array(y)) => {
            let mut d = 0;
            for i in 0..x.len().max(y.len()) {
                d += distance(
                    x.get(i).unwrap_or(&Value::Null),
                    y.get(i).unwrap_or(&Value::Null),
                );
            }
            d
        }
        _ if a == b => 0,
        _ => leaves(a).max(leaves(b)).max(1),
    }
}

/// Values for `command`'s fields that lower to `target` exactly, or `None`. Coordinate descent
/// from the catalog defaults: one field at a time while that brings the feature closer, then two
/// at once (a choice and the value it shows, two picks a feature needs together).
fn search(
    command: &CommandDescriptor,
    target: &Value,
    picks: &Picks,
    harvest: &Harvest,
) -> Result<Values, Values> {
    let fields = &command.inputs;
    let candidates: Vec<Vec<Value>> = fields.iter().map(|f| harvest.candidates(f)).collect();
    let mut values: Values = fields
        .iter()
        .map(|f| (f.id.clone(), default_of(f)))
        .collect();
    // The same values come round again in later rounds: each lowers once.
    let mut seen: std::collections::HashMap<String, Result<usize, String>> = Default::default();
    let mut tries = 0usize;
    let mut score = |values: &Values, tries: &mut usize| -> Result<usize, String> {
        let key = serde_json::to_string(values).unwrap_or_default();
        if let Some(d) = seen.get(&key) {
            return d.clone();
        }
        *tries += 1;
        let d = distance_of(&command.id, values, picks, target);
        seen.insert(key, d.clone());
        d
    };
    let mut best = score(&values, &mut tries);
    // While the form doesn't lower, a value that moves the refusal on to a new one (the face
    // is in, now the positions are asked for) is progress, unless the refusal names the value.
    let mut refusals: std::collections::HashSet<String> = Default::default();
    if let Err(e) = &best {
        refusals.insert(e.clone());
    }
    let mut better = |new: &Result<usize, String>, old: &Result<usize, String>, value: &Value| {
        match (new, old) {
            (Ok(a), Ok(b)) => a < b,
            (Ok(_), Err(_)) => true,
            (Err(n), Err(_)) => {
                let named = value
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| {
                        value
                            .as_array()
                            .and_then(|a| a.first())
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                    })
                    .is_some_and(|v| !v.is_empty() && n.contains(&v));
                !named && refusals.insert(n.clone())
            }
            _ => false,
        }
    };
    // Lowering is cheap, but a form with many fields and picks has many pairs.
    const BUDGET: usize = 6_000;
    for _round in 0..12 {
        if best == Ok(0) || tries > BUDGET {
            break;
        }
        let mut moved = false;
        for (i, field) in fields.iter().enumerate() {
            for c in &candidates[i] {
                if values.get(&field.id) == Some(c) {
                    continue;
                }
                let old = values.insert(field.id.clone(), c.clone());
                let d = score(&values, &mut tries);
                if better(&d, &best, c) {
                    best = d;
                    moved = true;
                } else if let Some(old) = old {
                    values.insert(field.id.clone(), old);
                }
            }
        }
        if moved {
            continue;
        }
        // Two fields at once: a choice with the field it shows, or (while the form doesn't
        // lower yet) two picks it needs together.
        let pairable = |f: &Field| match f.kind {
            FieldKind::Choice { .. } | FieldKind::Boolean { .. } => true,
            FieldKind::Selection { .. } => best.is_err(),
            _ => false,
        };
        'pairs: for (i, a) in fields.iter().enumerate() {
            if !pairable(a) {
                continue;
            }
            for ca in &candidates[i] {
                if values.get(&a.id) == Some(ca) {
                    continue;
                }
                for (j, b) in fields.iter().enumerate() {
                    if i == j || (best.is_err() && !pairable(b)) {
                        continue;
                    }
                    for cb in &candidates[j] {
                        if values.get(&b.id) == Some(cb) {
                            continue;
                        }
                        if tries > BUDGET {
                            break 'pairs;
                        }
                        let mut next = values.clone();
                        next.insert(a.id.clone(), ca.clone());
                        next.insert(b.id.clone(), cb.clone());
                        let d = score(&next, &mut tries);
                        if better(&d, &best, cb) {
                            best = d;
                            values = next;
                            moved = true;
                            break 'pairs;
                        }
                    }
                }
            }
        }
        if !moved {
            break;
        }
    }
    if best == Ok(0) {
        Ok(values)
    } else {
        Err(values)
    }
}

/// Where the closest form of each command that makes feature `id` still differs from it: the
/// differing paths of the lowered feature, or the lowering's refusal. For tests and reports.
#[cfg(test)]
pub(crate) fn closest(path: &str, text: &str, id: &str) -> String {
    let parsed = runmat_cad::syntax::parse_part(path, text);
    let Some(document) = parsed.document else {
        return "no document".into();
    };
    let Some(feature) = document.features.iter().find(|f| f.id.0 == id) else {
        return "no feature".into();
    };
    let target = serde_json::to_value(&feature.kind).unwrap_or_default();
    let tag = target["feature"].as_str().unwrap_or_default().to_owned();
    let picks = Picks::new(&document, path, text);
    let harvest = Harvest::of(&target, &document);
    let mut out = Vec::new();
    ADDERS.with(|all| {
        for command in all
            .iter()
            .filter(|c| c.edit.item.as_deref() == Some(tag.as_str()))
        {
            let values = match search(command, &target, &picks, &harvest) {
                Ok(_) => continue,
                Err(v) => v,
            };
            let got = match lowered(&command.id, &values, &picks) {
                Ok(Some(mut k)) if k.len() == 1 => {
                    let k = k.remove(0).1;
                    match serde_json::from_value::<FeatureKind>(k) {
                        Ok(k) => serde_json::to_value(&k).unwrap_or_default(),
                        Err(e) => {
                            out.push(format!("{}: {e}", command.id));
                            continue;
                        }
                    }
                }
                Ok(_) => {
                    out.push(format!("{}: no single feature", command.id));
                    continue;
                }
                Err(e) => {
                    out.push(format!("{}: {e}", command.id));
                    continue;
                }
            };
            let mut paths = Vec::new();
            diff_paths(&got, &target, "", &mut paths);
            out.push(format!("{}: {}", command.id, paths.join(" ")));
        }
    });
    out.join(" / ")
}

#[cfg(test)]
fn diff_paths(a: &Value, b: &Value, at: &str, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                diff_paths(
                    x.get(k).unwrap_or(&Value::Null),
                    y.get(k).unwrap_or(&Value::Null),
                    &format!("{at}.{k}"),
                    out,
                );
            }
        }
        _ if a == b => {}
        _ => out.push(format!(
            "{at}={}≠{}",
            a.to_string().chars().take(60).collect::<String>(),
            b.to_string().chars().take(60).collect::<String>()
        )),
    }
}

#[cfg(test)]
#[path = "feature_form_tests.rs"]
mod tests;

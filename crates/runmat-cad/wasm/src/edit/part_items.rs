//! Edit on a part item that isn't a feature: a representation, a publish, a configuration, a
//! part made from a body, and an annotation view. [`form`] reads the item back into the command
//! that makes it; [`replace`] is Confirm on that command. The item is taken out, the command
//! writes it again from the form, and the written item goes back to the old one's place, keeping
//! what the form doesn't show (a configuration's overrides, a representation's body when none is
//! picked) and the old name unless the form renamed it.

use super::{item_swap::swap_in, model, EditRequest};
use crate::feature_form::{pick_texts, Form};
use runmat_cad::model::items::PublishTarget;
use runmat_cad::model::{datum::DatumRef, PartDocument};
use runmat_cad::syntax::edit::{edit_part, EditFailure, SourceChange};
use runmat_cad::syntax::parse_part;
use runmat_cad::syntax::value::print_value;
use runmat_cad::value::ValueExpr;
use serde_json::{json, Map, Value};

/// Outline id prefixes of the part items [`form`] reads.
const PREFIXES: &[&str] = &[
    "representation:",
    "publish:",
    "configuration:",
    "part:",
    "annotation_view:",
];

/// Whether `id` names a part item Edit reopens through [`form`].
pub(crate) fn is_item(id: &str) -> bool {
    PREFIXES.iter().any(|p| id.starts_with(p))
}

fn value_edit(e: &ValueExpr) -> Value {
    json!({ "kind": "value", "value": e, "text": print_value(e).unwrap_or_default(), "scope": { "scope": "all" } })
}

/// The command and values that make the part item `id` again.
pub(crate) fn form(document: &PartDocument, id: &str) -> Result<Form, EditFailure> {
    let (prefix, name) = id.split_once(':').unwrap_or((id, ""));
    let missing = || {
        model(format!(
            "the part has no {} `{name}`",
            prefix.replace('_', " ")
        ))
    };
    let pick = |v: Value| -> Vec<Value> {
        pick_texts(&v, document)
            .into_iter()
            .take(1)
            .map(Value::String)
            .collect()
    };
    let mut values = Map::new();
    let command = match prefix {
        "representation" => {
            let r = document
                .representations
                .iter()
                .find(|r| r.name == name)
                .ok_or_else(missing)?;
            values.insert("kind".into(), json!(r.kind.key()));
            values.insert("name".into(), json!(name));
            let body = r.body.as_ref().map_or_else(Vec::new, |b| {
                pick(serde_json::to_value(b).unwrap_or_default())
            });
            values.insert("body".into(), Value::Array(body));
            for (field, v) in [
                ("max_fillet", &r.max_fillet),
                ("max_hole", &r.max_hole),
                ("max_chamfer", &r.max_chamfer),
            ] {
                if let Some(v) = v {
                    values.insert(field.into(), value_edit(v));
                }
            }
            values.insert("keep_regions".into(), json!(r.keep_regions));
            "simulate.representation"
        }
        "publish" => {
            let p = document
                .publishes
                .iter()
                .find(|p| p.name.as_str() == name)
                .ok_or_else(missing)?;
            values.insert("name".into(), json!(name));
            let (target, item) = match &p.target {
                PublishTarget::Region { region } => {
                    ("region", format!("region:{}", region.as_str()))
                }
                PublishTarget::Datum {
                    datum: DatumRef::Feature { feature },
                } => ("frame", format!("feature:{}", feature.0)),
                PublishTarget::Value { input } => ("value", format!("input:{}", input.as_str())),
                PublishTarget::Entities { references, .. } => {
                    values.insert("target".into(), json!("path"));
                    let edges: Vec<Value> = references
                        .iter()
                        .flat_map(|r| pick(serde_json::to_value(r).unwrap_or_default()))
                        .collect();
                    values.insert("edges".into(), Value::Array(edges));
                    return Ok(Form {
                        command: "simulate.publish".into(),
                        values,
                    });
                }
                _ => return Err(model(format!("`{name}` is changed in the source"))),
            };
            values.insert("target".into(), json!(target));
            values.insert("item".into(), json!([item]));
            "simulate.publish"
        }
        "configuration" => {
            document
                .configurations
                .iter()
                .find(|c| c.name.as_str() == name)
                .ok_or_else(missing)?;
            values.insert("name".into(), json!(name));
            values.insert("based_on".into(), json!(""));
            "manage.configurations"
        }
        "part" => {
            let p = document
                .parts
                .iter()
                .find(|p| p.name.as_str() == name)
                .ok_or_else(missing)?;
            values.insert("name".into(), json!(name));
            values.insert(
                "body".into(),
                Value::Array(pick(serde_json::to_value(&p.body).unwrap_or_default())),
            );
            "part.body-promote"
        }
        "annotation_view" => {
            let v = document
                .pmi
                .views
                .iter()
                .find(|v| v.name == name)
                .ok_or_else(missing)?;
            let word = [
                "front",
                "back",
                "right",
                "left",
                "top",
                "bottom",
                "isometric",
            ]
            .into_iter()
            .find(|w| crate::annotate::view::orientation(w) == Some((v.from, v.up)))
            .ok_or_else(|| {
                model(format!(
                    "`{name}` looks from a custom direction; change it in Properties"
                ))
            })?;
            values.insert("name".into(), json!(name));
            values.insert("orientation".into(), json!(word));
            let members: Vec<Value> = document
                .pmi
                .annotations
                .iter()
                .filter(|a| a.view.as_deref() == Some(name))
                .map(|a| json!(format!("{}{}", crate::annotate::ANNOTATION, a.id)))
                .collect();
            values.insert("annotations".into(), Value::Array(members));
            "annotate.annotation-view"
        }
        _ => return Err(missing()),
    };
    Ok(Form {
        command: command.into(),
        values,
    })
}

/// Takes item `id` out of the part (an annotation view's annotations stay, in no view).
fn remove(document: &mut PartDocument, id: &str) -> Result<(), EditFailure> {
    let (prefix, name) = id.split_once(':').unwrap_or((id, ""));
    match prefix {
        "representation" => document.representations.retain(|r| r.name != name),
        "publish" => document.publishes.retain(|p| p.name.as_str() != name),
        "configuration" => document.configurations.retain(|c| c.name.as_str() != name),
        "part" => document.parts.retain(|p| p.name.as_str() != name),
        "annotation_view" => crate::annotate::view::remove(&mut document.pmi, name)?,
        _ => {}
    }
    Ok(())
}

/// Puts the item the command wrote back in the old item's place ([`swap_in`]).
fn restore(
    before: &PartDocument,
    after: &mut PartDocument,
    id: &str,
    typed: Option<&str>,
) -> Result<(), EditFailure> {
    let (prefix, name) = id.split_once(':').unwrap_or((id, ""));
    match prefix {
        "representation" => swap_in(
            &before.representations,
            &mut after.representations,
            "name",
            name,
            typed,
            true,
        ),
        "publish" => swap_in(
            &before.publishes,
            &mut after.publishes,
            "name",
            name,
            typed,
            true,
        ),
        "configuration" => swap_in(
            &before.configurations,
            &mut after.configurations,
            "name",
            name,
            typed,
            true,
        ),
        "part" => swap_in(&before.parts, &mut after.parts, "name", name, typed, true),
        "annotation_view" => swap_in(
            &before.pmi.views,
            &mut after.pmi.views,
            "name",
            name,
            typed,
            true,
        ),
        _ => Ok(()),
    }
}

/// Confirm on a command Edit reopened on part item `id`: `run` writes the item again on the part
/// without it, and the written item takes the old one's place.
pub(crate) fn replace(
    path: &str,
    text: &str,
    request: &EditRequest,
    id: &str,
    run: impl FnOnce(&str, &EditRequest) -> Result<(SourceChange, String), EditFailure>,
) -> Result<(SourceChange, String), EditFailure> {
    let parsed = parse_part(path, text);
    let before = parsed
        .document
        .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
    let without = edit_part(text, path, |d| remove(d, id))?.source;
    let mut request = request.clone();
    request.replace = None;
    let (written, _) = run(&without, &request)?;
    let parsed = parse_part(path, &written.source);
    let mut after = parsed
        .document
        .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
    let typed = request.values.get("name").and_then(Value::as_str);
    restore(&before, &mut after, id, typed)?;
    let change = edit_part(text, path, |d| {
        *d = after;
        Ok(())
    })?;
    let name = id.split_once(':').map_or(id, |(_, n)| n);
    Ok((change, format!("Edited {name}")))
}

#[cfg(test)]
mod tests {
    use crate::edit::edit_json;
    use crate::feature_form::feature_form;
    use crate::runtime::Files;
    use serde_json::{json, Value};

    const PUCK: &str = "part puck {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    output puck = { body = feature.puck.body }\n}\n";
    const PATH: &str = "/p/puck.part";

    fn run(text: &str, request: Value) -> String {
        let out: Value =
            serde_json::from_str(&edit_json(PATH, text, &Files::new(), &request.to_string()))
                .unwrap();
        assert_eq!(out["ok"], true, "{out}");
        out["files"][0]["text"].as_str().unwrap_or(text).to_owned()
    }

    #[test]
    fn a_representation_reopens_filled_and_confirm_changes_it_in_place() {
        let text = run(
            PUCK,
            json!({ "command": "simulate.defeature", "values": { "name": "simple", "max_fillet": 2, "max_hole": 3, "max_chamfer": 1, "keep_regions": true } }),
        );
        let form = feature_form(PATH, &text, "representation:simple").unwrap();
        assert_eq!(form.command, "simulate.representation");
        assert_eq!(form.values["kind"], "defeatured");
        assert_eq!(form.values["name"], "simple");
        // As read, Confirm writes it back unchanged.
        let same = run(
            &text,
            json!({ "command": form.command, "values": form.values, "replace": "representation:simple" }),
        );
        assert_eq!(same, text);
        let mut values = form.values.clone();
        values.insert("max_hole".into(), json!(6));
        let edited = run(
            &text,
            json!({ "command": "simulate.representation", "values": values, "replace": "representation:simple" }),
        );
        assert!(
            edited.contains("6 mm")
                && edited.matches("simple").count() == text.matches("simple").count(),
            "{edited}"
        );
    }

    #[test]
    fn a_promoted_part_reopens_in_promote_and_confirm_renames_it_in_place() {
        // Two bodies and no part output yet: the second body (the lid) becomes part `cover`.
        let two = "part puck {\n    sketch s1 on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature base = extrude(profile = sketch.s1, distance = 5 mm)\n    sketch s2 on origin.xy {\n        c = circle(center = [30 mm, 0 mm], radius = 5 mm)\n    }\n    feature lid = extrude(profile = sketch.s2, distance = 5 mm, mode = new)\n}\n";
        let text = run(
            two,
            json!({ "command": "part.body-promote", "values": { "body": "body:1", "name": "cover" } }),
        );
        assert!(
            text.contains("output cover = { body = feature.lid.body }"),
            "{text}"
        );
        let form = feature_form(PATH, &text, "part:cover").unwrap();
        assert_eq!(form.command, "part.body-promote");
        assert_eq!(form.values["name"], "cover");
        // As read, Confirm writes it back unchanged.
        let same = run(
            &text,
            json!({ "command": form.command, "values": form.values, "replace": "part:cover" }),
        );
        assert_eq!(same, text);
        let mut values = form.values.clone();
        values.insert("name".into(), json!("lid"));
        let renamed = run(
            &text,
            json!({ "command": "part.body-promote", "values": values, "replace": "part:cover" }),
        );
        assert!(
            renamed.contains("output lid = ") && !renamed.contains("cover"),
            "{renamed}"
        );
        // Delete on its row takes the part output away; the body stays.
        let deleted = run(
            &renamed,
            json!({ "command": "part.delete", "values": {}, "selection": ["part:lid"] }),
        );
        assert!(
            !deleted.contains("output lid") && deleted.contains("feature lid ="),
            "{deleted}"
        );
    }

    #[test]
    fn a_configuration_edited_keeps_what_its_form_does_not_show() {
        let text = run(
            PUCK,
            json!({ "command": "manage.configurations", "values": { "name": "long" } }),
        );
        let form = feature_form(PATH, &text, "configuration:long").unwrap();
        assert_eq!(form.command, "manage.configurations");
        let renamed = run(
            &text,
            json!({ "command": "manage.configurations", "values": { "name": "longer", "based_on": "" }, "replace": "configuration:long" }),
        );
        assert!(
            renamed.contains("longer") && renamed.matches("long").count() == 1,
            "{renamed}"
        );
    }
}

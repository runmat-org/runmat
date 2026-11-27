//! Edit on an assembly item reopens the command that made it, filled from the item, and Confirm
//! changes that item in place: the assembly's side of the part's Edit ([`crate::feature_form`]).
//!
//! [`form`] reads an item back into its command's form. The values come from the compiled
//! assembly's rows (the ones the Outline shows), so the form shows what the row shows: an
//! assembly feature's sketch, type, sizes and components, a connector's frame, a configuration's
//! values and picks, an envelope's name and owner, a publish's item, a contact's bonding, an
//! option's values and effectivity, and an explode step's components and distance.
//!
//! [`swap`] is the replace half. The command runs on the assembly with the item still in it and
//! the item in the selection, so a command that changes an item it is given (an envelope or a
//! publish by its name, a contact picked in the Outline) does so. A command that adds a new item
//! instead (an explode step) leaves both; [`swap`] then moves the new one into the old one's place
//! under the old name, so what names it still finds it. What the new item leaves empty (a step's
//! components when none are picked) it takes from the old one.

use crate::edit::item_swap::swap_in;
use crate::edit::model;
use crate::feature_form::Form;
use crate::runtime::{compile_assembly, Files};
use runmat_cad::assembly::explode::{ExplodeMotion, ExplodeStep};
use runmat_cad::assembly::model::AssemblyDocument;
use runmat_cad::syntax::edit::EditFailure;
use runmat_cad::syntax::value::print_value;
use runmat_cad::value::ValueExpr;
use serde_json::{json, Map, Value};

/// Outline id prefixes Edit reopens, with the command that makes each.
const COMMANDS: &[(&str, &str)] = &[
    ("operation:", "assembly.feature"),
    ("connector:", "assembly.mate-connector"),
    ("publish:", "assembly.publish"),
    ("configuration:", "assembly.configurations"),
    ("display_state:", "assembly.configurations"),
    ("envelope:", "assembly.envelope"),
    ("contact:", "assembly.contacts"),
    ("option:", "assembly.options-effectivity"),
    ("explode_step:", "explode.step"),
    ("exploded:", "explode.new"),
];

/// The command and form values that make the assembly item `id` (an Outline id) again.
pub(crate) fn form(path: &str, text: &str, files: &Files, id: &str) -> Result<Form, EditFailure> {
    let Some((prefix, command)) = COMMANDS.iter().find(|(p, _)| id.starts_with(p)) else {
        return Err(model(format!(
            "`{id}` isn't made by a command's form; change it in Properties"
        )));
    };
    let name = &id[prefix.len()..];
    let (index, _, _) =
        compile_assembly(path, text, files).map_err(|_| model("the assembly doesn't compile"))?;
    let uuid_of = |occurrence: &str| -> Value {
        index["occurrences"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|o| o["path"].as_str() == Some(occurrence))
            .and_then(|o| o["uuid"].as_str())
            .map_or_else(|| json!(occurrence), |u| json!(format!("occurrence:{u}")))
    };
    let row = |section: &str, key: &str| -> Result<Value, EditFailure> {
        index[section]
            .as_array()
            .into_iter()
            .flatten()
            .find(|r| {
                r[key].as_str() == Some(name)
                    && (section != "configurations"
                        || r["kind"].as_str() == prefix.strip_suffix(':'))
            })
            .cloned()
            .ok_or_else(|| model(format!("the assembly has no `{name}`")))
    };
    let mut values = Map::new();
    match *prefix {
        "operation:" => {
            let r = row("operations", "name")?;
            values = r["values"].as_object().cloned().unwrap_or_default();
            values.insert("name".into(), json!(name));
            values.insert(
                "profile".into(),
                json!([format!("feature:{}", r["sketch"].as_str().unwrap_or(""))]),
            );
            let components: Vec<Value> = r["components"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(uuid_of)
                .collect();
            values.insert("components".into(), Value::Array(components));
        }
        "connector:" => {
            values = row("connectors", "name")?["values"]
                .as_object()
                .cloned()
                .unwrap_or_default();
            // It keeps what it stands on unless a new pick replaces it.
            values.insert("on".into(), json!([]));
        }
        "publish:" => {
            let r = row("publishes", "name")?;
            values.insert("name".into(), json!(name));
            let item = r["item"].as_str().map_or_else(Vec::new, |i| vec![json!(i)]);
            values.insert("item".into(), Value::Array(item));
        }
        "configuration:" | "display_state:" => {
            values = row("configurations", "name")?["form"]
                .as_object()
                .cloned()
                .unwrap_or_default();
        }
        "envelope:" => {
            let r = row("envelopes", "name")?;
            values.insert("name".into(), json!(name));
            values.insert("keep_out".into(), r["keep_out"].clone());
            // Its box stays unless new components to fit round are picked.
            values.insert("around".into(), json!([]));
            let owner = r["owner"]
                .as_str()
                .map_or_else(Vec::new, |o| vec![uuid_of(o)]);
            values.insert("owner".into(), Value::Array(owner));
        }
        "contact:" => {
            values.insert("bonded".into(), row("contacts", "name")?["bonded"].clone());
        }
        "option:" => {
            let r = row("options", "name")?;
            values.insert("option".into(), json!(name));
            values.insert("values".into(), r["values"].clone());
            values.insert(
                "effectivity".into(),
                json!(r["effectivity"].as_str().unwrap_or("")),
            );
        }
        "explode_step:" => {
            let scope = crate::runtime::module_scope(path, text, files);
            let parsed = runmat_cad::syntax::parse_assembly_in(path, text, &scope);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            let step = explode_step(&document, name)
                .ok_or_else(|| model(format!("the assembly has no explode step `{name}`")))?;
            let (command, distance) = match &step.motion {
                ExplodeMotion::Translate { distance, .. } => ("explode.step", distance),
                ExplodeMotion::Radial { distance, .. } => ("explode.radial", distance),
                ExplodeMotion::Rotate { .. } => {
                    return Err(model(format!(
                        "`{name}` turns its components; change it in the source"
                    )))
                }
            };
            let components: Vec<Value> = step
                .occurrences
                .iter()
                .map(|p| uuid_of(&p.to_string()))
                .collect();
            values.insert("components".into(), Value::Array(components));
            // An empty pick keeps the step's direction or axis.
            let pick = if command == "explode.radial" {
                "axis"
            } else {
                "direction"
            };
            values.insert(pick.into(), json!([]));
            values.insert("distance".into(), value_edit(distance));
            return Ok(Form {
                command: command.into(),
                values,
            });
        }
        "exploded:" => {
            values.insert("name".into(), json!(name));
        }
        _ => unreachable!("every prefix has a reading"),
    }
    Ok(Form {
        command: (*command).into(),
        values,
    })
}

fn value_edit(e: &ValueExpr) -> Value {
    json!({ "kind": "value", "value": e, "text": print_value(e).unwrap_or_default(), "scope": { "scope": "all" } })
}

/// The step `<view>/<id>` of an exploded view.
pub(super) fn explode_step<'a>(
    document: &'a AssemblyDocument,
    name: &str,
) -> Option<&'a ExplodeStep> {
    let (view, id) = name.split_once('/')?;
    document
        .exploded
        .iter()
        .find(|v| v.name == view)?
        .steps
        .iter()
        .find(|s| s.id == id)
}

/// After a command an Edit reopened on `id` ran: when it added a new item beside the old one,
/// the new one takes the old one's place and name. An id Edit doesn't reopen changes nothing.
pub(super) fn swap(
    before: &AssemblyDocument,
    after: &mut AssemblyDocument,
    id: &str,
    typed: Option<&str>,
) -> Result<(), EditFailure> {
    let Some((prefix, name)) = id.split_once(':') else {
        return Ok(());
    };
    match prefix {
        "operation" => swap_in(
            &before.operations,
            &mut after.operations,
            "name",
            name,
            typed,
            false,
        ),
        "connector" => swap_in(
            &before.connectors,
            &mut after.connectors,
            "name",
            name,
            typed,
            false,
        ),
        "publish" => swap_in(
            &before.publishes,
            &mut after.publishes,
            "name",
            name,
            typed,
            false,
        ),
        "configuration" => swap_in(
            &before.configurations,
            &mut after.configurations,
            "name",
            name,
            typed,
            false,
        ),
        "display_state" => swap_in(
            &before.display_states,
            &mut after.display_states,
            "name",
            name,
            typed,
            false,
        ),
        "envelope" => swap_in(
            &before.envelopes,
            &mut after.envelopes,
            "name",
            name,
            typed,
            false,
        ),
        "contact" => swap_in(
            &before.contacts,
            &mut after.contacts,
            "name",
            name,
            typed,
            false,
        ),
        "exploded" => swap_in(
            &before.exploded,
            &mut after.exploded,
            "name",
            name,
            typed,
            false,
        ),
        "explode_step" => {
            let Some((view, step)) = name.split_once('/') else {
                return Ok(());
            };
            let (Some(old), Some(new)) = (
                before.exploded.iter().find(|v| v.name == view),
                after.exploded.iter_mut().find(|v| v.name == view),
            ) else {
                return Ok(());
            };
            swap_in(&old.steps, &mut new.steps, "id", step, typed, false)
        }
        _ => Ok(()),
    }
}

/// Confirm on a command Edit reopened on `id`: the command sees the item selected.
pub(super) fn with_item(request: &super::EditRequest, id: &str) -> super::EditRequest {
    let mut request = request.clone();
    if !request.selection.iter().any(|s| s == id) {
        request.selection.push(id.to_owned());
    }
    request
}

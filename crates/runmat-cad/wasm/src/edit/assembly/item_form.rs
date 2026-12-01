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
    ("occurrence:", "assembly.insert"),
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
    ("motion:", "motion.animation"),
    ("position:", "motion.mate-controller"),
];

/// The command and form values that make the assembly item `id` (an Outline id) again.
pub(crate) fn form(path: &str, text: &str, files: &Files, id: &str) -> Result<Form, EditFailure> {
    let Some((prefix, command)) = COMMANDS.iter().find(|(p, _)| id.starts_with(p)) else {
        return Err(model(format!(
            "`{id}` isn't made by a command's form; change it in Properties"
        )));
    };
    let name = &id[prefix.len()..];
    if *prefix == "occurrence:" && name.contains('/') {
        return Err(model(format!(
            "`{id}` isn't made by a command's form; change it in Properties"
        )));
    }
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
        "occurrence:" => {
            // The row names the component by path; the document holds its definition and offset.
            let path_of = index["occurrences"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|o| o["uuid"].as_str() == Some(name))
                .and_then(|o| o["path"].as_str())
                .ok_or_else(|| model("the selected component isn't in this assembly any more"))?
                .to_owned();
            let scope = crate::runtime::module_scope(path, text, files);
            let parsed = runmat_cad::syntax::parse_assembly_in(path, text, &scope);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            values = super::place::insert_form(&document, &path_of)?;
        }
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
        "motion:" => {
            let study = row("motion", "name")?;
            let track = study["track"]
                .as_str()
                .map_or_else(Vec::new, |t| vec![uuid_of(t)]);
            let (command, values) = motion_form(&study, name, Value::Array(track));
            return Ok(Form {
                command: command.into(),
                values,
            });
        }
        "position:" => {
            row("positions", "name")?;
            // Move to position is the usual reason to start the controller on a position.
            values.insert("name".into(), json!(name));
            values.insert("action".into(), json!("move"));
            values.insert("mates".into(), json!([]));
        }
        _ => unreachable!("every prefix has a reading"),
    }
    Ok(Form {
        command: (*command).into(),
        values,
    })
}

/// A motion study's form: an animation's driven mate, range, duration and profile (Animation), or a
/// dynamic study's duration, gravity and the spring, damper and load on its mate (Basic motion).
/// The mate field names the mate as its Outline row does (`mate:/<name>`); a new pick replaces it.
fn motion_form(study: &Value, name: &str, track: Value) -> (&'static str, Map<String, Value>) {
    let mut values = Map::new();
    values.insert("name".into(), json!(name));
    values.insert("duration".into(), study["duration"].clone());
    values.insert("track".into(), track);
    let mate = |m: &Value| {
        m.as_str()
            .map_or_else(|| json!([]), |m| json!([format!("mate:/{m}")]))
    };
    if study["kind"].as_str() == Some("dynamic") {
        let setup = &study["setup"];
        let distance = setup["quantity"].as_str() == Some("distance");
        let or_zero = |v: &Value| if v.is_null() { json!(0) } else { v.clone() };
        values.insert("gravity".into(), json!(gravity_choice(&setup["gravity"])));
        values.insert("mate".into(), mate(&setup["mate"]));
        values.insert(
            "quantity".into(),
            json!(if distance { "distance" } else { "angle" }),
        );
        let (k, c, load) = if distance {
            ("stiffness_linear", "damping_linear", "force")
        } else {
            ("stiffness", "damping", "torque")
        };
        values.insert(k.into(), or_zero(&setup["stiffness"]));
        values.insert(c.into(), or_zero(&setup["damping"]));
        values.insert(load.into(), or_zero(&setup["load"]));
        return ("motion.basic", values);
    }
    let drive = &study["drives"][0];
    let distance = drive["quantity"].as_str() == Some("length");
    let or_zero = |v: &Value| if v.is_null() { json!(0) } else { v.clone() };
    values.insert("mate".into(), mate(&drive["mate"]));
    values.insert(
        "quantity".into(),
        json!(if distance { "distance" } else { "angle" }),
    );
    let (from, to) = if distance {
        ("from_distance", "to_distance")
    } else {
        ("from_angle", "to_angle")
    };
    values.insert(from.into(), or_zero(&drive["from"]));
    values.insert(to.into(), or_zero(&drive["to"]));
    values.insert("profile".into(), study["profile"].clone());
    ("motion.animation", values)
}

/// The Gravity choice a direction vector (m/s²) matches; Earth's, along -Z, when it has none.
fn gravity_choice(g: &Value) -> &'static str {
    let at = |i: usize| g[i].as_f64().unwrap_or(0.0);
    let (x, y, z) = if g.is_array() {
        (at(0), at(1), at(2))
    } else {
        (0.0, 0.0, -9.80665)
    };
    let only = |a: f64, b: f64| a == 0.0 && b == 0.0;
    if x == 0.0 && only(y, z) {
        "none"
    } else if x < 0.0 && only(y, z) {
        "-x"
    } else if y < 0.0 && only(x, z) {
        "-y"
    } else if z > 0.0 && only(x, y) {
        "+z"
    } else {
        "-z"
    }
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

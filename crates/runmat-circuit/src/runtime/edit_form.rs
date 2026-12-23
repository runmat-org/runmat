//! Edit on an item: the command that changes it, with the values the item has now, so the form
//! reopens filled. Confirm sends the command with `replace` set to the item, and the command acts
//! on that item in place ([`EditRequest::reopened`]). One path for every item an Edit reaches:
//!
//! - A component: Place from pool (`library.place`) with its part record and designator.
//! - A net: Edit net with its name and class.
//! - A track, via or pour: Edit track, Edit via or Edit pour with what the layout writes.
//! - A design rule: Rules with the rule's form as the compiler reads it.
//! - A sheet symbol: Edit sheet symbol with its instance name, sheet and channels.
//! - The board outline: Outline, drawn, through its corners.

use super::edit::EditError;
use super::*;
use crate::ir::PartRef;
use crate::library::catalog::{PartPin, PartRecord};
use serde_json::{json, Map};

/// The command an Edit reopens and the values it reopens with.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EditForm {
    pub command: String,
    pub values: Map<String, Value>,
}

fn form(command: &str, values: Value) -> EditForm {
    EditForm {
        command: command.to_owned(),
        values: values.as_object().cloned().unwrap_or_default(),
    }
}

/// The form that reopens item `id` (an Outline id: `track:17`, `component:U4`) of the circuit
/// `path` belongs to; why not, when no command's form can show it.
pub fn edit_form(
    path: &str,
    text: &str,
    files: &Files,
    options: &CompileOptions,
    id: &str,
) -> Result<EditForm, EditError> {
    let (kind, key) = id
        .split_once(':')
        .ok_or_else(|| EditError::new(format!("`{id}` isn't an item Edit can reopen")))?;
    if matches!(
        kind,
        "component"
            | "analysis"
            | "probe"
            | "text"
            | "pad"
            | "entry"
            | "port"
            | "no-erc"
            | "power"
            | "directive"
            | "hand-wire"
            | "bus"
            | "harness"
            | "net-label"
    ) {
        let project = load(path, text, files, options).map_err(|diagnostics| EditError {
            message: format!(
                "the circuit has {} error(s), so Edit can't read the {kind}",
                diagnostics.len()
            ),
            diagnostics,
        })?;
        return match kind {
            "component" => component_form(&project, key),
            // A note reopens in Text with what it says; Confirm rewrites it in place.
            "pad" => test_point_form(&project, key),
            "text" => Ok(form(
                "schematic.text",
                json!({ "text": super::schematic_edit::part::note_text(&project, id)? }),
            )),
            // A port, a sheet symbol's entry or a No-ERC mark reopens its command.
            "entry" | "port" | "no-erc" | "power" | "directive" | "hand-wire" | "bus"
            | "harness" | "net-label" => {
                let (command, values) = super::schematic_edit::item_form(&project, id)?;
                Ok(form(command, values))
            }
            _ => simulation_form(&project, kind, key),
        };
    }
    let out = compile(path, text, files, options);
    let index = out.index.ok_or_else(|| EditError {
        message: format!(
            "the circuit has {} error(s), so Edit can't read the item",
            out.diagnostics.len()
        ),
        diagnostics: out.diagnostics,
    })?;
    let missing = || EditError::new(format!("the circuit has no `{id}`"));
    let board = || index.board.as_ref().ok_or_else(missing);
    let copper = |rows: &[crate::index::CopperRow]| {
        let n: u64 = key.parse().map_err(|_| missing())?;
        rows.iter().find(|r| r.id == n).cloned().ok_or_else(missing)
    };
    let mut values = Map::new();
    let command = match kind {
        "net" => {
            let net = index
                .nets
                .iter()
                .find(|n| n.name == key)
                .ok_or_else(missing)?;
            values.insert("name".into(), json!(net.name));
            if let Some(class) = &net.class {
                values.insert("class".into(), json!(class));
            }
            "circuit.edit-net"
        }
        "track" => {
            let track = copper(&board()?.tracks)?;
            if let Some(w) = track.values.get("width") {
                values.insert("width".into(), json!(w));
            }
            values.insert("layer".into(), json!(track.layer));
            "board.edit-track"
        }
        "via" => {
            let via = copper(&board()?.vias)?;
            for field in ["diameter", "drill"] {
                if let Some(v) = via.values.get(field) {
                    values.insert(field.into(), json!(v));
                }
            }
            "board.edit-via"
        }
        "zone" | "pour" => {
            let zone = copper(&board()?.zones)?;
            if let Some(net) = &zone.net {
                values.insert("net".into(), json!(net));
            }
            values.insert("layer".into(), json!(zone.layer));
            for field in ["clearance", "priority"] {
                if let Some(v) = zone.values.get(field) {
                    values.insert(field.into(), json!(v));
                }
            }
            if let Some(connect) = zone.text.get("connect") {
                values.insert("connect".into(), json!(connect));
            }
            "board.edit-zone"
        }
        "rule" => {
            let rule = board()?
                .rules
                .iter()
                .find(|r| r.id == key)
                .ok_or_else(missing)?;
            let written = rule.form.as_ref().ok_or_else(|| {
                EditError::new(format!(
                    "rule `{key}` isn't one Rules writes; edit it in the source"
                ))
            })?;
            for (k, v) in written {
                values.insert(k.clone(), json!(v));
            }
            let priority = written
                .get("priority")
                .and_then(|p| p.parse::<f64>().ok())
                .unwrap_or(1.0);
            values.insert("priority".into(), json!(priority));
            "board.rules"
        }
        "sheet" => {
            sheet_symbol_values(&index.hierarchy, key, &mut values).ok_or_else(|| {
                EditError::new(format!("`{id}` isn't a sheet symbol Edit can reopen"))
            })?;
            "schematic.edit-sheet-symbol"
        }
        "room" => {
            let room = board()?
                .rooms
                .iter()
                .find(|r| r.name == key)
                .ok_or_else(missing)?;
            let components: Vec<Value> = room
                .members
                .iter()
                .map(|m| json!(format!("component:{m}")))
                .collect();
            let corners = match room.outline.as_slice() {
                [first, .., last] if first == last => &room.outline[..room.outline.len() - 1],
                all => all,
            };
            let points: Vec<Value> = corners
                .iter()
                .map(|[x, y]| json!(crate::drawn::point_id(*x, *y)))
                .collect();
            values.insert("name".into(), json!(room.name));
            values.insert("components".into(), Value::Array(components));
            values.insert("points".into(), Value::Array(points));
            "board.room"
        }
        "keepout" => {
            let n: u64 = key.parse().map_err(|_| missing())?;
            let keepout = board()?
                .keepouts
                .iter()
                .find(|k| k.id == n)
                .ok_or_else(missing)?;
            let corners = match keepout.outline.as_slice() {
                [first, .., last] if first == last => &keepout.outline[..keepout.outline.len() - 1],
                all => all,
            };
            let points: Vec<Value> = corners
                .iter()
                .map(|[x, y]| json!(crate::drawn::point_id(*x, *y)))
                .collect();
            values.insert("name".into(), json!(keepout.name));
            values.insert("points".into(), Value::Array(points));
            if let Some(layer) = keepout.layers.first() {
                values.insert("layer".into(), json!(layer));
            }
            for kind in ["tracks", "vias", "pads", "pours", "components"] {
                values.insert(
                    kind.into(),
                    json!(keepout.forbids.iter().any(|f| f == kind)),
                );
            }
            "board.keepout"
        }
        "dimension" => {
            let n: u64 = key.parse().map_err(|_| missing())?;
            let dimension = board()?
                .dimensions
                .iter()
                .find(|d| d.id == n)
                .ok_or_else(missing)?;
            let points: Vec<Value> = [dimension.a, dimension.b]
                .iter()
                .map(|[x, y]| json!(crate::drawn::point_id(*x, *y)))
                .collect();
            values.insert("points".into(), Value::Array(points));
            values.insert("layer".into(), json!(dimension.layer));
            "board.dimension"
        }
        _ if crate::item_ref::FLEX_WORDS.contains(&kind) => {
            let flex = board()?.flex.as_ref().ok_or_else(missing)?;
            super::flex_edit::form(flex, kind, key, &mut values).ok_or_else(missing)?
        }
        "board" if key == "outline" => {
            let outline = &board()?.outline;
            let outer = outline
                .polygons
                .first()
                .ok_or_else(|| EditError::new("the board has no outline yet"))?;
            let points: Vec<Value> = outer
                .iter()
                .map(|[x, y]| json!(crate::drawn::point_id(*x, *y)))
                .collect();
            values.insert("source".into(), json!("draw"));
            values.insert("points".into(), Value::Array(points));
            "board.outline"
        }
        _ => {
            return Err(EditError::new(format!(
                "`{id}` isn't an item Edit can reopen"
            )))
        }
    };
    Ok(form(command, Value::Object(values)))
}

/// A test point (its pad's row, `pad:TP1.1`) reopens in Test points with its net, side and pad
/// diameter; a component's pad reopens nothing (its component's row does).
fn test_point_form(project: &Project, pad: &str) -> Result<EditForm, EditError> {
    let reference = pad.rsplit_once('.').map_or(pad, |(r, _)| r);
    let board = project
        .layout
        .as_ref()
        .and_then(|l| l.parsed.board.as_ref())
        .ok_or_else(|| EditError::new("the circuit has no board"))?;
    let f = board
        .footprint_by_ref(reference)
        .filter(|f| f.properties.get("board_only").is_some_and(|v| v == "true"))
        .ok_or_else(|| {
            EditError::new(format!(
                "pad `{pad}` belongs to a component; Edit the component instead"
            ))
        })?;
    let net = f
        .pad_nets
        .values()
        .next()
        .map(|n| board.net_name(*n).to_owned())
        .ok_or_else(|| EditError::new(format!("test point `{reference}` is on no net")))?;
    let mut values = Map::new();
    values.insert("nets".into(), json!([format!("net:{net}")]));
    values.insert(
        "side".into(),
        json!(if f.side == crate::layout::Side::Top {
            "top"
        } else {
            "bottom"
        }),
    );
    if let Some(crate::library::PadShape::Circle { d }) = f.package.pads.first().map(|p| &p.shape) {
        values.insert("diameter".into(), json!(crate::geom::to_mm(*d)));
    }
    Ok(form("board.test-points", Value::Object(values)))
}

/// A sheet symbol's instance name, sheet and channels (`/ch[1]` is channel 2 of `ch`).
fn sheet_symbol_values(
    hierarchy: &[crate::index::SheetRow],
    key: &str,
    values: &mut Map<String, Value>,
) -> Option<()> {
    let path = match key.rsplit_once('#') {
        Some((p, n)) if n.chars().all(|c| c.is_ascii_digit()) => p,
        _ => key,
    };
    let base = match path.rsplit_once('[') {
        Some((b, n))
            if n.ends_with(']') && n[..n.len() - 1].chars().all(|c| c.is_ascii_digit()) =>
        {
            b
        }
        _ => path,
    };
    let row = hierarchy.iter().find(|s| s.path == path)?;
    if base.is_empty() || base == "/" {
        return None;
    }
    let channels = hierarchy
        .iter()
        .filter(|s| {
            s.path == base
                || s.path.strip_prefix(base).is_some_and(|rest| {
                    rest.len() > 2
                        && rest.starts_with('[')
                        && rest.ends_with(']')
                        && rest[1..rest.len() - 1].chars().all(|c| c.is_ascii_digit())
                })
        })
        .count()
        .max(1);
    let name = base.rsplit('/').next().unwrap_or(base);
    values.insert("name".into(), json!(name));
    values.insert("sheet".into(), json!(row.sheet));
    values.insert("channels".into(), json!(channels));
    Some(())
}

/// A placed component: its part record and designator as Place from pool takes them.
fn component_form(project: &Project, designator: &str) -> Result<EditForm, EditError> {
    let (sheet, local) = super::set_property::own_component(project, designator)?;
    let component = project.own.sheets[&sheet]
        .components
        .iter()
        .find(|c| c.name == local)
        .expect("found by own_component");
    let PartRef::Part(mpn) = &component.part else {
        return Err(EditError::new(format!(
            "{designator} names a symbol and package, not an orderable part; set them in Properties"
        )));
    };
    let record = part_record(project, mpn).ok_or_else(|| {
        EditError::new(format!(
            "no part `{mpn}` in the file or the library; search the library for it"
        ))
    })?;
    let part = serde_json::to_value(&record).map_err(|e| EditError::new(e.to_string()))?;
    Ok(form(
        "library.place",
        json!({ "part": part, "designator": local }),
    ))
}

/// The record of part `mpn`: the file's own declaration, else the pool's part as a record.
pub(super) fn part_record(project: &Project, mpn: &str) -> Option<PartRecord> {
    if let Some(record) = project.own.parts.get(mpn) {
        return Some(record.clone());
    }
    let part = project.pool.part(mpn)?;
    let entity = project.pool.entities.get(&part.entity)?;
    let gates = entity.gates.len();
    let pins = project
        .pool
        .pins(entity, Some(part))
        .into_iter()
        .map(|p| PartPin {
            name: if gates > 1 {
                format!("{}.{}", p.gate, p.pin)
            } else {
                p.pin.clone()
            },
            pads: p.pads.clone(),
            kind: p.kind.name().to_owned(),
        })
        .collect();
    Some(PartRecord {
        mpn: part.mpn.clone(),
        manufacturer: part.manufacturer.clone(),
        description: part.description.clone(),
        prefix: entity.prefix.clone(),
        package: project
            .pool
            .packages
            .get(&part.package)
            .map(|p| p.name.clone())
            .unwrap_or_default(),
        pins,
        datasheet: part.datasheet.clone(),
        ..PartRecord::default()
    })
}

/// An analysis (`analysis:bench/step`) reopens the command of its kind with its settings; a
/// probe (`probe:bench/OUT`, `probe:bench/R1.2`) reopens Probe on its net or pin.
fn simulation_form(project: &Project, kind: &str, key: &str) -> Result<EditForm, EditError> {
    use crate::simulation::{SimAnalysis, SimProbe};
    let missing = || EditError::new(format!("the circuit has no `{kind}:{key}`"));
    let (sim, name) = key.split_once('/').ok_or_else(missing)?;
    let def = project.own.simulations.get(sim).ok_or_else(missing)?;
    let mut values = Map::new();
    values.insert("simulation".into(), json!(sim));
    if kind == "probe" {
        let probe = def
            .probes
            .iter()
            .find(|p| p.name() == name)
            .ok_or_else(missing)?;
        let at = match probe {
            SimProbe::Net(n) => format!("net:{n}"),
            SimProbe::Pin { component, pin } => format!("pin:{component}.{pin}"),
        };
        values.insert("at".into(), json!([at]));
        return Ok(form("simulate.probe", Value::Object(values)));
    }
    let analysis = def.analyses.get(name).ok_or_else(missing)?;
    values.insert("name".into(), json!(name));
    let command = match analysis {
        SimAnalysis::Op => "simulate.op-point",
        SimAnalysis::Dc {
            source,
            from,
            to,
            step,
        } => {
            values.insert("source".into(), json!(source));
            values.insert("start".into(), json!(from));
            values.insert("stop".into(), json!(to));
            values.insert("step".into(), json!(step));
            "simulate.dc-sweep"
        }
        SimAnalysis::Ac { from, to, points } => {
            values.insert("start".into(), json!(from));
            values.insert("stop".into(), json!(to));
            values.insert("points".into(), json!(points));
            "simulate.ac"
        }
        SimAnalysis::Tran {
            stop,
            step,
            max_step,
        } => {
            values.insert("stop".into(), json!(stop));
            values.insert("step".into(), json!(step));
            if let Some(m) = max_step {
                values.insert("max_step".into(), json!(m));
            }
            "simulate.transient"
        }
        SimAnalysis::MonteCarlo {
            of,
            runs,
            seed,
            uniform,
        } => {
            values.insert("kind".into(), json!("monte_carlo"));
            values.insert("of".into(), json!(of));
            values.insert("runs".into(), json!(runs));
            values.insert("seed".into(), json!(seed));
            if *uniform {
                values.insert("distribution".into(), json!("uniform"));
            }
            "simulate.monte-carlo"
        }
        SimAnalysis::Noise {
            output,
            input,
            from,
            to,
            points,
            ..
        } => {
            values.insert("output".into(), json!(output));
            values.insert("input".into(), json!(input));
            values.insert("start".into(), json!(from));
            values.insert("stop".into(), json!(to));
            values.insert("points".into(), json!(points));
            "simulate.noise"
        }
        SimAnalysis::Temperature { of, values: temps } => {
            values.insert("of".into(), json!(of));
            let list: Vec<String> = temps.iter().map(|t| format!("{t}")).collect();
            values.insert("values".into(), json!(list.join(", ")));
            "simulate.temperature"
        }
    };
    Ok(form(command, Value::Object(values)))
}

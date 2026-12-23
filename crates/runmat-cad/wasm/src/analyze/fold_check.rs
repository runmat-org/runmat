//! `board.fold-check` and `assembly.fold-check`: contact while a flex board folds from flat to a
//! pose, with itself and with the rest of the assembly ([`crate::fold_sweep`]).
//!
//! - `values.pose`: the fold state, or `folded` for every bend at its full angle. Empty: the
//!   pose the assembly places the board in, else `folded`.
//! - `values.clearance`: the least gap wanted, mm; closer pairs are listed too.
//! - `values.component` (assembly): the board (`occurrence:<uuid>`), or the selected one; the
//!   only flex board when there is one.
//!
//! The bends turn as prescribed arcs in the layout's folding order. Nothing here solves for how
//! the flex would deform.

use super::{mm, Analysis, Row};
use crate::evaluate::PlacedBody;
use crate::fold_sweep::{sweep, Body, Sweep};
use crate::runtime::{resolve_assembly_in, Files};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::regen::kernel::Transform;
use runmat_circuit::board3d::FoldMotion;
use runmat_circuit::flex::FlexModel;
use serde_json::{json, Map, Value};

pub fn board(
    path: &str,
    text: &str,
    files: &Files,
    values: &Map<String, Value>,
) -> Result<Analysis, String> {
    let mut files = files.clone();
    files.insert(path.to_owned(), text.to_owned());
    check(path, &files, "", Transform::IDENTITY, &[], values)
}

pub fn assembly(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    values: &Map<String, Value>,
    selection: &[String],
) -> Result<Analysis, String> {
    let resolution = resolve_assembly_in(path, text, files, configuration)
        .map_err(|d| d.first().map(|d| d.message.clone()).unwrap_or_default())?;
    let tree = &resolution.resolved;
    let picked = values
        .get("component")
        .and_then(|v| match v {
            Value::Array(a) => a.first().and_then(Value::as_str),
            other => other.as_str(),
        })
        .into_iter()
        .chain(selection.iter().map(String::as_str))
        .find_map(|id| id.strip_prefix("occurrence:"));
    let boards: Vec<u32> = (0..tree.nodes.len() as u32)
        .filter(|&n| {
            let node = tree.node(n);
            node.definition.kind == DefinitionKind::Circuit
                && !crate::board_pose::poses(&node.source_key(), files).is_empty()
        })
        .collect();
    let at = match picked {
        Some(uuid) => *boards
            .iter()
            .find(|&&n| tree.node(n).uuid.to_string() == uuid)
            .ok_or("the picked component isn't a board that folds")?,
        None => match boards.as_slice() {
            [one] => *one,
            [] => return Err("the assembly has no board that folds".into()),
            _ => return Err("pick the board to fold".into()),
        },
    };
    let node = tree.node(at);
    let name = tree.path(at);
    let (others, problems) = crate::evaluate::placed_bodies(&resolution, files, &name);
    let placed = crate::board_pose::pose_of(&node.configuration).to_owned();
    let mut out = check(
        &node.source_key(),
        files,
        &placed,
        node.world,
        &others,
        values,
    )?;
    out.settings.insert(0, format!("Board: {name}"));
    let board = format!("occurrence:{}", node.uuid);
    // In the assembly the board is one component: what is on it selects the whole of it.
    let whole = |items: &mut Vec<String>| {
        for item in items.iter_mut().filter(|i| !i.starts_with("occurrence:")) {
            item.clone_from(&board);
        }
        items.dedup();
    };
    out.rows.iter_mut().for_each(|r| whole(&mut r.items));
    for list in ["contacts", "near"] {
        for found in out.data["fold"][list].as_array_mut().into_iter().flatten() {
            let mut items = serde_json::from_value(found["items"].take()).unwrap_or_default();
            whole(&mut items);
            found["items"] = json!(items);
        }
    }
    out.data["fold"]["component"] = json!(board);
    out.problems.extend(problems);
    Ok(out)
}

fn check(
    file: &str,
    files: &Files,
    placed: &str,
    world: Transform,
    others: &[PlacedBody],
    values: &Map<String, Value>,
) -> Result<Analysis, String> {
    let asked = values.get("pose").and_then(Value::as_str).unwrap_or("");
    let pose = [asked.trim(), placed]
        .into_iter()
        .find(|p| !p.is_empty())
        .unwrap_or("folded");
    let clearance = values
        .get("clearance")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .max(0.0);
    let session = crate::board::compiled_board(file, files)?;
    let board = session.compiled_board().ok_or("no board")?;
    if board.flex.bends.is_empty() {
        return Err("the board has no bends; add one with Bend first".into());
    }
    let flex = FlexModel::of(board);
    let motion = FoldMotion::of(board, &flex, pose)?;
    let found = sweep(&motion, world, others, clearance * 1e-3)?;
    Ok(report(&motion, pose, clearance, &found))
}

/// `step 2 (level at 41°)`: a moment as the folding order names it.
fn moment(motion: &FoldMotion, at: f64) -> String {
    let last = motion.turns.len().saturating_sub(1);
    // The end of a step belongs to it, not to the start of the next.
    let step = (at.ceil() as usize).saturating_sub(1).min(last);
    let part = at - step as f64;
    let bends: Vec<String> = motion.turns.get(step).map_or_else(Vec::new, |t| {
        t.bends
            .iter()
            .map(|(n, a)| format!("{n} at {:.0}°", a.abs() * part))
            .collect()
    });
    format!("step {} ({})", step + 1, bends.join(", "))
}

fn report(motion: &FoldMotion, pose: &str, clearance: f64, found: &Sweep) -> Analysis {
    let items = |a: &Body, b: &Body| vec![a.item.clone(), b.item.clone()];
    let end = motion.turns.len() as f64;
    let mut rows: Vec<Row> = found
        .contacts
        .iter()
        .map(|c| Row {
            cells: vec![
                c.a.label.clone(),
                c.b.label.clone(),
                moment(motion, c.from),
                if c.to >= end {
                    "still touching at the end".into()
                } else {
                    moment(motion, c.to)
                },
                format!("overlap {:.3} mm³", c.volume * 1e9),
            ],
            items: items(&c.a, &c.b),
            severity: Some("error"),
            legend: None,
            reference: None,
        })
        .collect();
    rows.extend(found.near.iter().map(|n| Row {
        cells: vec![
            n.a.label.clone(),
            n.b.label.clone(),
            moment(motion, n.at),
            String::new(),
            format!("gap {} mm", mm(n.distance)),
        ],
        items: items(&n.a, &n.b),
        severity: Some("warning"),
        legend: None,
        reference: None,
    }));
    let summary = match (found.contacts.first(), &found.closest) {
        (Some(c), _) => format!(
            "First contact at {}: {} meets {}",
            moment(motion, c.from),
            c.a.label,
            c.b.label
        ),
        (None, Some(c)) => format!(
            "No contact from flat to {pose}. Closest: {} mm at {}, {} and {}",
            mm(c.distance),
            moment(motion, c.at),
            c.a.label,
            c.b.label
        ),
        (None, None) => format!("No contact from flat to {pose}"),
    };
    let mut problems = found.problems.clone();
    problems.extend(found.before.iter().map(|(a, b)| {
        format!(
            "{} and {} already overlap before folding, so their contact isn't listed",
            a.label, b.label
        )
    }));
    Analysis {
        title: "Folding check".into(),
        summary,
        columns: ["Part", "With", "From", "To", "Amount"]
            .map(String::from)
            .to_vec(),
        rows,
        problems,
        data: json!({
            "fold": {
                "pose": pose,
                "steps": motion.turns.iter().map(|t| t.bends.iter().map(|(n, a)| json!({ "bend": n, "angle": a })).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "contacts": found.contacts.iter().map(|c| json!({ "a": c.a.label, "b": c.b.label, "items": items(&c.a, &c.b), "from": c.from, "to": c.to, "volume": c.volume })).collect::<Vec<_>>(),
                "near": found.near.iter().map(|n| json!({ "a": n.a.label, "b": n.b.label, "items": items(&n.a, &n.b), "at": n.at, "distance": n.distance })).collect::<Vec<_>>(),
                "closest": found.closest.as_ref().map(|c| json!({ "a": c.a.label, "b": c.b.label, "at": c.at, "distance": c.distance })),
                "moments": found.moments,
            }
        }),
        settings: vec![
            format!("Pose: {pose}"),
            match clearance > 0.0 {
                true => format!("Clearance: {} mm", mm(clearance * 1e-3)),
                false => "Clearance: none".into(),
            },
            "Motion: prescribed arcs".into(),
            format!("{} moments", found.moments),
        ],
        ..Default::default()
    }
}

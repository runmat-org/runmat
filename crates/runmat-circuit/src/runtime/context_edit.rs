//! The right-click commands on a circuit's components and nets, in the schematic and on the
//! board alike:
//!
//! - `circuit.edit-value` (`values.value`): the component's value, written in its `component`
//!   statement; the same handler as Properties' Value field ([`super::set_property`]).
//! - `circuit.rename-net` (`values.name`): the declared net and every connection that names it,
//!   keeping the old name for Update board; the same handler as Properties' Name field.
//! - `circuit.delete`: the selected items.
//!   - A component goes from its sheet in the `.circuit`, with its pins in `connect` and
//!     no-ERC statements (a `connect` left with one end goes too), and its footprint from the
//!     board, so the schematic and the board agree at once. Update board does the rest of the
//!     board's clean-up (copper left on a net that no longer exists). A component on a sheet
//!     that repeats is one statement drawn in each channel, so every channel's copy goes.
//!   - The board outline (`board:outline`) goes from the `.circuit.layout`.
//!   - Tracks, vias, pours, keepouts, rooms and design rules go from the `.circuit.layout`.

use super::edit::{failure, EditError, EditOutput, EditRequest};
use super::set_property::{circuit_change, own_component};
use super::*;
use crate::ir::Endpoint;
use crate::syntax::board_edit::{self, BoardEdit};

pub(super) const COMMANDS: &[&str] =
    &["circuit.edit-value", "circuit.rename-net", "circuit.delete"];

pub(super) fn run(project: &Project, request: &EditRequest) -> Result<EditOutput, EditError> {
    match request.command.as_str() {
        "circuit.edit-value" => as_property(project, request, "component", "value", "Value"),
        "circuit.rename-net" => as_property(project, request, "net", "name", "Name"),
        _ => delete(project, request),
    }
}

/// Runs the command as Properties' `field` on the one selected item of `kind`.
fn as_property(
    project: &Project,
    request: &EditRequest,
    kind: &str,
    field: &str,
    label: &str,
) -> Result<EditOutput, EditError> {
    let noun = if kind == "net" { "net" } else { "component" };
    let [id] = request.selection.as_slice() else {
        return Err(EditError::new(format!("select one {noun}")));
    };
    if !id.starts_with(&format!("{kind}:")) {
        return Err(EditError::new(format!("select one {noun}")));
    }
    let value = request
        .values
        .get(field)
        .filter(|v| v.as_str().is_none_or(|s| !s.trim().is_empty()))
        .cloned()
        .ok_or_else(|| EditError::new(format!("{label} can't be empty")))?;
    let property = EditRequest {
        replace: None,
        command: "circuit.set-property".into(),
        values: [(field.to_owned(), value)].into_iter().collect(),
        selection: request.selection.clone(),
        options: request.options.clone(),
    };
    super::set_property::run(project, &property)
}

/// Edit net (Name, Net class), Edit track (Width, Layer), Edit via (Diameter, Drill) and Edit
/// pour (Net, Layer, Clearance, Pad connection, Priority) from a row's Outline menu: each
/// field the form fills, set as Properties sets it, one after another on the files the step
/// before wrote. An empty field keeps what the item has. A rename carries the selection to the
/// net's new name for the steps after it.
pub(super) fn edit_properties(
    path: &str,
    text: &str,
    files: &Files,
    request: &EditRequest,
) -> Result<EditOutput, EditError> {
    // A via's drill stays smaller than its diameter after each step: a larger via sets the
    // diameter first, a smaller one the drill.
    if request.command == "board.edit-via" {
        return set_fields(path, text, files, request, "via", &["diameter", "drill"])
            .or_else(|_| set_fields(path, text, files, request, "via", &["drill", "diameter"]));
    }
    let (kind, fields): (&str, &[&str]) = match request.command.as_str() {
        "circuit.edit-net" => ("net", &["class", "name"]),
        "board.edit-zone" => (
            "zone",
            &["net", "layer", "clearance", "connect", "priority"],
        ),
        _ => ("track", &["width", "layer"]),
    };
    set_fields(path, text, files, request, kind, fields)
}

/// Sets `fields` from the request's values on its one selected item of `kind`, in turn.
fn set_fields(
    path: &str,
    text: &str,
    files: &Files,
    request: &EditRequest,
    kind: &str,
    fields: &[&str],
) -> Result<EditOutput, EditError> {
    let noun = if kind == "zone" { "pour" } else { kind };
    let [id] = request.selection.as_slice() else {
        return Err(EditError::new(format!("select one {noun}")));
    };
    if !id.starts_with(&format!("{kind}:")) {
        return Err(EditError::new(format!("select one {noun}")));
    }
    let mut now = files.clone();
    now.insert(path.to_owned(), text.to_owned());
    let mut selection = request.selection.clone();
    let mut summaries = Vec::new();
    let mut changed = std::collections::BTreeSet::new();
    for field in fields {
        let Some(value) = request
            .values
            .get(*field)
            .filter(|v| !v.is_null() && v.as_str().is_none_or(|s| !s.trim().is_empty()))
        else {
            continue;
        };
        let step = EditRequest {
            replace: None,
            command: "circuit.set-property".into(),
            values: [((*field).to_owned(), value.clone())].into_iter().collect(),
            selection: selection.clone(),
            options: request.options.clone(),
        };
        let out = super::edit::edit(path, &now[path], &now, &step)?;
        if out.files.is_empty() {
            continue;
        }
        for change in out.files {
            changed.insert(change.path.clone());
            now.insert(change.path, change.text);
        }
        summaries.push(out.summary);
        if *field == "name" {
            if let Some(name) = value.as_str() {
                selection = vec![format!("net:{}", name.trim())];
            }
        }
    }
    let label = &id[kind.len() + 1..];
    // Each changed file as one replacement of its old text: the steps' own edits are each
    // relative to the text the step before wrote.
    let files: Vec<FileChange> = changed
        .into_iter()
        .map(|p| {
            let old = if p == path {
                text
            } else {
                files.get(&p).map(String::as_str).unwrap_or("")
            };
            FileChange {
                edits: vec![Utf16Edit {
                    start: 0,
                    end: utf16_offset(old, old.len()),
                    text: now[&p].clone(),
                }],
                text: now[&p].clone(),
                path: p,
                reprinted: false,
            }
        })
        .collect();
    let summary = if summaries.is_empty() {
        format!("{label} unchanged")
    } else {
        summaries.join("; ")
    };
    Ok(EditOutput {
        files,
        summary,
        report: None,
    })
}

fn delete(project: &Project, request: &EditRequest) -> Result<EditOutput, EditError> {
    if request.selection.is_empty() {
        return Err(EditError::new("select the items to delete"));
    }
    let mut components = Vec::new();
    let mut instances = Vec::new();
    let mut board_items = Vec::new();
    let mut rooms = Vec::new();
    let mut rules = Vec::new();
    let mut outline = false;
    // Test points (board-only footprints) by their pad's row (`pad:TP1.1`).
    let mut test_points = Vec::new();
    // A simulation's analyses and probes are lines of the circuit's simulation section.
    let simulated = |id: &String| id.starts_with("analysis:") || id.starts_with("probe:");
    if request.selection.iter().any(simulated) {
        if !request.selection.iter().all(simulated) {
            return Err(EditError::new(
                "delete a simulation's analyses and probes on their own",
            ));
        }
        return super::sim_edit::delete(project, &request.selection);
    }
    for id in &request.selection {
        let (kind, key) = id.split_once(':').unwrap_or(("", id.as_str()));
        match kind {
            "component" => components.push(key.to_owned()),
            "sheet" => instances.push(id.clone()),
            "track" | "via" | "zone" | "pour" | "keepout" | "dimension" => {
                board_items.push(id.clone())
            }
            k if crate::item_ref::FLEX_WORDS.contains(&k) => board_items.push(id.clone()),
            "room" => rooms.push(key.to_owned()),
            "rule" => rules.push(key.to_owned()),
            "pad" => test_points.push(key.rsplit_once('.').map_or(key, |(r, _)| r).to_owned()),
            "board" if key == "outline" => outline = true,
            _ => {
                return Err(EditError::new(format!(
                    "`{id}` can't be deleted here; select components, sheet symbols, notes, test points, tracks, vias, pours, keepouts, dimensions, rooms, rules, the board outline, a flex board's stackups, regions, bends, folding, coverlay, stiffeners and tape, or a simulation's analyses and probes"
                )))
            }
        }
    }
    // A component on a sheet that repeats (channels) is one statement drawn once per channel:
    // deleting it deletes every channel's copy, here and on the board.
    let mut drawn: Vec<String> = Vec::new();
    for designator in &components {
        for copy in channel_copies(project, designator)? {
            if !drawn.contains(&copy) {
                drawn.push(copy);
            }
        }
    }
    let components = drawn;
    let mut files = Vec::new();
    let mut said = Vec::new();
    if !components.is_empty() || !instances.is_empty() {
        let (change, names) = delete_components(project, &components, &instances)?;
        files.extend(change.files);
        said.push(names);
    }
    // The board: the components' footprints, and the board items.
    let footprints: Vec<String> = match &project.layout {
        Some(layout) => {
            let board = layout.parsed.board.as_ref().expect("read");
            components
                .iter()
                .filter(|c| board.footprint_by_ref(c).is_some())
                .cloned()
                .collect()
        }
        None => Vec::new(),
    };
    if !test_points.is_empty() {
        let layout = project.layout_or_err()?;
        let board = layout.parsed.board.as_ref().expect("read");
        for reference in &test_points {
            let board_only = board
                .footprint_by_ref(reference)
                .is_some_and(|f| f.properties.get("board_only").is_some_and(|v| v == "true"));
            if !board_only {
                return Err(EditError::new(format!(
                    "a pad goes with its component; delete {reference} instead"
                )));
            }
        }
        said.push(format!("test point {}", test_points.join(", ")));
    }
    let footprints: Vec<String> = footprints.into_iter().chain(test_points).collect();
    if !footprints.is_empty()
        || !board_items.is_empty()
        || !rooms.is_empty()
        || !rules.is_empty()
        || outline
    {
        let layout = project.layout_or_err()?;
        let board = layout.parsed.board.as_ref().expect("read");
        let mut items = footprints;
        for id in &board_items {
            items.push(super::edit::site_of(board, &layout.parsed.sites, id)?);
        }
        let sites = &layout.parsed.sites;
        let (change, ()) = board_edit::edit_parsed(&layout.path, &layout.text, &layout.parsed, |b| {
            if outline {
                if b.outline.outer.is_empty() {
                    return Err("the board has no outline".into());
                }
                b.outline = Default::default();
            }
            for room in &rooms {
                let before = b.rooms.len();
                b.rooms.retain(|r| &r.name != room);
                if b.rooms.len() == before {
                    return Err(format!("the board has no room `{room}`"));
                }
            }
            for rule in &rules {
                if rule == "limits" {
                    return Err("the board's limits are its fabrication minimums; set them with Board house".into());
                }
                let before = b.rules.len();
                b.rules.retain(|r| &r.id != rule);
                if b.rules.len() == before {
                    return Err(format!("the board has no rule `{rule}`"));
                }
            }
            if !items.is_empty() {
                board_edit::apply_board_edit(b, sites, &BoardEdit::Delete { items: items.clone() })?;
            }
            Ok(())
        })
        .map_err(failure)?;
        if !board_items.is_empty() {
            said.push(plural(board_items.len(), "board item", "board items"));
        }
        if !rooms.is_empty() {
            said.push(format!("room {}", rooms.join(", ")));
        }
        if outline {
            said.push("the board outline".to_owned());
        }
        if !rules.is_empty() {
            said.push(format!("rule {}", rules.join(", ")));
        }
        files.push(file_change(&layout.path, &layout.text, change));
    }
    Ok(EditOutput {
        report: None,
        summary: format!("Deleted {}", said.join(" and ")),
        files,
    })
}

fn plural(n: usize, one: &str, many: &str) -> String {
    if n == 1 {
        format!("1 {one}")
    } else {
        format!("{n} {many}")
    }
}

/// The `.circuit` without `designators`: their statements, their pins in the sheet's `connect`
/// and no-ERC statements. A component drawn in a repeated sheet goes from every channel, so it
/// is refused unless every channel's copy is selected. Each sheet symbol in `instances`
/// (`sheet:/pwr`; a channel's id names its whole symbol) goes from its parent sheet with the
/// connections to its entries; the sheet it shows stays in the file.
fn delete_components(
    project: &Project,
    designators: &[String],
    instances: &[String],
) -> Result<(EditOutput, String), EditError> {
    let mut own = project.own.clone();
    let mut said: Vec<String> = designators.to_vec();
    for id in instances {
        let path = super::schematic_edit::page_instance(id);
        let parent = path
            .parent()
            .filter(|_| path != crate::ids::NamePath::root())
            .ok_or_else(|| EditError::new("the root sheet has no sheet symbol to delete"))?;
        let sheet = super::schematic_edit::sheet_def_of(project, &parent)?;
        let leaf = path.leaf();
        let name = leaf.split('[').next().unwrap_or(leaf).to_owned();
        let def = own.sheets.get_mut(&sheet).ok_or_else(|| {
            EditError::new(format!(
                "sheet `{sheet}` comes from another file; open that file to edit it"
            ))
        })?;
        if !def.instances.iter().any(|i| i.name == name) {
            // Another channel of a symbol already removed.
            if said.contains(&name) {
                continue;
            }
            return Err(EditError::new(format!(
                "sheet `{sheet}` has no sheet symbol `{name}`"
            )));
        }
        def.instances.retain(|i| i.name != name);
        let ours = |e: &Endpoint| matches!(e, Endpoint::InstancePort { instance, .. } if *instance == name);
        for connection in &mut def.connections {
            connection.ends.retain(|e| !ours(e));
        }
        def.connections.retain(|c| c.ends.len() >= 2);
        said.push(name);
    }
    for designator in designators {
        let (sheet, local) = own_component(project, designator)?;
        let def = own.sheets.get_mut(&sheet).expect("found by own_component");
        if !def.components.iter().any(|c| c.name == local) {
            // Another channel's copy of a component already removed.
            continue;
        }
        def.components.retain(|c| c.name != local);
        let ours =
            |e: &Endpoint| matches!(e, Endpoint::Pin { component, .. } if *component == local);
        for connection in &mut def.connections {
            connection.ends.retain(|e| !ours(e));
        }
        def.connections.retain(|c| c.ends.len() >= 2);
        def.no_erc.retain(|e| !ours(e));
    }
    let names = said.join(", ");
    let change = circuit_change(project, &own, format!("Deleted {names}"))?;
    Ok((change, names))
}

/// The designators the component `designator` is drawn as: itself, and its copy in each other
/// channel of a sheet that repeats.
fn channel_copies(project: &Project, designator: &str) -> Result<Vec<String>, EditError> {
    let (sheet, local) = own_component(project, designator)?;
    let mut drawn = vec![designator.to_owned()];
    for c in &project.netlist.components {
        let parent = c.path.parent().unwrap_or_else(crate::ids::NamePath::root);
        if c.path.leaf() == local.as_str()
            && !drawn.contains(&c.designator)
            && super::schematic_edit::sheet_def_of(project, &parent).is_ok_and(|s| s == sheet)
        {
            drawn.push(c.designator.clone());
        }
    }
    Ok(drawn)
}

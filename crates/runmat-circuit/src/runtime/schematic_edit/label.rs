//! Net labels: a name a sheet writes in its `connect` statements (`connect [net.SENSE, R1."1"]`)
//! names the net those statements join. The Outline lists a labelled net's label on a row of its
//! own under the net (`net-label:<net>`). Delete takes the name off the sheet, and the net falls
//! back to the name its pins give it. Edit reopens Net label with the name and the net; Confirm
//! renames the label, or moves it when another pin or wire is picked.

use super::super::edit::EditError;
use super::wire::{attach, describe, name_net, place};
use super::{Editor, Project};
use crate::ids::NamePath;
use crate::ir::Endpoint;

/// The net a label row names (`net-label:/ch[0]/FBK` is the label of net `/ch[0]/FBK`).
pub(super) fn label_row(id: &str) -> Option<&str> {
    id.strip_prefix("net-label:").filter(|n| !n.is_empty())
}

/// The net `net` (by its full name), the sheet whose statements write its label, and the label.
fn label_of(project: &Project, net: &str) -> Result<(usize, String, String), EditError> {
    let index = project
        .netlist
        .nets
        .iter()
        .position(|n| n.name == net)
        .ok_or_else(|| EditError::new(format!("the design has no net `{net}`")))?;
    let n = &project.netlist.nets[index];
    let instance = n.path.parent().unwrap_or_else(NamePath::root);
    let sheet = super::sheet_def_of(project, &instance)?;
    let name = n.path.leaf().to_owned();
    let label = Endpoint::Net(name.clone());
    let written = project
        .design
        .sheets
        .get(&sheet)
        .is_some_and(|s| s.connections.iter().any(|c| c.ends.contains(&label)));
    if !written {
        return Err(EditError::new(format!("{net} has no net label")));
    }
    Ok((index, sheet, name))
}

/// Takes label `name` off every `connect` statement of `sheet` (a statement left with one end
/// goes), with the sheet's `net name` statement when it says nothing but the name. A net whose
/// statement sets a class or parameters keeps its label: those are Directives rows to delete
/// first.
fn remove_label(e: &mut Editor, sheet: &str, name: &str) -> Result<(), EditError> {
    let def = e.own_sheet(sheet)?;
    let label = Endpoint::Net(name.to_owned());
    if let Some(decl) = def.nets.iter().find(|d| d.name == name && !d.global) {
        if decl.class.is_some() || !decl.params.is_empty() {
            return Err(EditError::new(format!(
                "net {name} has a class or parameters on sheet {sheet}; delete its Directives rows first"
            )));
        }
        e.remove_statement(decl.source.start as usize, decl.source.end as usize);
    }
    for connection in &def.connections {
        if !connection.ends.contains(&label) {
            continue;
        }
        let ends = connection
            .ends
            .iter()
            .filter(|ep| **ep != label)
            .cloned()
            .collect();
        e.rewrite_connection(connection, ends)?;
    }
    Ok(())
}

/// `circuit.delete` on a label row: the label goes from its sheet (every instance of a repeated
/// sheet draws it, so every instance loses it).
pub(super) fn delete_label(e: &mut Editor, id: &str) -> Result<String, EditError> {
    let net = label_row(id).ok_or_else(|| EditError::new(format!("`{id}` isn't a net label")))?;
    let (_, sheet, name) = label_of(e.project, net)?;
    remove_label(e, &sheet, &name)?;
    Ok(format!("the net label {name} on sheet {sheet}"))
}

/// The values Edit reopens a label row in: the label and the net it names.
pub(super) fn label_form(project: &Project, id: &str) -> Result<serde_json::Value, EditError> {
    let net = label_row(id).ok_or_else(|| EditError::new(format!("`{id}` isn't a net label")))?;
    let (_, _, name) = label_of(project, net)?;
    Ok(serde_json::json!({ "name": name, "on": [format!("net:{net}")] }))
}

/// `schematic.net-label`: names the picked wire's or pin's net. Under Edit (the request's
/// `replace` names a label row) the label is renamed on its own net, or moved when the pick is
/// on another net: the old net loses it and the picked one takes it.
pub(super) fn net_label(e: &mut Editor) -> Result<String, EditError> {
    let name = e
        .value_str("name")
        .ok_or_else(|| EditError::new("type the net's name"))?;
    let on = e
        .pick("on", 0)
        .ok_or_else(|| EditError::new("click the wire or pin the label names"))?;
    let end = e.resolve(&on)?;
    let at = place(e, &[&end])?;
    let replaced = match e.request.replace.as_deref().and_then(label_row) {
        Some(net) => Some(label_of(e.project, net)?),
        None => None,
    };
    if let Some((net, sheet, old)) = replaced {
        if e.net_of(&end) != Some(net) {
            remove_label(e, &sheet, &old)?;
            attach(e, &at, &end, vec![Endpoint::Net(name.clone())])?;
            return Ok(format!(
                "Moved the net label {old} to {} as {name}",
                describe(e, &end)
            ));
        }
    }
    name_net(e, &at, &end, &name)?;
    Ok(format!("Labelled {} {name}", describe(e, &end)))
}

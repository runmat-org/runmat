//! Schematic items the Outline lists on rows of their own: a sheet's ports (a sheet symbol's
//! entries, the root's own ports), its no-ERC marks, its power ports, its directives, its
//! hand-drawn wires, its buses, its harnesses and its net labels. Delete takes one out; Edit reopens its command and Confirm (the request's
//! `replace`) changes it in place.

use super::super::edit::EditError;
use super::wire::place;
use super::{Editor, End};
use crate::ids::NamePath;
use crate::ir::{Binding, Endpoint, PortDecl, PortDir, SheetDef};
use crate::syntax::{instance_statement, no_erc_statement, port_statement};

/// Whether `id` names a row this module deletes and edits.
pub(super) fn is_item(id: &str) -> bool {
    [
        "entry:",
        "port:",
        "no-erc:",
        "power:",
        "directive:",
        "hand-wire:",
        "bus:",
        "harness:",
        "net-label:",
    ]
    .iter()
    .any(|p| id.starts_with(p))
}

/// The pin a power port's row names (`power:/ch[0]/R1.2` is the port on pin `R1.2`).
pub(super) fn power_row(id: &str) -> Option<String> {
    page_and_name(id, "power:").map(|(_, pin)| format!("pin:{pin}"))
}

/// The page path and the name a row id carries: `entry:/ch[0]/EN`, `port://EN` (the root page
/// is `/`), `no-erc:/ch[0]/R4.1`.
fn page_and_name<'i>(id: &'i str, prefix: &str) -> Option<(NamePath, &'i str)> {
    let (page, name) = id.strip_prefix(prefix)?.rsplit_once('/')?;
    let page = page.split_once('#').map_or(page, |(p, _)| p);
    (!name.is_empty()).then(|| {
        (
            NamePath::parse(if page.is_empty() { "/" } else { page }),
            name,
        )
    })
}

/// The sheet a port row names and the port's name: an entry is a port of the sheet its symbol
/// draws, a `port:` row a port of its page's own sheet.
pub(super) fn port_row(e: &Editor, id: &str) -> Option<Result<(String, String), EditError>> {
    let (page, name) = page_and_name(id, "entry:").or_else(|| page_and_name(id, "port:"))?;
    Some(e.sheet_def_of(&page).map(|sheet| (sheet, name.to_owned())))
}

/// The pin a no-ERC row marks (`no-erc:/ch[0]/R4.1` marks pin `R4.1`).
pub(super) fn no_erc_row(id: &str) -> Option<String> {
    page_and_name(id, "no-erc:").map(|(_, pin)| format!("pin:{pin}"))
}

fn port_decl<'a>(sheet: &'a SheetDef, name: &str) -> Result<&'a PortDecl, EditError> {
    sheet
        .ports
        .iter()
        .find(|p| p.name == name)
        .ok_or_else(|| EditError::new(format!("sheet {} has no port `{name}`", sheet.name)))
}

/// Port `old` of sheet `sheet_name` renamed `new` with direction `dir`: its statement, the
/// sheet's connections to it, and, in the sheets that use the sheet, each instance's binding of
/// it and each connection to it. `rebind` gives instance `name` (in its parent) a new binding.
pub(super) fn rename_port(
    e: &mut Editor,
    sheet_name: &str,
    old: &str,
    new: &str,
    dir: Option<PortDir>,
    rebind: Option<(&str, Binding)>,
) -> Result<(), EditError> {
    let sheet = e.own_sheet(sheet_name)?;
    let decl = port_decl(sheet, old)?;
    if new != old && sheet.ports.iter().any(|p| p.name == new) {
        return Err(EditError::new(format!(
            "sheet {sheet_name} already has port `{new}`"
        )));
    }
    let text = port_statement(&PortDecl {
        name: new.to_owned(),
        dir: dir.unwrap_or(decl.dir),
        ..decl.clone()
    })
    .map_err(|e| EditError::new(e.0))?;
    e.replace(decl.source.start as usize, decl.source.end as usize, text);
    if new != old {
        for c in &sheet.connections {
            if c.ends
                .iter()
                .any(|ep| matches!(ep, Endpoint::Port(p) if p == old))
            {
                let ends = c
                    .ends
                    .iter()
                    .map(|ep| match ep {
                        Endpoint::Port(p) if p == old => Endpoint::Port(new.to_owned()),
                        other => other.clone(),
                    })
                    .collect();
                e.rewrite_connection(c, ends)?;
            }
        }
    }
    users(e, sheet_name, |e, parent, instance| {
        let mut bound = instance.clone();
        for (port, _) in &mut bound.bindings {
            if port == old {
                *port = new.to_owned();
            }
        }
        if let Some((_, binding)) = rebind.as_ref().filter(|(n, _)| *n == instance.name) {
            bound.bindings.retain(|(p, _)| p != new);
            bound.bindings.push((new.to_owned(), binding.clone()));
        }
        if bound != *instance {
            let text = instance_statement(&bound).map_err(|e| EditError::new(e.0))?;
            e.replace(
                instance.source.start as usize,
                instance.source.end as usize,
                text,
            );
        }
        for c in &parent.connections {
            if c.ends.iter().any(|ep| on_port(ep, &instance.name, old)) {
                let ends = c
                    .ends
                    .iter()
                    .map(|ep| match ep {
                        Endpoint::InstancePort {
                            instance: i,
                            port,
                            channel,
                        } if *i == instance.name && port == old => Endpoint::InstancePort {
                            instance: i.clone(),
                            port: new.to_owned(),
                            channel: *channel,
                        },
                        other => other.clone(),
                    })
                    .collect();
                e.rewrite_connection(c, ends)?;
            }
        }
        Ok(())
    })
}

/// Port `name` of sheet `sheet_name` taken out: its statement, the sheet's connections to it,
/// and every instance's binding of it and connection to it.
pub(super) fn delete_port(e: &mut Editor, sheet_name: &str, name: &str) -> Result<(), EditError> {
    let sheet = e.own_sheet(sheet_name)?;
    let decl = port_decl(sheet, name)?;
    e.remove_statement(decl.source.start as usize, decl.source.end as usize);
    for c in &sheet.connections {
        if c.ends
            .iter()
            .any(|ep| matches!(ep, Endpoint::Port(p) if p == name))
        {
            let ends = c
                .ends
                .iter()
                .filter(|ep| !matches!(ep, Endpoint::Port(p) if p == name))
                .cloned()
                .collect();
            e.rewrite_connection(c, ends)?;
        }
    }
    users(e, sheet_name, |e, parent, instance| {
        if instance.bindings.iter().any(|(p, _)| p == name) {
            let mut bound = instance.clone();
            bound.bindings.retain(|(p, _)| p != name);
            let text = instance_statement(&bound).map_err(|e| EditError::new(e.0))?;
            e.replace(
                instance.source.start as usize,
                instance.source.end as usize,
                text,
            );
        }
        for c in &parent.connections {
            if c.ends.iter().any(|ep| on_port(ep, &instance.name, name)) {
                let ends = c
                    .ends
                    .iter()
                    .filter(|ep| !on_port(ep, &instance.name, name))
                    .cloned()
                    .collect();
                e.rewrite_connection(c, ends)?;
            }
        }
        Ok(())
    })
}

fn on_port(ep: &Endpoint, instance: &str, port: &str) -> bool {
    matches!(ep, Endpoint::InstancePort { instance: i, port: p, .. } if i == instance && p == port)
}

/// Runs `f` on each instance of sheet `sheet_name` in this file's sheets, with its parent.
fn users(
    e: &mut Editor,
    sheet_name: &str,
    mut f: impl FnMut(&mut Editor, &SheetDef, &crate::ir::SheetInstance) -> Result<(), EditError>,
) -> Result<(), EditError> {
    let project = e.project;
    for parent in project.own.sheets.values() {
        for instance in parent.instances.iter().filter(|i| i.sheet == sheet_name) {
            f(e, parent, instance)?;
        }
    }
    Ok(())
}

/// The no-ERC marks of `sheet` rewritten as `ends`: one statement, none when `ends` is empty.
pub(super) fn write_no_erc(
    e: &mut Editor,
    sheet: &SheetDef,
    ends: &[Endpoint],
) -> Result<(), EditError> {
    let block = e.block(&sheet.name)?;
    let statements: Vec<_> = block
        .statements
        .iter()
        .filter(|s| s.word == "no_erc")
        .cloned()
        .collect();
    let Some((first, rest)) = statements.split_first() else {
        if !ends.is_empty() {
            let text = no_erc_statement(ends).map_err(|e| EditError::new(e.0))?;
            e.insert(
                &block,
                &["no_erc", "connect", "instance", "net", "component"],
                &text,
            );
        }
        return Ok(());
    };
    for s in rest {
        e.remove_statement(s.start, s.end);
    }
    if ends.is_empty() {
        e.remove_statement(first.start, first.end);
    } else {
        let text = no_erc_statement(ends).map_err(|e| EditError::new(e.0))?;
        e.replace(first.start, first.end, text);
    }
    Ok(())
}

/// The pin a no-ERC row (or a pick) names, its sheet and its endpoint there.
pub(super) fn marked_pin<'a>(
    e: &Editor<'a>,
    pin: &str,
) -> Result<(&'a SheetDef, Endpoint, String), EditError> {
    let end = e.resolve(pin)?;
    let End::Pin { comp, pin } = end else {
        return Err(EditError::new("No-ERC marks a pin"));
    };
    let at = place(e, &[&end])?;
    let designator = e.project.netlist.components[comp].designator.clone();
    Ok((at.sheet, e.pin_endpoint(comp, pin), designator))
}

/// `circuit.delete` on ports, entries and no-ERC marks.
pub(super) fn delete(e: &mut Editor) -> Result<String, EditError> {
    let mut said = Vec::new();
    let ids = e.request.selection.clone();
    for id in &ids {
        if let Some(pin) = no_erc_row(id) {
            let (sheet, ep, designator) = marked_pin(e, &pin)?;
            if !sheet.no_erc.contains(&ep) {
                return Err(EditError::new(format!(
                    "{designator} has no No-ERC mark on sheet {}",
                    sheet.name
                )));
            }
            let ends: Vec<Endpoint> = sheet.no_erc.iter().filter(|x| **x != ep).cloned().collect();
            write_no_erc(e, sheet, &ends)?;
            said.push(format!("the No-ERC mark on {}", &pin["pin:".len()..]));
        } else if let Some(port) = port_row(e, id) {
            let (sheet, name) = port?;
            delete_port(e, &sheet, &name)?;
            said.push(format!("port {name} of sheet {sheet}"));
        } else if let Some(pin) = power_row(id) {
            said.push(super::wire::delete_power_port(e, &pin)?);
        } else if id.starts_with("directive:") {
            said.push(super::directive::delete(e, id)?);
        } else if id.starts_with("hand-wire:") {
            said.push(super::wire::delete_hand_wire(e, id)?);
        } else if let Some((kind, sheet, name)) = super::sheet::bus_row(id) {
            said.push(super::sheet::delete_bus(e, kind, sheet, name)?);
        } else if super::label::label_row(id).is_some() {
            said.push(super::label::delete_label(e, id)?);
        } else {
            return Err(EditError::new(format!(
                "`{id}` isn't a port, a No-ERC mark, a power port, a directive, a drawn wire, a bus, a harness or a net label"
            )));
        }
    }
    Ok(format!("Deleted {}", said.join(", ")))
}

fn direction_word(dir: PortDir) -> &'static str {
    match dir {
        PortDir::In => "input",
        PortDir::Out => "output",
        PortDir::InOut => "bidirectional",
        PortDir::Power => "power",
        PortDir::Passive => "passive",
    }
}

/// The command and values Edit reopens a port, an entry or a No-ERC mark in.
pub(super) fn form(
    project: &super::Project,
    id: &str,
) -> Result<(&'static str, serde_json::Value), EditError> {
    use serde_json::json;
    if let Some(pin) = power_row(id) {
        return Ok((
            "schematic.power-port",
            super::wire::power_form(project, &pin)?,
        ));
    }
    if id.starts_with("directive:") {
        return Ok(("schematic.directive", super::directive::form(project, id)?));
    }
    if id.starts_with("hand-wire:") {
        return Ok((
            "schematic.place-wire",
            super::wire::hand_wire_form(project, id)?,
        ));
    }
    if let Some((kind, sheet, name)) = super::sheet::bus_row(id) {
        return super::sheet::bus_form(project, kind, sheet, name);
    }
    if super::label::label_row(id).is_some() {
        return Ok((
            "schematic.net-label",
            super::label::label_form(project, id)?,
        ));
    }
    if let Some((_, pin)) = page_and_name(id, "no-erc:") {
        return Ok(("schematic.no-erc", json!({ "pin": [format!("pin:{pin}")] })));
    }
    // An entry is a port of the sheet its symbol draws: both reopen in Port, whose Confirm
    // renames the port and sets its direction in place (Sheet entry wants a symbol selected).
    let (page, name) = page_and_name(id, "entry:")
        .or_else(|| page_and_name(id, "port:"))
        .ok_or_else(|| EditError::new(format!("`{id}` isn't a port")))?;
    let sheet_name = super::sheet_def_of(project, &page)?;
    let sheet = project.own.sheets.get(&sheet_name).ok_or_else(|| {
        EditError::new(format!(
            "sheet `{sheet_name}` comes from another file; open that file to edit it"
        ))
    })?;
    let decl = port_decl(sheet, name)?;
    Ok((
        "schematic.port",
        json!({ "name": name, "direction": direction_word(decl.dir) }),
    ))
}

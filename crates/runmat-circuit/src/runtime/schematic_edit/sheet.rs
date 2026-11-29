//! Hierarchy: sheet symbols, sheet entries, repeated channels, no-ERC marks, buses and
//! harnesses. Directives are in [`super::directive`].

use super::super::edit::EditError;
use super::wire::{declare_port, endpoint_of, place};
use super::{Editor, End};
use crate::ids::NamePath;
use crate::ir::{Binding, BusDecl, HarnessDecl, PortDir, SheetDef, SheetInstance};
use crate::syntax::{bus_statement, harness_statement, instance_statement, no_erc_statement};

/// A sheet instance path from a pick (`sheet:/pwr`, `sheet:/ch[0]`, `sheet:/ch[0]#2`).
fn instance_path(id: &str) -> NamePath {
    super::page_instance(id)
}

/// The instance name a path ends in, without a channel index (`ch[0]` → `ch`).
fn instance_name(path: &NamePath) -> String {
    let leaf = path.leaf();
    leaf.split('[').next().unwrap_or(leaf).to_owned()
}

/// The sheet the command works on: the `parent` field, a picked page, else the root sheet. A
/// selected page the design no longer has (a sheet symbol just deleted) is passed over.
fn page_sheet<'a>(e: &Editor<'a>) -> Result<&'a SheetDef, EditError> {
    let page = e.value_str("parent").or_else(|| {
        e.request
            .selection
            .iter()
            .find(|s| super::is_sheet(s) && e.sheet_def_of(&instance_path(s)).is_ok())
            .cloned()
    });
    let name = match page {
        Some(id) => e.sheet_def_of(&instance_path(&id))?,
        None => e.project.design.root.clone(),
    };
    e.own_sheet(&name)
}

/// The picked sheet symbol: its instance statement and the sheet holding it.
fn picked_instance<'a>(
    e: &Editor<'a>,
) -> Result<(&'a SheetDef, &'a SheetInstance, NamePath), EditError> {
    let id = e
        .pick_sheet()
        .ok_or_else(|| EditError::new("pick a sheet symbol"))?;
    let path = instance_path(&id);
    let parent = path
        .parent()
        .ok_or_else(|| EditError::new("the root sheet has no sheet symbol"))?;
    let sheet = e.own_sheet(&e.sheet_def_of(&parent)?)?;
    let name = instance_name(&path);
    let instance = sheet
        .instances
        .iter()
        .find(|i| i.name == name)
        .ok_or_else(|| {
            EditError::new(format!("sheet `{}` has no instance `{name}`", sheet.name))
        })?;
    Ok((sheet, instance, path))
}

impl Editor<'_> {
    fn pick_sheet(&self) -> Option<String> {
        self.value_str("symbol").or_else(|| {
            self.request
                .selection
                .iter()
                .find(|s| super::is_sheet(s))
                .cloned()
        })
    }
}

/// `schematic.sheet-symbol`: an instance of a sheet (made empty when the file has none of
/// that name) on the current page, repeated as channels when `channels` is above one.
pub(super) fn sheet_symbol(e: &mut Editor) -> Result<String, EditError> {
    let name = e
        .value_str("name")
        .ok_or_else(|| EditError::new("name the instance"))?;
    let child = e.value_str("sheet").unwrap_or_else(|| name.clone());
    let channels = e.value_u32("channels").unwrap_or(1).max(1);
    let parent = page_sheet(e)?;
    if parent.instances.iter().any(|i| i.name == name)
        || parent.components.iter().any(|c| c.name == name)
    {
        return Err(EditError::new(format!(
            "sheet `{}` already has `{name}`",
            parent.name
        )));
    }
    if child == parent.name {
        return Err(EditError::new("a sheet can't hold an instance of itself"));
    }
    if !e.project.design.sheets.contains_key(&child) {
        let blocks = super::blocks(e.text())
            .ok_or_else(|| EditError::new("the file has no `circuit` block"))?;
        let at = blocks.after_sheets;
        let indent = blocks
            .sheets
            .last()
            .map(|s| super::indent_at(e.text(), s.close))
            .unwrap_or_default();
        e.replace(at, at, format!("\n\n{indent}sheet {child} {{\n{indent}}}"));
    }
    let instance = SheetInstance {
        name: name.clone(),
        sheet: child.clone(),
        repeat: (channels > 1).then_some(channels),
        bindings: Vec::new(),
        renamed_from: None,
        designators: None,
        source: Default::default(),
    };
    let text = instance_statement(&instance).map_err(|e| EditError::new(e.0))?;
    let block = e.block(&parent.name)?;
    e.insert(
        &block,
        &["instance", "harness", "bus", "net", "component", "port"],
        &text,
    );
    Ok(format!(
        "Placed sheet symbol {name} ({child}) on {}",
        parent.name
    ))
}

/// `schematic.sheet-entry`: a port on the picked symbol's sheet, which shows as an entry on
/// every symbol of that sheet. With `to` (a pin or wire on the symbol's own sheet) the entry is
/// bound there (`bind = { PORT = U1.VIN }`); with `bus`, channel `i` of a repeated symbol binds
/// to member `offset + i` of that bus (`bind = { PORT = { bus = D, offset = 0 } }`). A new
/// binding of the same port replaces the old one.
pub(super) fn sheet_entry(e: &mut Editor) -> Result<String, EditError> {
    let port = e
        .value_str("port")
        .ok_or_else(|| EditError::new("name the entry's port"))?;
    let (parent, instance, path) = picked_instance(e)?;
    let child = e.own_sheet(&instance.sheet)?;
    // Edit on an entry (its Outline row) renames its port in place and binds it anew.
    let replaced = e
        .request
        .replace
        .clone()
        .and_then(|id| super::items::port_row(e, &id))
        .transpose()?;
    let added = match &replaced {
        Some(_) => false,
        None => declare_port(e, child, &port, PortDir::Passive)?,
    };
    let binding = match (e.pick("to", 0), e.value_str("bus")) {
        (Some(_), Some(_)) => {
            return Err(EditError::new(
                "bind the entry to a pin or wire, or to a bus, not both",
            ))
        }
        (Some(to), None) => {
            let end = e.resolve(&to)?;
            let at = place(e, &[&end])?;
            if Some(&at.instance) != path.parent().as_ref() {
                return Err(EditError::new(format!(
                    "pick a pin or wire on sheet {}, where the symbol is",
                    parent.name
                )));
            }
            Some(Binding::Shared(endpoint_of(e, &at, &end)?))
        }
        (None, Some(bus)) => {
            if !parent.buses.iter().any(|b| b.name == bus) {
                return Err(EditError::new(format!(
                    "sheet {} has no bus `{bus}`",
                    parent.name
                )));
            }
            Some(Binding::BusIndexed {
                bus,
                offset: e.value_u32("offset").unwrap_or(0),
            })
        }
        (None, None) => None,
    };
    if let Some((sheet, old)) = replaced {
        if sheet != child.name {
            return Err(EditError::new(format!(
                "entry {old} is a port of sheet {sheet}; pick a symbol of that sheet"
            )));
        }
        super::items::rename_port(
            e,
            &sheet,
            &old,
            &port,
            None,
            binding.map(|b| (instance.name.as_str(), b)),
        )?;
        return Ok(format!("Entry {old} of {} is now {port}", instance.name));
    }
    let Some(binding) = binding else {
        return Ok(if added {
            format!("Added entry {port} (a port of sheet {})", child.name)
        } else {
            format!("{} already has port {port}", child.name)
        });
    };
    let shown = match &binding {
        Binding::Shared(end) => crate::syntax::endpoint(end).map_err(|e| EditError::new(e.0))?,
        Binding::BusIndexed { bus, offset } => format!("bus {bus} from member {offset}"),
        Binding::NetIndexed { prefix, offset } => format!("{prefix}{offset}…"),
    };
    let mut bound = instance.clone();
    bound.bindings.retain(|(p, _)| *p != port);
    bound.bindings.push((port.clone(), binding));
    let text = instance_statement(&bound).map_err(|e| EditError::new(e.0))?;
    e.replace(
        instance.source.start as usize,
        instance.source.end as usize,
        text,
    );
    Ok(format!(
        "Entry {port} of {} bound to {shown}",
        instance.name
    ))
}

/// `schematic.repeat-channel`: the picked symbol's instance repeated `channels` times.
pub(super) fn repeat_channel(e: &mut Editor) -> Result<String, EditError> {
    let channels = e
        .value_u32("channels")
        .ok_or_else(|| EditError::new("give the number of channels"))?;
    if channels < 1 {
        return Err(EditError::new("a sheet repeats at least once"));
    }
    let (_, instance, _) = picked_instance(e)?;
    let designators = match e.value_str("designators") {
        Some(t) if channels > 1 => {
            crate::elab::check_channel_designators(&t).map_err(EditError::new)?;
            Some(t)
        }
        _ => None,
    };
    let named = designators
        .as_ref()
        .map(|t| format!(", parts named {t}"))
        .unwrap_or_default();
    let repeated = SheetInstance {
        repeat: (channels > 1).then_some(channels),
        designators,
        ..instance.clone()
    };
    let text = instance_statement(&repeated).map_err(|e| EditError::new(e.0))?;
    e.replace(
        instance.source.start as usize,
        instance.source.end as usize,
        text,
    );
    Ok(format!(
        "{} repeats as {channels} channel(s){named}",
        instance.name
    ))
}

/// `schematic.no-erc`: marks the picked pin so ERC doesn't report it.
pub(super) fn no_erc(e: &mut Editor) -> Result<String, EditError> {
    let id = e
        .pick("pin", 0)
        .ok_or_else(|| EditError::new("pick the pin to mark"))?;
    let end = e.resolve(&id)?;
    let End::Pin { comp, pin } = end else {
        return Err(EditError::new("No-ERC marks a pin"));
    };
    let at = place(e, &[&end])?;
    let ep = e.pin_endpoint(comp, pin);
    let designator = e.project.netlist.components[comp].designator.clone();
    // Edit on a mark (its Outline row) moves it to the picked pin.
    if let Some(old) = e
        .request
        .replace
        .as_deref()
        .and_then(super::items::no_erc_row)
    {
        let (sheet, old_ep, _) = super::items::marked_pin(e, &old)?;
        if sheet.name != at.sheet.name {
            return Err(EditError::new(format!(
                "pick a pin on sheet {}, where the mark is",
                sheet.name
            )));
        }
        let mut ends: Vec<_> = sheet
            .no_erc
            .iter()
            .filter(|x| **x != old_ep && **x != ep)
            .cloned()
            .collect();
        ends.push(ep);
        super::items::write_no_erc(e, sheet, &ends)?;
        return Ok(format!("Moved the No-ERC mark to {designator}"));
    }
    if at.sheet.no_erc.contains(&ep) || e.project.netlist.no_erc.contains(&(comp, pin)) {
        return Ok(format!("{designator} pin is already marked"));
    }
    let block = e.block(&at.sheet.name)?;
    let statements: Vec<_> = block
        .statements
        .iter()
        .filter(|s| s.word == "no_erc")
        .cloned()
        .collect();
    match statements.as_slice() {
        // One list: it takes the pin.
        [one] => {
            let mut ends = at.sheet.no_erc.clone();
            ends.push(ep);
            let text = no_erc_statement(&ends).map_err(|e| EditError::new(e.0))?;
            e.replace(one.start, one.end, text);
        }
        _ => {
            let text = no_erc_statement(&[ep]).map_err(|e| EditError::new(e.0))?;
            e.insert(
                &block,
                &["no_erc", "connect", "instance", "net", "component"],
                &text,
            );
        }
    }
    Ok(format!("Marked {designator} No-ERC"))
}

/// `D[0..7]` → (`D`, `D0` … `D7`); `DATA` alone names a bus of no members yet.
fn expand_bus(text: &str) -> Result<(String, Vec<String>), EditError> {
    let text = text.trim();
    let Some((name, rest)) = text.split_once('[') else {
        return Err(EditError::new(format!(
            "write the bus as NAME[first..last] (`{text}`)"
        )));
    };
    let range = rest
        .strip_suffix(']')
        .ok_or_else(|| EditError::new(format!("`{text}` has no closing `]`")))?;
    let (a, b) = range
        .split_once("..")
        .ok_or_else(|| EditError::new(format!("write the range as first..last (`{text}`)")))?;
    let (a, b): (u32, u32) = (
        a.trim()
            .parse()
            .map_err(|_| EditError::new(format!("`{a}` isn't a number")))?,
        b.trim()
            .parse()
            .map_err(|_| EditError::new(format!("`{b}` isn't a number")))?,
    );
    let members = if a <= b {
        (a..=b).collect::<Vec<_>>()
    } else {
        (b..=a).rev().collect()
    };
    if members.len() > 1024 {
        return Err(EditError::new("a bus holds at most 1024 members"));
    }
    Ok((
        name.trim().to_owned(),
        members
            .iter()
            .map(|i| format!("{}{i}", name.trim()))
            .collect(),
    ))
}

/// `schematic.place-bus`: declares bus `D[0..7]` (members `D0` … `D7`) on the page's sheet.
pub(super) fn bus(e: &mut Editor) -> Result<String, EditError> {
    let written = e
        .value_str("name")
        .ok_or_else(|| EditError::new("name the bus, as D[0..7]"))?;
    let (name, members) = expand_bus(&written)?;
    let sheet = edited_sheet(e)?;
    // Under Edit (the request's `replace` names the bus's row) the bus is written again in place.
    let replaced = replaced_decl(e, "bus")?;
    if sheet
        .buses
        .iter()
        .any(|b| b.name == name && Some(&b.source) != replaced.as_ref())
    {
        return Err(EditError::new(format!(
            "sheet `{}` already has bus {name}",
            sheet.name
        )));
    }
    let count = members.len();
    let text = bus_statement(&BusDecl {
        name: name.clone(),
        members,
        source: Default::default(),
    })
    .map_err(|e| EditError::new(e.0))?;
    write_decl(
        e,
        &sheet.name,
        replaced,
        &["bus", "net", "component", "port"],
        &text,
    )?;
    Ok(format!("Bus {name} with {count} member(s)"))
}

/// The sheet a bus or harness goes on: under Edit, the sheet of the row it changes.
fn edited_sheet<'a>(e: &Editor<'a>) -> Result<&'a SheetDef, EditError> {
    match e.request.replace.as_deref().and_then(bus_row) {
        Some((_, sheet, _)) => e.own_sheet(sheet),
        None => page_sheet(e),
    }
}

/// The sheet, kind (`bus` or `harness`) and name a bus or harness row names
/// (`bus:main/D`, `harness:main/USB`).
pub(super) fn bus_row(id: &str) -> Option<(&str, &str, &str)> {
    let (kind, rest) = id.split_once(':')?;
    if kind != "bus" && kind != "harness" {
        return None;
    }
    let (sheet, name) = rest.split_once('/')?;
    (!name.is_empty()).then_some((kind, sheet, name))
}

/// The statement a `replace` row of `kind` names, when the request edits one: its source span.
fn replaced_decl(e: &Editor, kind: &str) -> Result<Option<runmat_rules::SourceKey>, EditError> {
    let Some((k, sheet_name, name)) = e.request.replace.as_deref().and_then(bus_row) else {
        return Ok(None);
    };
    if k != kind {
        return Ok(None);
    }
    decl_source(e, k, sheet_name, name).map(Some)
}

fn decl_source(
    e: &Editor,
    kind: &str,
    sheet_name: &str,
    name: &str,
) -> Result<runmat_rules::SourceKey, EditError> {
    let sheet = e.own_sheet(sheet_name)?;
    let found = if kind == "bus" {
        sheet
            .buses
            .iter()
            .find(|b| b.name == name)
            .map(|b| b.source.clone())
    } else {
        sheet
            .harnesses
            .iter()
            .find(|h| h.name == name)
            .map(|h| h.source.clone())
    };
    found.ok_or_else(|| EditError::new(format!("sheet {sheet_name} has no {kind} `{name}`")))
}

/// Writes a declaration: in place of the one `replaced` names, else after `after` in the sheet.
fn write_decl(
    e: &mut Editor,
    sheet_name: &str,
    replaced: Option<runmat_rules::SourceKey>,
    after: &[&str],
    text: &str,
) -> Result<(), EditError> {
    match replaced {
        Some(old) => e.replace(old.start as usize, old.end as usize, text.trim().to_owned()),
        None => {
            let block = e.block(sheet_name)?;
            e.insert(&block, after, text);
        }
    }
    Ok(())
}

/// `circuit.delete` on a bus or harness row: its declaration goes. The nets that used its
/// members keep their names.
pub(super) fn delete_bus(
    e: &mut Editor,
    kind: &str,
    sheet_name: &str,
    name: &str,
) -> Result<String, EditError> {
    let source = decl_source(e, kind, sheet_name, name)?;
    if kind == "bus" {
        let sheet = e.own_sheet(sheet_name)?;
        let bound = sheet.instances.iter().find_map(|i| {
            i.bindings.iter().find_map(|(port, b)| {
                matches!(b, Binding::BusIndexed { bus, .. } if bus == name)
                    .then(|| format!("{}.{port}", i.name))
            })
        });
        if let Some(at) = bound {
            return Err(EditError::new(format!(
                "bus {name} is bound to {at}; bind that port to something else first"
            )));
        }
    }
    e.remove_statement(source.start as usize, source.end as usize);
    Ok(format!("{kind} {name}"))
}

/// The values Edit reopens a bus (`D[0..7]`) or a harness (its name and interface) in.
pub(super) fn bus_form(
    project: &crate::runtime::Project,
    kind: &str,
    sheet_name: &str,
    name: &str,
) -> Result<(&'static str, serde_json::Value), EditError> {
    use serde_json::json;
    let sheet = project
        .design
        .sheets
        .get(sheet_name)
        .ok_or_else(|| EditError::new(format!("the circuit has no sheet `{sheet_name}`")))?;
    if kind == "harness" {
        let h = sheet
            .harnesses
            .iter()
            .find(|h| h.name == name)
            .ok_or_else(|| EditError::new(format!("sheet {sheet_name} has no harness `{name}`")))?;
        return Ok((
            "schematic.place-harness",
            json!({ "name": h.name, "interface": h.interface }),
        ));
    }
    let b = sheet
        .buses
        .iter()
        .find(|b| b.name == name)
        .ok_or_else(|| EditError::new(format!("sheet {sheet_name} has no bus `{name}`")))?;
    Ok(("schematic.place-bus", json!({ "name": bus_written(b) })))
}

/// A bus as Bus writes it: `D[first..last]` from its first and last members (`D0` … `D7`),
/// else its name alone when they aren't numbered.
fn bus_written(b: &BusDecl) -> String {
    let index = |m: &String| {
        m.strip_prefix(b.name.as_str())
            .and_then(|i| i.parse::<u32>().ok())
    };
    match (
        b.members.first().and_then(index),
        b.members.last().and_then(index),
    ) {
        (Some(first), Some(last)) => format!("{}[{first}..{last}]", b.name),
        _ => b.name.clone(),
    }
}

/// `schematic.place-harness`: declares a harness of one of the circuit's interfaces.
pub(super) fn harness(e: &mut Editor) -> Result<String, EditError> {
    let name = e
        .value_str("name")
        .ok_or_else(|| EditError::new("name the harness"))?;
    let interface = e
        .value_str("interface")
        .ok_or_else(|| EditError::new("choose the interface"))?;
    if !e.project.design.interfaces.contains_key(&interface) {
        return Err(EditError::new(format!(
            "the circuit declares no interface `{interface}`"
        )));
    }
    let sheet = edited_sheet(e)?;
    let replaced = replaced_decl(e, "harness")?;
    if sheet
        .harnesses
        .iter()
        .any(|h| h.name == name && Some(&h.source) != replaced.as_ref())
    {
        return Err(EditError::new(format!(
            "sheet `{}` already has harness {name}",
            sheet.name
        )));
    }
    let text = harness_statement(&HarnessDecl {
        name: name.clone(),
        interface: interface.clone(),
        source: Default::default(),
    })
    .map_err(|e| EditError::new(e.0))?;
    write_decl(
        e,
        &sheet.name,
        replaced,
        &["harness", "bus", "net", "component", "port"],
        &text,
    )?;
    Ok(format!("Harness {name} ({interface})"))
}

/// `schematic.edit-sheet-symbol`: the selected sheet symbol's instance name, sheet and channels,
/// as Sheet symbol placed them. An empty field keeps what the symbol has. A new name keeps the old
/// one in `renamed_from`, so the board keeps the channel's parts, and the sheet's connections to
/// the symbol's entries follow it. A sheet the file doesn't have is added empty, as Sheet symbol
/// adds it.
pub(in crate::runtime) fn edit_sheet_symbol(
    project: &crate::runtime::Project,
    request: &crate::runtime::edit::EditRequest,
) -> Result<crate::runtime::edit::EditOutput, EditError> {
    let e = Editor::new(project, request);
    let (parent, instance, _) = picked_instance(&e)?;
    let name = e.value_str("name").unwrap_or_else(|| instance.name.clone());
    let child = e
        .value_str("sheet")
        .unwrap_or_else(|| instance.sheet.clone());
    let channels = e
        .value_u32("channels")
        .unwrap_or_else(|| instance.repeat.unwrap_or(1))
        .max(1);
    if name != instance.name
        && (parent.instances.iter().any(|i| i.name == name)
            || parent.components.iter().any(|c| c.name == name))
    {
        return Err(EditError::new(format!(
            "sheet `{}` already has `{name}`",
            parent.name
        )));
    }
    if child == parent.name {
        return Err(EditError::new("a sheet can't hold an instance of itself"));
    }
    let mut own = project.own.clone();
    if !project.design.sheets.contains_key(&child) {
        own.sheets.insert(
            child.clone(),
            SheetDef {
                name: child.clone(),
                ..SheetDef::default()
            },
        );
    }
    let def = own
        .sheets
        .get_mut(&parent.name)
        .expect("the file's own sheet");
    let at = def
        .instances
        .iter()
        .position(|i| i.name == instance.name)
        .expect("found above");
    let edited = SheetInstance {
        name: name.clone(),
        sheet: child.clone(),
        repeat: (channels > 1).then_some(channels),
        designators: if channels > 1 {
            instance.designators.clone()
        } else {
            None
        },
        renamed_from: if name == instance.name {
            instance.renamed_from.clone()
        } else {
            Some(
                instance
                    .renamed_from
                    .clone()
                    .unwrap_or_else(|| instance.name.clone()),
            )
        },
        ..instance.clone()
    };
    if edited == *instance {
        return Ok(crate::runtime::edit::EditOutput {
            report: None,
            summary: format!("{} unchanged", instance.name),
            files: Vec::new(),
        });
    }
    if name != instance.name {
        for connection in &mut def.connections {
            for end in &mut connection.ends {
                if let crate::ir::Endpoint::InstancePort { instance: of, .. } = end {
                    if *of == instance.name {
                        *of = name.clone();
                    }
                }
            }
        }
    }
    def.instances[at] = edited;
    let repeats = if channels > 1 {
        format!(", {channels} channels")
    } else {
        String::new()
    };
    crate::runtime::set_property::circuit_change(
        project,
        &own,
        format!("sheet symbol {name} ({child}{repeats})"),
    )
}

//! Directives: a net class or parameters on nets, a differential pair of two nets, a blanket
//! over several. Each is a row of the Outline's Directives folder (`directive:<kind>/<sheet>/
//! <name>`): Edit reopens `schematic.directive` with it and Confirm changes it in place; Delete
//! takes it out.

use super::super::edit::EditError;
use super::wire::{place, written_name};
use super::Editor;
use crate::ir::{BlanketDecl, DiffPairDecl, NetDecl, Param, SheetDef};
use crate::item_ref::ItemRef;
use crate::syntax::{blanket_statement, diff_pair_statement, net_statement, params_text};
use std::collections::BTreeMap;

/// The kind, sheet and name a directive row id carries (`directive:net_class/main/AIN0`).
pub(super) fn directive_row(id: &str) -> Option<(&str, &str, &str)> {
    let (kind, rest) = id.strip_prefix("directive:")?.split_once('/')?;
    let (sheet, name) = rest.split_once('/')?;
    (!name.is_empty()).then_some((kind, sheet, name))
}

/// The picked nets, each with the sheet that writes it and its written name.
fn picked_nets<'a>(e: &Editor<'a>) -> Result<Vec<(&'a SheetDef, String)>, EditError> {
    let mut ids = e.value_strs("nets");
    if ids.is_empty() {
        ids = e
            .request
            .selection
            .iter()
            .filter(|s| ItemRef::parse(s).is_some_and(|r| r.net().is_some()))
            .cloned()
            .collect();
    }
    if ids.is_empty() {
        return Err(EditError::new("pick the nets"));
    }
    ids.iter()
        .map(|id| {
            let end = e.resolve(id)?;
            let n = e
                .net_of(&end)
                .ok_or_else(|| EditError::new(format!("{id} is on no net")))?;
            let at = place(e, &[&end])?;
            let name = written_name(e, &at.instance, n).ok_or_else(|| {
                EditError::new(format!(
                    "{} has no name of its own; name it with a net label first",
                    e.project.netlist.nets[n].name
                ))
            })?;
            // A global rail is declared on whichever sheet declares it.
            let sheet = match e
                .project
                .own
                .sheets
                .values()
                .find(|s| s.nets.iter().any(|d| d.name == name))
            {
                Some(s) if e.project.netlist.nets[n].global => s,
                _ => at.sheet,
            };
            Ok((sheet, name))
        })
        .collect()
}

/// `schematic.directive`: a net class or parameters on the picked nets, a differential pair of
/// two, or a blanket over them all. Under Edit (the request's `replace` names a directive row)
/// the directive changes in place: a pair or a blanket keeps its statement and its name, a class
/// or parameter set moves off a net no longer picked.
pub(super) fn directive(e: &mut Editor) -> Result<String, EditError> {
    let kind = e.value_str("type").unwrap_or_else(|| "net_class".into());
    let replaced = match e.request.replace.as_deref().and_then(directive_row) {
        Some((k, sheet, name)) if k == kind => Some((sheet.to_owned(), name.to_owned())),
        Some((k, ..)) => {
            return Err(EditError::new(format!(
                "Edit keeps a directive's type ({}); delete it and add a {} directive instead",
                kind_word(k),
                kind_word(&kind)
            )))
        }
        None => None,
    };
    let nets = picked_nets(e)?;
    // The net a replaced class or parameter set was on, when the picks leave it out.
    let left = replaced
        .as_ref()
        .filter(|(sheet, name)| !nets.iter().any(|(s, n)| s.name == *sheet && n == name));
    match kind.as_str() {
        "net_class" => {
            let class = e.value_str("value").ok_or_else(|| EditError::new("name the net class"))?;
            if !e.project.design.net_classes.contains_key(&class) {
                let known: Vec<&str> = e.project.design.net_classes.keys().map(String::as_str).collect();
                return Err(EditError::new(format!("the circuit has no net class `{class}` (it has {})", if known.is_empty() { "none".to_owned() } else { known.join(", ") })));
            }
            for (sheet, name) in &nets {
                update_net(e, sheet, name, |d| d.class = Some(class.clone()))?;
            }
            if let Some((sheet, name)) = left {
                let sheet = e.own_sheet(sheet)?;
                clear_net(e, sheet, name, |d| d.class = None)?;
            }
            Ok(format!("{} net(s) in class {class}", nets.len()))
        }
        "parameters" => {
            let value = e.value_str("value").ok_or_else(|| EditError::new("write the parameters, such as `max_length = 50 mm`"))?;
            let params = net_parameters(&value)?;
            let keys: Vec<String> = params.keys().cloned().collect();
            for (sheet, name) in &nets {
                // The replaced set is the net's parameters (a power flag stays the port's).
                let whole = replaced.as_ref().is_some_and(|(s, n)| sheet.name == *s && n == name);
                update_net(e, sheet, name, |d| {
                    if whole {
                        d.params.retain(|k, _| k == "power_flag");
                    }
                    d.params.extend(params.clone())
                })?;
            }
            if let Some((sheet, name)) = left {
                let sheet = e.own_sheet(sheet)?;
                clear_net(e, sheet, name, |d| d.params.retain(|k, _| k == "power_flag"))?;
            }
            Ok(format!("{} on {} net(s)", keys.join(", "), nets.len()))
        }
        "diff_pair" => {
            let [(sheet, p), (other, n)] = nets.as_slice() else {
                return Err(EditError::new("a differential pair takes two nets, positive first"));
            };
            if sheet.name != other.name {
                return Err(EditError::new("a differential pair's nets are on one sheet"));
            }
            let name = e.value_str("value").filter(|v| !v.contains(' ')).unwrap_or_else(|| pair_name(p, n));
            let old = match &replaced {
                Some((s, old)) => Some(same_sheet(e, s, &sheet.name)?.diff_pairs.iter().find(|d| d.name == *old).ok_or_else(|| EditError::new(format!("sheet {s} has no differential pair `{old}`")))?),
                None => None,
            };
            let pair = DiffPairDecl { name: name.clone(), p: p.clone(), n: n.clone(), class: old.and_then(|d| d.class.clone()), source: Default::default() };
            let text = diff_pair_statement(&pair).map_err(|e| EditError::new(e.0))?;
            match old {
                Some(d) => e.replace(d.source.start as usize, d.source.end as usize, text),
                None => {
                    let block = e.block(&sheet.name)?;
                    e.insert(&block, &["diff_pair", "no_erc", "connect", "net"], &text);
                }
            }
            Ok(format!("Paired {p} and {n} as {name}"))
        }
        "blanket" => {
            let value = e.value_str("value").ok_or_else(|| EditError::new("write the class (`power`) or entries such as `class = power, max_length = 50 mm`"))?;
            let Some((sheet, _)) = nets.first() else { return Err(EditError::new("pick the nets the blanket covers")) };
            if let Some((other, _)) = nets.iter().find(|(s, _)| s.name != sheet.name) {
                return Err(EditError::new(format!("a blanket's nets are on one sheet (`{}` and `{}`)", sheet.name, other.name)));
            }
            let (class, params) = blanket_entries(&value)?;
            if let Some(class) = &class {
                if !e.project.design.net_classes.contains_key(class) {
                    let known: Vec<&str> = e.project.design.net_classes.keys().map(String::as_str).collect();
                    return Err(EditError::new(format!("the circuit has no net class `{class}` (it has {})", if known.is_empty() { "none".to_owned() } else { known.join(", ") })));
                }
            }
            let old = match &replaced {
                Some((s, old)) => Some(same_sheet(e, s, &sheet.name)?.blankets.iter().find(|b| b.name == *old).ok_or_else(|| EditError::new(format!("sheet {s} has no blanket `{old}`")))?),
                None => None,
            };
            let name = match old {
                Some(b) => b.name.clone(),
                None => (1..).map(|i| format!("blanket{i}")).find(|n| !sheet.blankets.iter().any(|b| &b.name == n)).unwrap_or_default(),
            };
            let mut covered: Vec<String> = nets.iter().map(|(_, n)| n.clone()).collect();
            covered.dedup();
            let count = covered.len();
            let blanket = BlanketDecl { name: name.clone(), nets: covered, class, params, source: Default::default() };
            let text = blanket_statement(&blanket).map_err(|e| EditError::new(e.0))?;
            match old {
                Some(b) => e.replace(b.source.start as usize, b.source.end as usize, text),
                None => {
                    let block = e.block(&sheet.name)?;
                    e.insert(&block, &["blanket", "diff_pair", "no_erc", "connect", "net"], &text);
                }
            }
            Ok(format!("Blanket {name} over {count} net(s)"))
        }
        other => Err(EditError::new(format!("the `{other}` directive isn't one of net class, parameters, differential pair or blanket"))),
    }
}

fn kind_word(kind: &str) -> &str {
    match kind {
        "diff_pair" => "differential pair",
        "net_class" => "net class",
        "parameters" => "parameter set",
        other => other,
    }
}

/// Sheet `sheet` of this file, when the picks are on it too: an edited pair or blanket stays on
/// its sheet.
fn same_sheet<'a>(e: &Editor<'a>, sheet: &str, picked: &str) -> Result<&'a SheetDef, EditError> {
    if sheet != picked {
        return Err(EditError::new(format!(
            "the directive is on sheet {sheet}; pick nets of that sheet"
        )));
    }
    e.own_sheet(sheet)
}

/// `circuit.delete` on a directive row: a pair's or a blanket's statement goes, a net loses its
/// class or its parameters (and its statement, when nothing else is left in it).
pub(super) fn delete(e: &mut Editor, id: &str) -> Result<String, EditError> {
    let (kind, sheet_name, name) =
        directive_row(id).ok_or_else(|| EditError::new(format!("`{id}` isn't a directive")))?;
    let sheet = e.own_sheet(sheet_name)?;
    match kind {
        "diff_pair" => {
            let d = sheet
                .diff_pairs
                .iter()
                .find(|d| d.name == name)
                .ok_or_else(|| {
                    EditError::new(format!(
                        "sheet {sheet_name} has no differential pair `{name}`"
                    ))
                })?;
            e.remove_statement(d.source.start as usize, d.source.end as usize);
            Ok(format!("differential pair {name}"))
        }
        "blanket" => {
            let b = sheet
                .blankets
                .iter()
                .find(|b| b.name == name)
                .ok_or_else(|| {
                    EditError::new(format!("sheet {sheet_name} has no blanket `{name}`"))
                })?;
            e.remove_statement(b.source.start as usize, b.source.end as usize);
            Ok(format!("blanket {name}"))
        }
        "net_class" => {
            clear_net(e, sheet, name, |d| d.class = None)?;
            Ok(format!("the class of {name}"))
        }
        "parameters" => {
            clear_net(e, sheet, name, |d| {
                d.params.retain(|k, _| k == "power_flag")
            })?;
            Ok(format!("the parameters of {name}"))
        }
        other => Err(EditError::new(format!("`{other}` isn't a directive"))),
    }
}

/// The values Edit reopens a directive row in: its type, its nets (as picks) and its value.
pub(super) fn form(project: &super::Project, id: &str) -> Result<serde_json::Value, EditError> {
    use serde_json::json;
    let (kind, sheet_name, name) =
        directive_row(id).ok_or_else(|| EditError::new(format!("`{id}` isn't a directive")))?;
    let sheet = project
        .design
        .sheets
        .get(sheet_name)
        .ok_or_else(|| EditError::new(format!("the circuit has no sheet `{sheet_name}`")))?;
    let net = |n: &str| net_ref(project, sheet_name, n);
    let printed = |p: &BTreeMap<String, Param>| params_text(p).map_err(|e| EditError::new(e.0));
    let missing = || {
        EditError::new(format!(
            "sheet {sheet_name} has no {} `{name}`",
            kind_word(kind)
        ))
    };
    let (nets, value) = match kind {
        "diff_pair" => {
            let d = sheet
                .diff_pairs
                .iter()
                .find(|d| d.name == name)
                .ok_or_else(missing)?;
            (vec![net(&d.p)?, net(&d.n)?], d.name.clone())
        }
        "blanket" => {
            let b = sheet
                .blankets
                .iter()
                .find(|b| b.name == name)
                .ok_or_else(missing)?;
            let params = printed(&b.params)?;
            let value = match (&b.class, params.is_empty()) {
                (Some(c), true) => c.clone(),
                (Some(c), false) => format!("class = {c}, {params}"),
                (None, _) => params,
            };
            (
                b.nets.iter().map(|n| net(n)).collect::<Result<_, _>>()?,
                value,
            )
        }
        "net_class" | "parameters" => {
            let d = sheet
                .nets
                .iter()
                .find(|d| d.name == name)
                .ok_or_else(missing)?;
            let value = if kind == "net_class" {
                d.class.clone().ok_or_else(missing)?
            } else {
                let mut params = d.params.clone();
                params.remove("power_flag");
                printed(&params)?
            };
            (vec![net(name)?], value)
        }
        other => return Err(EditError::new(format!("`{other}` isn't a directive"))),
    };
    Ok(json!({ "type": kind, "nets": nets, "value": value }))
}

/// The pick (`net:/ch[0]/FBK`) of net `name` as sheet `sheet` writes it: the net in the sheet's
/// first instance, else (a global or root net) the net of that name.
fn net_ref(project: &super::Project, sheet: &str, name: &str) -> Result<String, EditError> {
    let nl = &project.netlist;
    let mut paths: Vec<&crate::ids::NamePath> = nl
        .sheets
        .iter()
        .filter(|(_, s)| s == sheet)
        .map(|(p, _)| p)
        .collect();
    paths.sort_by(|a, b| a.natural_cmp(b));
    // The instance's own net first: a channel's `FBK` before a root net of the same name.
    let candidates: Vec<String> = paths
        .iter()
        .map(|p| p.child(name).to_string())
        .chain(std::iter::once(name.to_owned()))
        .collect();
    candidates
        .iter()
        .find_map(|c| {
            nl.nets
                .iter()
                .find(|n| n.name == *c || n.aliases.contains(c))
                .map(|n| format!("net:{}", n.name))
        })
        .ok_or_else(|| {
            EditError::new(format!(
                "net `{name}` of sheet {sheet} has no pins in the design"
            ))
        })
}

/// Net `name`'s statement on `sheet` after `change`: rewritten, or removed when it is left
/// saying nothing (no class, not global, no parameters, no former name).
fn clear_net(
    e: &mut Editor,
    sheet: &SheetDef,
    name: &str,
    change: impl FnOnce(&mut NetDecl),
) -> Result<(), EditError> {
    let decl = sheet.nets.iter().find(|d| d.name == name).ok_or_else(|| {
        EditError::new(format!("sheet {} doesn't declare net `{name}`", sheet.name))
    })?;
    let mut next = decl.clone();
    change(&mut next);
    if next.class.is_none() && !next.global && next.params.is_empty() && next.renamed_from.is_none()
    {
        e.remove_statement(decl.source.start as usize, decl.source.end as usize);
        return Ok(());
    }
    update_net(e, sheet, name, |d| *d = next)
}

/// A blanket's value: a class name alone (`power`), or entries (`class = power, max_length =
/// 50 mm`) read by the `.circuit` parser itself.
fn blanket_entries(
    value: &str,
) -> Result<
    (
        Option<String>,
        std::collections::BTreeMap<String, crate::ir::Param>,
    ),
    EditError,
> {
    let value = value.trim();
    if !value.contains('=') {
        return Ok((Some(value.to_owned()), Default::default()));
    }
    let probe = format!("circuit probe {{\n    root = s\n\n    sheet s {{\n        blanket b = {{ nets = [N], {value} }}\n    }}\n}}\n");
    let read = crate::syntax::parse_circuit("blanket", &probe);
    let bad = || {
        EditError::new(format!(
            "`{value}` isn't a blanket's entries; write `class = power, max_length = 50 mm`"
        ))
    };
    if !read.diagnostics.is_empty() {
        return Err(bad());
    }
    let design = read.design.ok_or_else(bad)?;
    let b = design
        .sheets
        .get("s")
        .and_then(|s| s.blankets.first())
        .ok_or_else(bad)?;
    if b.nets != ["N"] {
        return Err(EditError::new(
            "pick the nets on the canvas; the value holds the class and parameters",
        ));
    }
    Ok((b.class.clone(), b.params.clone()))
}

/// Rewrites net `name`'s declaration on `sheet` (or adds one) after `change`.
fn update_net(
    e: &mut Editor,
    sheet: &SheetDef,
    name: &str,
    change: impl FnOnce(&mut NetDecl),
) -> Result<(), EditError> {
    let decl = sheet.nets.iter().find(|d| d.name == name);
    let mut next = decl.cloned().unwrap_or(NetDecl {
        name: name.to_owned(),
        class: None,
        global: false,
        params: Default::default(),
        renamed_from: None,
        source: Default::default(),
    });
    change(&mut next);
    let order = e.written_order("net", &sheet.name, name);
    let text = net_statement(&next, &order).map_err(|e| EditError::new(e.0))?;
    match decl {
        Some(d) => e.replace(d.source.start as usize, d.source.end as usize, text),
        None => {
            let block = e.block(&sheet.name)?;
            e.insert(&block, &["net", "component", "port"], &text);
        }
    }
    Ok(())
}

/// A parameter set as a net statement's entries take it (`max_length = 50 mm, impedance =
/// 90 ohm`), read by the `.circuit` parser itself so the directive writes only what reads back.
fn net_parameters(
    value: &str,
) -> Result<std::collections::BTreeMap<String, crate::ir::Param>, EditError> {
    const RESERVED: [&str; 3] = ["class", "global", "renamed_from"];
    let probe = format!("circuit probe {{\n    root = s\n\n    sheet s {{\n        net N = {{ {value} }}\n    }}\n}}\n");
    let read = crate::syntax::parse_circuit("parameters", &probe);
    let bad = || {
        EditError::new(format!("`{value}` isn't a parameter list; write entries such as `max_length = 50 mm, impedance = 90 ohm`"))
    };
    let design = read.design.ok_or_else(bad)?;
    let decl = design
        .sheets
        .get("s")
        .and_then(|s| s.nets.first())
        .ok_or_else(bad)?;
    if let Some(k) = RESERVED.iter().find(|k| {
        value
            .split(',')
            .any(|entry| entry.split('=').next().map(str::trim) == Some(**k))
    }) {
        return Err(EditError::new(format!(
            "`{k}` isn't a parameter; use the net class directive or a net label"
        )));
    }
    if decl.params.is_empty() {
        return Err(bad());
    }
    Ok(decl.params.clone())
}

/// `USB_P` and `USB_N` pair as `USB`.
fn pair_name(p: &str, n: &str) -> String {
    let common: String = p
        .chars()
        .zip(n.chars())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a)
        .collect();
    let common = common.trim_end_matches(['_', '-']).to_owned();
    if common.is_empty() {
        format!("{p}_{n}")
    } else {
        common
    }
}

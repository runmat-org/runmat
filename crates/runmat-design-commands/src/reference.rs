//! The agent's command list: `docs/design/commands.md`, rendered from the catalog, so an agent
//! finds every command's id, what it does and the fields it needs without opening the Desktop.

use crate::{Catalog, CommandDescriptor, EditorKind, Field, FieldKind};
use std::collections::BTreeMap;

fn snake<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn describe(kind: &FieldKind) -> String {
    match kind {
        // A unitless quantity (a ratio) is a plain number.
        FieldKind::Quantity { unit, default, .. } => {
            let number = if unit.is_empty() {
                "number".to_owned()
            } else {
                format!("number in {unit}")
            };
            match default {
                Some(d) => format!("{number}, default {d}"),
                None => number,
            }
        }
        FieldKind::Count { default, .. } => match default {
            Some(d) => format!("whole number, default {d}"),
            None => "whole number".to_owned(),
        },
        FieldKind::Choice {
            options, default, ..
        } => {
            let values: Vec<String> = options.iter().map(|o| format!("`{}`", o.value)).collect();
            match default {
                Some(d) => format!("one of {}, default `{d}`", values.join(", ")),
                None => format!("one of {}", values.join(", ")),
            }
        }
        FieldKind::Selection {
            accepts,
            multiple,
            min,
            ..
        } => {
            let kinds: Vec<String> = accepts.iter().map(|k| k.noun().to_owned()).collect();
            let picks = match (multiple, min) {
                (true, Some(n)) if *n > 1 => format!("{n} or more picks:"),
                (true, _) => "picks:".to_owned(),
                (false, _) => "pick:".to_owned(),
            };
            format!("{picks} {}", kinds.join(" or "))
        }
        FieldKind::Boolean { default } => format!("true or false, default {default}"),
        FieldKind::Text { default, .. } => match default {
            Some(d) if !d.is_empty() => format!("text, default `{d}`"),
            _ => "text".to_owned(),
        },
        FieldKind::Part => {
            "part record from the Library search: `mpn`, `manufacturer`, `package`, pins".to_owned()
        }
        FieldKind::List { item, .. } => format!("list of {}", describe(item)),
    }
}

fn field_line(field: &Field) -> String {
    let mut line = format!("`{}` ({})", field.id, describe(&field.kind));
    if let Some(when) = &field.visible_when {
        if when.filled {
            line.push_str(&format!(" when `{}` is set", when.field));
        } else {
            line.push_str(&format!(
                " when `{}` is {}",
                when.field,
                when.any_of.join(" or ")
            ));
        }
    }
    line
}

fn command_entry(command: &CommandDescriptor) -> String {
    let mut out = format!("- `{}`: {}\n", command.id, command.description);
    if command.id == "schematic.update-board" {
        out.push_str(r#"  - Inspect with `design_inspect` and `{"path":"/io.circuit.layout","sections":["eco"]}`. If `sections.eco.rows` includes `add_net:SHIELD`, stage just that net with `design_propose_edit` and `{"path":"/io.circuit.layout","command":"schematic.update-board","selection":["add_net:SHIELD"]}`. Review the result, run its `keep` calls in order and inspect again. The net should leave the pending list.
  - To stage all eligible rows, review and pass `sections.eco.applyInput` directly. After keeping a staged edit, use `diff.ecoApplyInput` for its remaining changes. Include each selected row's `requires` when narrowing the list. An explicit `values.changes` checklist such as `["eco:add_net:SHIELD"]` overrides `selection`.
"#);
    }
    let required: Vec<String> = command
        .inputs
        .iter()
        .filter(|f| f.required && !(command.id == "schematic.update-board" && f.id == "changes"))
        .map(field_line)
        .collect();
    let optional: Vec<String> = command
        .inputs
        .iter()
        .filter(|f| !f.required)
        .map(field_line)
        .collect();
    if !required.is_empty() {
        out.push_str(&format!("  - Required: {}\n", required.join("; ")));
    }
    if !optional.is_empty() {
        out.push_str(&format!("  - Optional: {}\n", optional.join("; ")));
    }
    if !command.context.is_empty() {
        let kinds: Vec<String> = command
            .context
            .iter()
            .map(|k| format!("`{}`", snake(k)))
            .collect();
        out.push_str(&format!(
            "  - Runs on the `selection`: {}\n",
            kinds.join(", ")
        ));
    }
    out
}

impl Catalog {
    /// `docs/design/commands.md`: every command the agent can run, grouped by id prefix, with
    /// its required and optional fields. `offered(id, editor)` says whether the agent's tools run
    /// command `id` on a file of `editor` (the command registry's routes); a command offered in
    /// none of its editors is left out.
    pub fn commands_reference(&self, offered: impl Fn(&str, EditorKind) -> bool) -> String {
        let mut out = String::from(
            "---\n\
             description: Design commands and their required fields for proposing edits to parts, assemblies, drawings, circuits and boards.\n\
             keywords: [design commands, design_propose_edit, MCAD, ECAD]\n\
             ---\n\
             # Design commands\n\n\
             `design_propose_edit` runs one of these commands: give its id as `command` and its fields as `values`, \
             one per field id. A pick field takes the item's reference text or Outline id as its value, \
             for example `{\"command\": \"part.sketch\", \"values\": {\"plane\": \"origin.xy\"}}`. \
             A command that runs on existing items also takes them in `selection` (`feature:boss`, `component:R1`). \
             Numbers are in the unit shown. A field marked *when* applies only while another field has that value.\n\n\
             Plane picks take an origin plane (`origin.xy`, `origin.yz`, `origin.zx`), a datum plane (`plane.<name>`) \
             or a planar face (`feature.body.face.end`). Writing the file's text with `replace` or `text` works for any change; \
             see `design/mcad/part/features.md` and `design/ecad/circuit` for the syntax.\n\n\
             This file is generated from the command catalog.\n",
        );
        let mut groups: BTreeMap<&str, Vec<(&CommandDescriptor, Vec<EditorKind>)>> =
            BTreeMap::new();
        for command in &self.commands {
            let editors: Vec<EditorKind> = command
                .editors
                .iter()
                .copied()
                .filter(|e| offered(&command.id, *e))
                .collect();
            if editors.is_empty() {
                continue;
            }
            groups
                .entry(command.id.split('.').next().unwrap_or(&command.id))
                .or_default()
                .push((command, editors));
        }
        for (prefix, mut commands) in groups {
            commands.sort_by(|a, b| a.0.id.cmp(&b.0.id));
            let mut editors: Vec<&str> = Vec::new();
            for editor in commands.iter().flat_map(|c| c.1.iter()) {
                if !editors.contains(&editor.as_str()) {
                    editors.push(editor.as_str());
                }
            }
            let files: Vec<String> = editors.iter().map(|e| format!("`.{e}`")).collect();
            out.push_str(&format!(
                "\n## `{prefix}.` commands ({})\n\n",
                files.join(", ")
            ));
            for (command, _) in commands {
                out.push_str(&command_entry(command));
            }
        }
        out
    }
}

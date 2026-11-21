//! Assembly occurrences as `instance` statements.
//!
//! ```text
//! import { bracket } from "./parts/bracket.part"
//! import { wing } from "./wing.assembly" @ "R3"
//!
//! assembly a {
//!     instance left : bracket = {
//!         configuration = named(name = light)
//!         fixed = false
//!     }
//!     instance port : wing = {
//!         overrides = {
//!             "rib@ribs[3]/clip" = { configuration = named(name = heavy), inputs = { thickness = 2 mm } }
//!             spar = { replace = part("parts/spar_b.part", revision = "B") }
//!             "rib@ribs[7]" = { suppressed = true }
//!         }
//!     }
//! }
//! ```
//!
//! The type after `:` is the design an import gives (`bracket`), or a name in a namespace
//! import (`lib.bracket`). A revision pin goes on the import line. The record holds every
//! other occurrence field that is not at its default, as `<field> = <value>`.
//!
//! `overrides` sets typed overrides on descendants. Each key is a target: a name, or a quoted
//! path (`"box/rib@ribs[3]/clip"`: `/` between levels, `@<pattern>[<key>]` for a pattern
//! instance, the key written `3`, `1,2`, `@3` (circular), `"row"`, `mirror`, `point:p1`, `~3`,
//! `lattice:-1,2` or `ring:1@4`). Its record sets overrides, in order:
//!
//! | entry | override |
//! |---|---|
//! | `configuration = <selection>` | the configuration |
//! | `inputs = { <name> = <value>, … }` | input values on top of the configuration |
//! | `suppressed = true` | suppression |
//! | `replace = <kind>("<file>"[, part = <name>][, revision = "<rev>"])` | another definition |
//! | `placement = …`, `representation = …`, `material = …`, `property = …`, `flexible = …` | the same fields as on an occurrence |
//! | `when = <condition>` | the condition every override of the target takes |

use crate::refs::reference::XrefContext;
use runmat_language::ast::{self, Expr};
use runmat_language::document::{import_name, BlockEntry, UseItem};
use runmat_language::json::{
    is_identifier, lower_field, print_field, quote, Json, LowerError, ValueSyntax, INDENT,
};
use runmat_types::Span;

const KINDS: &[&str] = &["part", "assembly", "circuit"];

/// `(line key, override tag, the override's value field)` for the one-value overrides.
const PLAIN_OVERRIDES: &[(&str, &str, &str)] = &[
    ("configuration", "configuration", "select"),
    ("suppressed", "suppress", "suppressed"),
    ("placement", "position", "placement"),
    ("representation", "representation", "representation"),
    ("material", "material", "material"),
    ("property", "property", "property"),
    ("flexible", "flexible", "flexible"),
];

fn stem(file: &str) -> &str {
    let name = file.rsplit(['/', '\\']).next().unwrap_or(file);
    name.split('.').next().unwrap_or(name)
}

/// The name that stands for a file's single part: its stem, with each character a name
/// cannot hold written `_` (`engine-a.part` → `engine_a`).
fn stem_name(file: &str) -> String {
    let mut name: String = stem(file)
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if name.chars().next().is_none_or(|c| c.is_ascii_digit()) {
        name.insert(0, '_');
    }
    name
}

fn error(span: Span, message: impl Into<String>) -> LowerError {
    LowerError::new(span, message)
}

/// The occurrence as an `instance` statement, its design imported at the head of the file
/// (`runmat_language::document::import_name`), or `None` when it has no text.
pub fn print(name: &str, fields: &[(String, Json)], hook: &dyn ValueSyntax) -> Option<String> {
    let source = fields.iter().find(|(k, _)| k == "source")?.1.clone();
    let definition = source.get("definition")?;
    let kind = definition.get("kind")?.as_str()?;
    if !KINDS.contains(&kind) || !is_identifier(name) {
        return None;
    }
    let pin = match source.get("context") {
        None => None,
        Some(context) => match context.decode::<XrefContext>().ok()? {
            XrefContext::Live => None,
            XrefContext::Pinned { revision } => Some(revision.0),
        },
    };
    let (symbol, from) = import_of(kind, definition, hook)?;
    let local = import_name(&symbol, &from, pin.as_deref());
    let head = format!("instance {name} : {local}");
    match hook.document_path() {
        // Interface frames in the occurrence's fields print by symbol too.
        Some(doc) => {
            let fields: Vec<(String, Json)> = fields
                .iter()
                // `replace = part("<file>", …)` overrides keep the file form (`print_replace`).
                .map(|(k, v)| match k.as_str() {
                    "overrides" => (k.clone(), v.clone()),
                    _ => (k.clone(), crate::modules::unbound_tree(k, v, doc)),
                })
                .collect();
            print_rest(head, &fields, hook)
        }
        None => print_rest(head, fields, hook),
    }
}

/// The design a definition names, as an import gives it: `(name, path)`. In a known document
/// the path is the one the source writes, else the file relative to the document; with no
/// document, the definition's own file or folder.
pub fn import_of(
    kind: &str,
    definition: &Json,
    hook: &dyn ValueSyntax,
) -> Option<(String, String)> {
    let file = definition.get("file").and_then(Json::as_str);
    if let (Some(doc), Some(file)) = (hook.document_path(), file) {
        let name = match definition.get("part") {
            Some(Json::String(part)) => part.clone(),
            Some(_) => return None,
            None => stem_name(file),
        };
        return Some((name, crate::modules::import_path(doc, file)));
    }
    if let Some(file) = file {
        let name = match definition.get("part") {
            Some(Json::String(part)) => part.clone(),
            Some(_) => return None,
            None => stem_name(file),
        };
        return Some((name, file.to_string()));
    }
    let name = definition.get("name")?.as_str()?.to_string();
    let from = match definition.get("from").map(|f| f.as_str()) {
        None => format!("./{name}.{kind}"),
        Some(Some(f)) => f.to_string(),
        Some(None) => return None,
    };
    Some((name, from))
}

fn print_rest(
    mut out: String,
    fields: &[(String, Json)],
    hook: &dyn ValueSyntax,
) -> Option<String> {
    let rest: Vec<&(String, Json)> = fields.iter().filter(|(k, _)| k != "source").collect();
    if !rest.is_empty() {
        out.push_str(" = {\n");
        for (key, value) in rest {
            if !is_identifier(key) {
                return None;
            }
            let text = if key == "overrides" {
                // Overrides have no other form: a model whose overrides cannot be written
                // as a record has no text.
                print_overrides(value, hook)?
            } else {
                print_field(key, value, hook, None, 1)
            };
            out.push_str(&format!("{INDENT}{key} = {text}\n"));
        }
        out.push('}');
    }
    Some(out)
}

// ------------------------------------------------------------------------ override blocks

/// An instance key as written in a target path: `3` (linear), `1,2` (grid), `@3`
/// (circular), `"row"` (table row), `mirror`, `point:p1` (sketch point), `~3` (curve
/// step), `lattice:-1,2` (fill) and `ring:1@4` (circular fill).
fn key_text(key: &Json) -> Option<String> {
    let number = |field: &str| match key.get(field) {
        Some(Json::Number(n)) => n.as_u64(),
        _ => None,
    };
    let signed = |field: &str| match key.get(field) {
        Some(Json::Number(n)) => n.as_i64(),
        _ => None,
    };
    let word = |text: &str| {
        !text.is_empty()
            && text
                .chars()
                .all(|c| c.is_alphanumeric() || "_-.".contains(c))
    };
    Some(match key.get("instance")?.as_str()? {
        "linear" => format!("{}", number("step")?),
        "grid" => format!("{},{}", number("first")?, number("second")?),
        "circular" => format!("@{}", number("step")?),
        "row" => {
            let row = key.get("key")?.as_str()?;
            if !word(row) {
                return None;
            }
            format!("\"{row}\"")
        }
        "mirror" => "mirror".into(),
        "point" => {
            let point = key.get("point")?.as_str()?;
            if !word(point) {
                return None;
            }
            format!("point:{point}")
        }
        "curve" => format!("~{}", number("step")?),
        "lattice" => format!("lattice:{},{}", signed("i")?, signed("j")?),
        "ring" => format!("ring:{}@{}", number("ring")?, number("step")?),
        _ => return None,
    })
}

fn key_json(text: &str) -> Option<Json> {
    let tag = |tag: &str, rest: Vec<(&str, Json)>| {
        let mut entries = vec![("instance".to_string(), Json::String(tag.into()))];
        entries.extend(rest.into_iter().map(|(k, v)| (k.to_string(), v)));
        Json::Object(entries)
    };
    let number = |text: &str| -> Option<Json> {
        text.parse::<u32>()
            .ok()
            .map(|n| Json::Number(serde_json::Number::from(n)))
    };
    let signed = |text: &str| -> Option<Json> {
        text.parse::<i32>()
            .ok()
            .map(|n| Json::Number(serde_json::Number::from(n)))
    };
    if text == "mirror" {
        return Some(tag("mirror", vec![]));
    }
    if let Some(row) = text.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        return (!row.is_empty()).then(|| tag("row", vec![("key", Json::String(row.into()))]));
    }
    if let Some(point) = text.strip_prefix("point:") {
        return (!point.is_empty())
            .then(|| tag("point", vec![("point", Json::String(point.into()))]));
    }
    if let Some(rest) = text.strip_prefix("lattice:") {
        let (i, j) = rest.split_once(',')?;
        return Some(tag("lattice", vec![("i", signed(i)?), ("j", signed(j)?)]));
    }
    if let Some(rest) = text.strip_prefix("ring:") {
        let (ring, step) = rest.split_once('@')?;
        return Some(tag(
            "ring",
            vec![("ring", number(ring)?), ("step", number(step)?)],
        ));
    }
    if let Some(step) = text.strip_prefix('~') {
        return Some(tag("curve", vec![("step", number(step)?)]));
    }
    if let Some(step) = text.strip_prefix('@') {
        return Some(tag("circular", vec![("step", number(step)?)]));
    }
    if let Some((first, second)) = text.split_once(',') {
        return Some(tag(
            "grid",
            vec![("first", number(first)?), ("second", number(second)?)],
        ));
    }
    Some(tag("linear", vec![("step", number(text)?)]))
}

/// A target path (`box/rib@ribs[3]/clip`) as text, or `None`.
fn path_text(path: &Json) -> Option<String> {
    let Json::Array(segments) = path else {
        return None;
    };
    if segments.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for segment in segments {
        let name = segment.get("name")?.as_str()?;
        if !is_identifier(name) {
            return None;
        }
        match segment.get("instance") {
            None => out.push(name.to_string()),
            Some(instance) => {
                let by = instance.get("by")?.as_str()?;
                if !is_identifier(by) {
                    return None;
                }
                out.push(format!("{name}@{by}[{}]", key_text(instance.get("key")?)?));
            }
        }
    }
    let text = out.join("/");
    // The text must read back to the same path.
    (path_json(&text).as_ref() == Some(path)).then_some(text)
}

/// Reads a target path.
fn path_json(text: &str) -> Option<Json> {
    let mut segments = Vec::new();
    for segment in text.split('/') {
        let entry = match segment.split_once('@') {
            None => {
                if !is_identifier(segment) {
                    return None;
                }
                vec![("name".to_string(), Json::String(segment.into()))]
            }
            Some((name, rest)) => {
                let (by, key) = rest.split_once('[')?;
                let key = key.strip_suffix(']')?;
                if !is_identifier(name) || !is_identifier(by) {
                    return None;
                }
                vec![
                    ("name".to_string(), Json::String(name.into())),
                    (
                        "instance".to_string(),
                        Json::Object(vec![
                            ("by".to_string(), Json::String(by.into())),
                            ("key".to_string(), key_json(key)?),
                        ]),
                    ),
                ]
            }
        };
        segments.push(Json::Object(entry));
    }
    Some(Json::Array(segments))
}

fn target_head(path: &str) -> String {
    if is_identifier(path) {
        path.to_string()
    } else {
        quote(path)
    }
}

/// `replace = part(<name>[, from = "<folder>"][, revision = "<rev>"])`: in a known document
/// the design prints by symbol (`crate::modules::unbound`), else as
/// `part("<file>", part = <name>, revision = "<rev>")`.
fn print_replace(source: &Json, hook: &dyn ValueSyntax) -> Option<String> {
    let definition = source.get("definition")?;
    let kind = definition.get("kind")?.as_str()?;
    if !KINDS.contains(&kind) {
        return None;
    }
    let definition = &hook
        .document_path()
        .and_then(|doc| crate::modules::unbound("definition", definition, doc))
        .unwrap_or_else(|| definition.clone());
    let mut arguments = Vec::new();
    match (definition.get("file"), definition.get("name")) {
        (Some(file), _) => arguments.push(quote(file.as_str()?)),
        (None, Some(name)) if is_identifier(name.as_str()?) => {
            arguments.push(name.as_str()?.to_string())
        }
        _ => return None,
    }
    if let Json::Object(entries) = definition {
        for (key, value) in entries {
            match (key.as_str(), value) {
                ("kind" | "file" | "name", _) => {}
                ("from", Json::String(f)) if f.starts_with('.') || f.starts_with('/') => {
                    arguments.push(format!("from = {}", quote(f)))
                }
                ("from", Json::String(package)) => arguments.push(format!("from = {package}")),
                ("part", Json::String(part)) if is_identifier(part) => {
                    arguments.push(format!("part = {part}"))
                }
                _ => return None,
            }
        }
    }
    if let Json::Object(entries) = source {
        if entries
            .iter()
            .any(|(k, _)| !["definition", "context"].contains(&k.as_str()))
        {
            return None;
        }
    }
    match source.get("context") {
        None => {}
        Some(context) => match context.decode::<XrefContext>().ok()? {
            XrefContext::Live => {}
            XrefContext::Pinned { revision } => {
                arguments.push(format!("revision = {}", quote(&revision.0)))
            }
        },
    }
    Some(format!("replace = {kind}({})", arguments.join(", ")))
}

/// One override's line inside its block, or `None` when it has no line form.
fn override_line(set: &Json, hook: &dyn ValueSyntax) -> Option<String> {
    let tag = set.get("set")?.as_str()?;
    let Json::Object(entries) = set else {
        return None;
    };
    let fields: Vec<&(String, Json)> = entries.iter().filter(|(k, _)| k != "set").collect();
    if tag == "input" {
        let name = set.get("name")?.as_str()?;
        let value = set.get("value")?;
        if fields.len() != 2 || !is_identifier(name) {
            return None;
        }
        return Some(format!(
            "input.{name} = {}",
            print_field("value", value, hook, None, 2)
        ));
    }
    if tag == "replace" {
        if fields.len() != 1 {
            return None;
        }
        return print_replace(set.get("source")?, hook);
    }
    let (key, _, field) = PLAIN_OVERRIDES.iter().find(|(_, t, _)| *t == tag)?;
    let [(name, value)] = fields.as_slice() else {
        return None;
    };
    (name == field).then(|| format!("{key} = {}", print_field(key, value, hook, None, 2)))
}

/// The occurrence's overrides as the `overrides = { <target> = { … } }` record: one entry
/// per run of overrides with the same target and condition; `None` when they have no record
/// form (a target set in two runs, or an override with no entry form).
fn print_overrides(overrides: &Json, hook: &dyn ValueSyntax) -> Option<String> {
    let Json::Array(items) = overrides else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    // (target, when, entries; the input values gathered under `inputs`).
    type Run<'a> = (String, Option<&'a Json>, Vec<(String, String)>);
    let mut runs: Vec<Run<'_>> = Vec::new();
    for item in items {
        let Json::Object(entries) = item else {
            return None;
        };
        if entries
            .iter()
            .any(|(k, _)| !["target", "when", "set"].contains(&k.as_str()))
        {
            return None;
        }
        let target = path_text(item.get("target")?)?;
        let when = item.get("when");
        let set = item.get("set")?;
        let (key, text) = if set.get("set").and_then(Json::as_str) == Some("input") {
            let name = set.get("name")?.as_str()?;
            if !is_identifier(name) {
                return None;
            }
            (
                "inputs".to_string(),
                format!(
                    "{name} = {}",
                    print_field("value", set.get("value")?, hook, None, 3)
                ),
            )
        } else {
            let line = override_line(set, hook)?;
            let (key, value) = line.split_once(" = ")?;
            (key.to_string(), value.to_string())
        };
        match runs.last_mut() {
            Some((t, w, lines)) if *t == target && *w == when => {
                let continues_inputs =
                    key == "inputs" && lines.last().is_some_and(|(k, _)| k == "inputs");
                if continues_inputs {
                    if let Some((_, text_so_far)) = lines.last_mut() {
                        text_so_far.push_str(", ");
                        text_so_far.push_str(&text);
                    }
                } else if lines.iter().any(|(k, _)| *k == key) {
                    return None;
                } else {
                    lines.push((key, text));
                }
            }
            _ => {
                if runs.iter().any(|(t, _, _)| *t == target) {
                    return None;
                }
                runs.push((target, when, vec![(key, text)]))
            }
        }
    }
    let mut out = String::from("{\n");
    for (target, when, lines) in runs {
        let mut entries: Vec<String> = Vec::new();
        if let Some(when) = when {
            entries.push(format!(
                "when = {}",
                print_field("when", when, hook, None, 3)
            ));
        }
        for (key, text) in lines {
            entries.push(if key == "inputs" {
                format!("inputs = {{ {text} }}")
            } else {
                format!("{key} = {text}")
            });
        }
        out.push_str(&format!(
            "{INDENT}{INDENT}{} = {{ {} }}\n",
            target_head(&target),
            entries.join(", ")
        ));
    }
    out.push_str(INDENT);
    out.push('}');
    Some(out)
}

fn lower_replace(expr: &Expr) -> Result<Json, LowerError> {
    let span = expr.span();
    let usage = "`replace = <kind>(<name>[, from = \"<folder>\"][, revision = \"<rev>\"])`";
    let Expr::Call(call) = expr else {
        return Err(error(span, format!("expected {usage}")));
    };
    let kind = match call.callee() {
        Some(Expr::Reference(reference)) => match reference.segments().as_slice() {
            [kind] if KINDS.contains(&kind.as_str()) => kind.clone(),
            _ => return Err(error(span, format!("expected {usage}"))),
        },
        _ => return Err(error(span, format!("expected {usage}"))),
    };
    let mut file = None;
    let mut symbol = None;
    let mut from = None;
    let mut part = None;
    let mut revision = None;
    for argument in call.arguments() {
        match argument {
            ast::Argument::Positional(Expr::String(text)) if file.is_none() && symbol.is_none() => {
                file = Some(text.value())
            }
            // The module form: the design by name, resolved through the folder scope.
            ast::Argument::Positional(Expr::Reference(r))
                if file.is_none() && symbol.is_none() && r.segments().len() == 1 =>
            {
                symbol = Some(r.segments().remove(0))
            }
            ast::Argument::Named(named) => {
                let key = named.name().map(|n| n.text()).unwrap_or_default();
                match (key.as_str(), named.value()) {
                    ("part", Some(Expr::Reference(r))) if r.segments().len() == 1 => {
                        part = Some(r.segments().remove(0))
                    }
                    ("revision", Some(Expr::String(text))) => revision = Some(text.value()),
                    ("from", Some(Expr::String(text))) => from = Some(text.value()),
                    ("from", Some(Expr::Reference(r))) => from = Some(r.segments().join(".")),
                    _ => {
                        return Err(error(
                            named.span(),
                            format!("`{key}` is not an argument of {usage}"),
                        ))
                    }
                }
            }
            other => {
                let at = match &other {
                    ast::Argument::Positional(e) => e.span(),
                    ast::Argument::Named(n) => n.span(),
                };
                return Err(error(at, format!("expected {usage}")));
            }
        }
    }
    let mut definition = vec![("kind".to_string(), Json::String(kind))];
    match (file, symbol) {
        (Some(file), None) if from.is_none() => {
            definition.push(("file".into(), Json::String(file)));
            if let Some(part) = part {
                definition.push(("part".into(), Json::String(part)));
            }
        }
        (None, Some(name)) if part.is_none() => {
            definition.push(("name".into(), Json::String(name)));
            if let Some(from) = from {
                let from = if from.starts_with('.') || from.starts_with('/') || !from.contains('/')
                {
                    from
                } else {
                    format!("./{from}")
                };
                definition.push(("from".into(), Json::String(from)));
            }
        }
        _ => return Err(error(span, format!("expected {usage}"))),
    }
    let mut source = vec![("definition".to_string(), Json::Object(definition))];
    if let Some(revision) = revision {
        source.push((
            "context".into(),
            Json::Object(vec![
                ("context".into(), Json::String("pinned".into())),
                ("revision".into(), Json::String(revision)),
            ]),
        ));
    }
    Ok(Json::Object(source))
}

/// Reads one entry of an `overrides` record (`"<target>" = { … }`) into its overrides.
fn lower_override(
    entry: &ast::RecordEntry,
    hook: &dyn ValueSyntax,
    spans: &mut Vec<(String, Span)>,
    first: usize,
) -> Result<Vec<Json>, LowerError> {
    let span = entry.span();
    let usage = "an override is `<target> = { <what> = <value>, … }`";
    let target_text = entry.name().ok_or_else(|| error(span, usage))?.text();
    let target = path_json(&target_text).ok_or_else(|| {
        error(
            span,
            format!("`{target_text}` is not a path such as \"box/rib@ribs[3]/clip\""),
        )
    })?;
    let Some(Expr::Record(record)) = entry.value() else {
        return Err(error(span, usage));
    };
    let mut when = None;
    let mut sets: Vec<(Json, Span)> = Vec::new();
    for item in record.entries() {
        let at = item.span();
        let (Some(word), Some(value)) = (item.name().map(|n| n.text()), item.value()) else {
            return Err(error(at, "expected `<what> = <value>`"));
        };
        let set = match word.as_str() {
            "when" => {
                if when.is_some() {
                    return Err(error(at, "`when` is given twice"));
                }
                when = Some(lower_field(
                    "when",
                    &value,
                    hook,
                    None,
                    "when",
                    &mut Vec::new(),
                )?);
                continue;
            }
            "replace" => Json::Object(vec![
                ("set".into(), Json::String("replace".into())),
                ("source".into(), lower_replace(&value)?),
            ]),
            "inputs" => {
                let Expr::Record(inputs) = &value else {
                    return Err(error(at, "expected `inputs = { <name> = <value>, … }`"));
                };
                for input in inputs.entries() {
                    let (Some(name), Some(value)) = (input.name(), input.value()) else {
                        return Err(error(input.span(), "expected `<name> = <value>`"));
                    };
                    sets.push((
                        Json::Object(vec![
                            ("set".into(), Json::String("input".into())),
                            ("name".into(), Json::String(name.text())),
                            (
                                "value".into(),
                                lower_field("value", &value, hook, None, "value", &mut Vec::new())?,
                            ),
                        ]),
                        input.span(),
                    ));
                }
                continue;
            }
            word => {
                let Some((key, tag, field)) = PLAIN_OVERRIDES.iter().find(|(k, _, _)| *k == word)
                else {
                    return Err(error(
                        at,
                        format!("`{word}` is not an override; see `overrides` in the CAD docs"),
                    ));
                };
                Json::Object(vec![
                    ("set".into(), Json::String((*tag).into())),
                    (
                        (*field).into(),
                        lower_field(key, &value, hook, None, key, &mut Vec::new())?,
                    ),
                ])
            }
        };
        sets.push((set, at));
    }
    if sets.is_empty() {
        return Err(error(span, "an override sets at least one override"));
    }
    let mut out = Vec::new();
    for (index, (set, at)) in sets.into_iter().enumerate() {
        spans.push((format!("overrides[{}]", first + index), at));
        let mut entry = vec![("target".to_string(), target.clone())];
        if let Some(when) = &when {
            entry.push(("when".into(), when.clone()));
        }
        entry.push(("set".into(), set));
        out.push(Json::Object(entry));
    }
    Ok(out)
}

/// Reads `instance <name> : <design> [= { … }]`. The design is a local name an import gives
/// (`bracket`) or a name in a namespace import (`lib.bracket`); [`resolve`] maps it through the
/// file's imports.
pub fn lower(
    statement: &ast::ValueStatement,
    hook: &dyn ValueSyntax,
) -> Result<BlockEntry, LowerError> {
    let span = statement.span();
    let form = "an occurrence is `instance <name> : <design> = { … }`, with the design imported";
    let name = statement.name().ok_or_else(|| error(span, form))?.text();
    let local = statement.type_text().ok_or_else(|| error(span, form))?;
    let segments: Vec<&str> = local.split('.').collect();
    if !segments.iter().all(|s| is_identifier(s)) || segments.len() > 2 {
        return Err(error(span, form));
    }
    let definition = Json::Object(vec![
        ("kind".to_string(), Json::String(String::new())),
        ("import".to_string(), Json::String(local)),
    ]);
    let source = Json::Object(vec![("definition".to_string(), definition)]);
    let mut fields = vec![("source".to_string(), source.clone())];
    let mut written = vec![("source".to_string(), source, span)];
    let mut spans = Vec::new();
    let value = statement.value();
    let head_end = value.as_ref().map_or(span.end, |v| v.span().start);
    let value_span = value.as_ref().map(|v| v.span());
    match &value {
        None => {}
        Some(Expr::Record(record)) => {
            let mut overrides: Vec<Json> = Vec::new();
            for entry in record.entries() {
                let at = entry.span();
                let (Some(key), Some(item)) = (entry.name().map(|n| n.text()), entry.value())
                else {
                    return Err(error(at, "expected `<field> = <value>`"));
                };
                if key == "overrides" {
                    let Expr::Record(targets) = &item else {
                        return Err(error(
                            at,
                            "overrides are `overrides = { <target> = { … }, … }`",
                        ));
                    };
                    for target in targets.entries() {
                        let read = lower_override(&target, hook, &mut spans, overrides.len())?;
                        overrides.extend(read);
                    }
                    written.push((
                        "overrides".into(),
                        Json::Array(overrides.clone()),
                        item.span(),
                    ));
                    spans.push(("overrides".into(), item.span()));
                    continue;
                }
                if key == "source" || key == "name" || fields.iter().any(|(k, _)| *k == key) {
                    return Err(error(at, format!("`{key}` cannot be set here")));
                }
                let lowered = lower_field(&key, &item, hook, None, &key, &mut spans)?;
                written.push((key.clone(), lowered.clone(), item.span()));
                fields.push((key, lowered));
            }
            if !overrides.is_empty() {
                fields.push(("overrides".into(), Json::Array(overrides)));
            }
        }
        Some(other) => {
            return Err(error(
                other.span(),
                "an instance's settings are a record: `= { <field> = <value> … }`",
            ))
        }
    }
    Ok(BlockEntry {
        word: "occurrence".into(),
        name: Some(name),
        fields,
        spans,
        written,
        head_end,
        value_span,
    })
}

/// The import a local name stands for: `bracket` (`import { bracket } from …`, or `as bracket`)
/// or `lib.bracket` (`import * as lib from …`). Gives `(kind, name, from, pin)`; the kind is
/// empty when the path is a folder.
pub fn imported(
    local: &str,
    imports: &[UseItem],
) -> Result<(String, String, String, Option<String>), String> {
    let found = match local.split_once('.') {
        Some((namespace, name)) => imports
            .iter()
            .find(|u| u.symbol.is_none() && u.alias.as_deref() == Some(namespace))
            .map(|u| {
                let kind = runmat_language::document::kind_of_path(&u.from).unwrap_or_default();
                (
                    kind.to_string(),
                    name.to_string(),
                    u.from.clone(),
                    u.revision.clone(),
                )
            }),
        None => imports
            .iter()
            .find(|u| {
                u.symbol.is_some()
                    && u.alias
                        .as_deref()
                        .or(u.symbol.as_ref().map(|(_, n)| n.as_str()))
                        == Some(local)
            })
            .and_then(|u| {
                let (kind, name) = u.symbol.clone()?;
                Some((kind, name, u.from.clone(), u.revision.clone()))
            }),
    };
    found.ok_or_else(|| match local.split_once('.') {
        Some((namespace, _)) => {
            format!("`{namespace}` is not imported: add `import * as {namespace} from \"<folder>\"`")
        }
        None => format!(
            "`{local}` is not imported: add `import {{ {local} }} from \"./{local}.part\"` (or the file that declares it)"
        ),
    })
}

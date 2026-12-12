//! Catalog commands on parts and assemblies, run from the canvas: each becomes a structured
//! model edit (`runmat_cad::syntax::edit`) written back as the smallest text change.
//!
//! The request is `{ command, values, selection }`: the catalog command ID, the running
//! command's values as the Desktop holds them (numbers in the field's unit, value edits,
//! selection lists of Outline IDs) and the selection it started from. The reply is
//! `{ ok: true, files: [{ path, text, edits, reprinted }], summary }` or
//! `{ ok: false, message, diagnostics }`, the same shape the circuit runtime returns.
//!
//! Parts: `part.extrude` (blind, mid-plane and through-all ends in one or two directions, add,
//! cut, intersect or a new body, sketch-plane or offset start, draft and thin walls),
//! `part.delete`, `part.suppress`, `part.unsuppress` (in the active configuration when
//! `values.configuration` names one), `part.move-up` and `part.move-down`; Properties and
//! configuration commands ([`configuration`]); `simulate.publish` ([`publish`]); `simulate.region`
//! ([`simulate`]); `simulate.fluid-volume` ([`fluid`]); Rename and the
//! rollback bar ([`history`]). While the model is rolled back, an added feature goes in at the
//! bar.
//! Sketches: `part.sketch` and the sketch tools ([`sketch`]).
//! Assemblies: delete, suppress, fix, insert, move, pattern and mate ([`assembly`]). Every
//! other part command that adds a feature is built by [`crate::features`] from
//! its values and picks ([`crate::picks`]); a command or option the model lacks says so.

pub(crate) mod assembly;
mod configuration;
mod fluid;
mod history;
pub(crate) mod item_swap;
pub(crate) mod part_items;
pub(crate) mod library;
mod manage;
mod material_import;
mod publish;
pub(crate) mod release;
mod simulate;
pub(crate) mod sketch;

use crate::runtime::Files;
use runmat_cad::model::{Feature, PartDocument};
use runmat_cad::syntax::edit::{edit_part, reorder_feature, EditFailure, SourceChange};
use runmat_cad::syntax::parse_part;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

#[derive(Clone, Debug, Default, Deserialize)]
pub struct EditRequest {
    pub command: String,
    #[serde(default)]
    pub values: Map<String, Value>,
    #[serde(default)]
    pub selection: Vec<String>,
    /// The feature an Edit reopened this command on (`feature:extrude1`): Confirm changes it in
    /// place, keeping its id and its place in the history, instead of adding a feature.
    #[serde(default)]
    pub replace: Option<String>,
}

/// An edit in UTF-16 offsets of the old text.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Utf16Edit {
    pub start: usize,
    pub end: usize,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FileChange {
    pub path: String,
    pub text: String,
    pub edits: Vec<Utf16Edit>,
    pub reprinted: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EditOutput {
    pub files: Vec<FileChange>,
    pub summary: String,
}

fn utf16(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    text[..at].encode_utf16().count()
}

fn file_change(path: &str, old: &str, change: SourceChange) -> FileChange {
    let mut edits: Vec<Utf16Edit> = change
        .edits
        .iter()
        .map(|e| Utf16Edit {
            start: utf16(old, e.span.start),
            end: utf16(old, e.span.end),
            text: e.text.clone(),
        })
        .collect();
    edits.sort_by_key(|e| (e.start, e.end));
    FileChange {
        path: path.to_owned(),
        text: change.source,
        edits,
        reprinted: change.reprinted,
    }
}

pub(crate) fn model(message: impl Into<String>) -> EditFailure {
    EditFailure::Model(message.into())
}

thread_local! {
    static UNHANDLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The answer of a dispatcher that has no handler for `command`. It also marks the call, so the
/// command registry (`runmat_design_tools::commands`) and its build check can tell a missing
/// handler from a refused edit ([`take_unhandled`]).
pub(crate) fn unhandled(command: &str) -> EditFailure {
    UNHANDLED.with(|u| u.set(true));
    model(format!("`{command}` has no handler for this file"))
}

/// Whether a dispatcher answered [`unhandled`] since the last call, clearing the mark.
pub fn take_unhandled() -> bool {
    UNHANDLED.with(|u| u.replace(false))
}

/// The feature an Outline ID names (`feature:body`, `sketch:s1`).
fn feature_of(id: &str) -> Option<&str> {
    id.strip_prefix("feature:")
        .or_else(|| id.strip_prefix("sketch:"))
}

/// The first free `{stem}{n}` among the part's features.
fn fresh_id(document: &PartDocument, stem: &str) -> String {
    (1..)
        .map(|n| format!("{stem}{n}"))
        .find(|id| !document.features.iter().any(|f| f.id.0 == *id))
        .expect("an unused name")
}

fn selected_features(request: &EditRequest) -> Vec<String> {
    request
        .selection
        .iter()
        .filter_map(|s| feature_of(s).map(str::to_owned))
        .collect()
}

fn part_edit(
    path: &str,
    text: &str,
    files: &Files,
    request: &EditRequest,
) -> Result<(SourceChange, String), EditFailure> {
    // Confirm on a command Edit reopened on an item that isn't a feature (a representation, a
    // publish, a configuration, a promoted part, an annotation view).
    if let Some(id) = request
        .replace
        .as_deref()
        .filter(|id| part_items::is_item(id))
    {
        return part_items::replace(path, text, request, id, |text, request| {
            part_edit(path, text, files, request)
        });
    }
    // Annotations first: a delete or property change on a selected annotation is theirs.
    if let Some(result) = crate::annotate::edit(path, text, request) {
        return result;
    }
    if let Some(result) = configuration::edit(path, text, request) {
        return result;
    }
    let selected = selected_features(request);
    let need_one = || -> Result<(), EditFailure> {
        if selected.is_empty() {
            Err(model("select a feature first"))
        } else {
            Ok(())
        }
    };
    let entities = sketch::selected_entities(&request.selection);
    match request.command.as_str() {
        "part.delete" if selected.is_empty() && !entities.is_empty() => {
            let mut summary = Vec::new();
            let change = edit_part(text, path, |document| {
                for (id, entity) in &entities {
                    let sketch = match document
                        .features
                        .iter_mut()
                        .find(|f| f.id.0 == *id)
                        .map(|f| &mut f.kind)
                    {
                        Some(runmat_cad::model::FeatureKind::Sketch(s)) => s,
                        _ => return Err(model(format!("the part has no sketch `{id}`"))),
                    };
                    sketch::delete_entities(sketch, std::slice::from_ref(entity))?;
                    summary.push(format!("{id}.{entity}"));
                }
                Ok(())
            })?;
            Ok((change, format!("Deleted {}", summary.join(", "))))
        }
        "part.delete"
            if selected.is_empty()
                && request.selection.iter().any(|id| {
                    id.starts_with("region:")
                        || id.starts_with("representation:")
                        || id.starts_with("part:")
                }) =>
        {
            // Regions, analysis representations and promoted parts, from their Outline rows. A
            // promoted part's body stays: only the part output goes.
            let ids = request.selection.clone();
            let change = edit_part(text, path, |document| {
                for id in &ids {
                    if let Some(name) = id.strip_prefix("region:") {
                        let at = document
                            .regions
                            .iter()
                            .position(|r| r.name.as_str() == name)
                            .ok_or_else(|| model(format!("the part has no region `{name}`")))?;
                        document.regions.remove(at);
                    } else if let Some(name) = id.strip_prefix("representation:") {
                        let at = document
                            .representations
                            .iter()
                            .position(|r| r.name == name)
                            .ok_or_else(|| {
                                model(format!("the part has no representation `{name}`"))
                            })?;
                        document.representations.remove(at);
                    } else if let Some(name) = id.strip_prefix("part:") {
                        let at = document
                            .parts
                            .iter()
                            .position(|p| p.name.as_str() == name)
                            .ok_or_else(|| model(format!("the file has no part `{name}`")))?;
                        document.parts.remove(at);
                    }
                }
                Ok(())
            })?;
            let names: Vec<&str> = ids
                .iter()
                .filter_map(|id| id.split_once(':').map(|(_, n)| n))
                .collect();
            Ok((change, format!("Deleted {}", names.join(", "))))
        }
        "part.delete" => {
            need_one()?;
            let change = edit_part(text, path, |document| {
                for id in &selected {
                    let at = document
                        .features
                        .iter()
                        .position(|f| f.id.0 == *id)
                        .ok_or_else(|| model(format!("the part has no feature `{id}`")))?;
                    // The bar after a deleted feature stays after the one before it.
                    if document.rollback_after.as_ref().is_some_and(|r| r.0 == *id) {
                        document.rollback_after =
                            at.checked_sub(1).map(|k| document.features[k].id.clone());
                    }
                    document.features.remove(at);
                }
                Ok(())
            })?;
            Ok((change, format!("Deleted {}", selected.join(", "))))
        }
        "part.suppress" | "part.unsuppress" => {
            need_one()?;
            let on = request.command == "part.suppress";
            // In the active configuration only, when one is active.
            let configuration = request.values.get("configuration").and_then(Value::as_str);
            let change = runmat_cad::syntax::configuration_edit::suppress_features(
                text,
                path,
                &selected,
                configuration,
                on,
            )?;
            let verb = if on { "Suppressed" } else { "Unsuppressed" };
            Ok((change, format!("{verb} {}", selected.join(", "))))
        }
        "part.move-up" | "part.move-down" => {
            need_one()?;
            let id = &selected[0];
            let parsed = parse_part(path, text);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            let at = document
                .features
                .iter()
                .position(|f| f.id.0 == *id)
                .ok_or_else(|| model(format!("the part has no feature `{id}`")))?;
            let names: Vec<&str> = document.features.iter().map(|f| f.id.0.as_str()).collect();
            // After the feature two up (or at the front), or after the next one.
            let after = if request.command == "part.move-up" {
                if at == 0 {
                    return Err(model(format!("`{id}` is first already")));
                }
                at.checked_sub(2).map(|k| names[k])
            } else {
                Some(
                    *names
                        .get(at + 1)
                        .ok_or_else(|| model(format!("`{id}` is last already")))?,
                )
            };
            let change = reorder_feature(text, path, id, after)?;
            Ok((change, format!("Moved {id}")))
        }
        "part.reorder" => {
            // The selected feature moves before or after the picked one (`values.anchor`).
            need_one()?;
            let id = &selected[0];
            let anchor = match request.values.get("anchor") {
                Some(Value::Array(a)) => a.first().and_then(Value::as_str),
                Some(v) => v.as_str(),
                None => None,
            }
            .map(|a| feature_of(a).unwrap_or(a).to_owned())
            .ok_or_else(|| model("pick the feature to place it beside"))?;
            if anchor == *id {
                return Err(model(format!("`{id}` can't move beside itself")));
            }
            let parsed = parse_part(path, text);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            let names: Vec<&str> = document
                .features
                .iter()
                .map(|f| f.id.0.as_str())
                .filter(|n| n != id)
                .collect();
            let at = names
                .iter()
                .position(|n| *n == anchor)
                .ok_or_else(|| model(format!("the part has no feature `{anchor}`")))?;
            let before = request.values.get("position").and_then(Value::as_str) != Some("after");
            let after = if before {
                at.checked_sub(1).map(|k| names[k])
            } else {
                Some(names[at])
            };
            let change = reorder_feature(text, path, id, after)?;
            let place = if before { "before" } else { "after" };
            Ok((change, format!("Moved {id} {place} {anchor}")))
        }
        "part.rollback-here" | "part.rollback-end" => history::rollback(path, text, request),
        "repair.repair" => crate::repairs::repair_part(path, text, files, &request.values),
        "simulate.region" => {
            let parsed = parse_part(path, text);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            simulate::region(
                path,
                text,
                &request.values,
                &request.selection,
                &crate::picks::Picks::new(&document, path, text),
            )
        }
        "simulate.fluid-volume" => {
            let parsed = parse_part(path, text);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            fluid::fluid_volume(
                path,
                text,
                files,
                &request.values,
                &crate::picks::Picks::new(&document, path, text),
            )
        }
        "simulate.defeature" | "simulate.representation" => {
            let kind = if request.command == "simulate.defeature" {
                "defeatured"
            } else {
                text_value(&request.values, "kind")
            };
            if kind == "full" {
                // The design itself: nothing to write; the Desktop draws it again.
                return Ok((
                    SourceChange {
                        source: text.to_owned(),
                        edits: Vec::new(),
                        reprinted: false,
                    },
                    "Showing the full design".to_owned(),
                ));
            }
            let parsed = parse_part(path, text);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            simulate::representation(
                path,
                text,
                &request.values,
                &crate::picks::Picks::new(&document, path, text),
                kind,
            )
        }
        "simulate.publish" => {
            let parsed = parse_part(path, text);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            publish::publish(
                path,
                text,
                &request.values,
                &crate::picks::Picks::new(&document, path, text),
            )
        }
        command => {
            // A command that adds a feature: its values and picks as the feature's model.
            let parsed = parse_part(path, text);
            let document = parsed
                .document
                .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
            if let Some(reason) = unmet_facet(command, &document) {
                return Err(model(reason));
            }
            let picks = crate::picks::Picks::new(&document, path, text);
            if let Some(id) = request.replace.as_deref() {
                return replace_feature(path, text, command, id, &request.values, &picks);
            }
            let values = sketch::with_selection(&request.values, &request.selection);
            if let Some(result) = sketch::sketch_edit(path, text, command, &values, &picks) {
                return result;
            }
            if let Some(result) = manage::edit(path, text, files, request, &picks) {
                return result;
            }
            if command == "direct.instant-3d" {
                if let Some(result) =
                    crate::direct_edits::instant_dimension(path, text, &values, &document)
                {
                    return result;
                }
            }
            // Extrude, revolve and sweep add one feature per profile picked; an offset Plane one
            // per plane counted.
            let Some(kinds) = crate::feature_form::lowered(command, &request.values, &picks)?
            else {
                return Err(unhandled(command));
            };
            let mut kinds: Vec<(&str, runmat_cad::model::FeatureKind)> = kinds
                .into_iter()
                .map(|(stem, kind)| {
                    serde_json::from_value(kind)
                        .map(|k| (stem, k))
                        .map_err(|e| model(format!("the {stem}: {e}")))
                })
                .collect::<Result<_, _>>()?;
            if kinds.len() != 1 {
                let mut added: Vec<String> = Vec::new();
                let change = edit_part(text, path, |document| {
                    for (stem, kind) in &kinds {
                        let id = fresh_id(document, stem);
                        document.features.push(Feature::new(&id, kind.clone()));
                        added.push(id);
                    }
                    Ok(())
                })?;
                return Ok((change, format!("Added {}", added.join(", "))));
            }
            let (stem, kind) = kinds.remove(0);
            let mut added = String::new();
            // A mate connector takes the form's Name: other files mate to it by that name.
            let named = match text_value(&request.values, "name").trim() {
                name if command == "part.mate-connector" && !name.is_empty() => {
                    Some(name.to_owned())
                }
                _ => None,
            };
            let change = edit_part(text, path, |document| {
                added = match &named {
                    Some(name) => {
                        let mut chars = name.chars();
                        let first = chars
                            .next()
                            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
                        if !first || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
                            return Err(model(format!("`{name}` isn't a name: use letters, digits and underscores, starting with a letter")));
                        }
                        if document.features.iter().any(|f| f.id.0 == name.as_str()) {
                            return Err(model(format!(
                                "the part already has a `{name}`; pick another name"
                            )));
                        }
                        name.clone()
                    }
                    None => fresh_id(document, stem),
                };
                document.features.push(Feature::new(&added, kind.clone()));
                Ok(())
            })?;
            Ok((change, format!("Added {added}")))
        }
    }
}

/// Confirm on a command an Edit reopened: the feature `id` takes what the form now makes, in
/// place, keeping its id, its place in the history and its suppression.
fn replace_feature(
    path: &str,
    text: &str,
    command: &str,
    id: &str,
    values: &Map<String, Value>,
    picks: &crate::picks::Picks,
) -> Result<(SourceChange, String), EditFailure> {
    let id = feature_of(id).unwrap_or(id).to_owned();
    let Some(mut kinds) = crate::feature_form::lowered(command, values, picks)? else {
        return Err(unhandled(command));
    };
    if kinds.len() != 1 {
        return Err(model(format!(
            "`{id}` is one feature: pick one profile for it, and add the others with a new command"
        )));
    }
    let (stem, mut kind) = kinds.remove(0);
    if let Some(old) = picks.document.features.iter().find(|f| f.id.0 == id) {
        if let Ok(old) = serde_json::to_value(&old.kind) {
            crate::feature_form::keep_names(&old, &mut kind);
        }
    }
    let kind: runmat_cad::model::FeatureKind =
        serde_json::from_value(kind).map_err(|e| model(format!("the {stem}: {e}")))?;
    let change = edit_part(text, path, |document| {
        let feature = document
            .features
            .iter_mut()
            .find(|f| f.id.0 == id)
            .ok_or_else(|| model(format!("the part has no feature `{id}`")))?;
        feature.kind = kind;
        Ok(())
    })?;
    Ok((change, format!("Edited {id}")))
}

fn text_value<'a>(values: &'a Map<String, Value>, id: &str) -> &'a str {
    values.get(id).and_then(Value::as_str).unwrap_or("")
}

/// Edit on an assembly item (`operation:cut1`, `envelope:service_space`, an explode step): the
/// command that made it, with the values that make it again ([`assembly::item_form`]).
pub fn assembly_item_form(
    path: &str,
    text: &str,
    files: &Files,
    id: &str,
) -> Result<crate::feature_form::Form, EditFailure> {
    assembly::item_form::form(path, text, files, id)
}

/// Edit on a drawing's annotation or table (`annotation:note`, `table:bom`): the command that
/// made it, with the values that make it again ([`crate::drawing_edits::reopen`]).
pub fn drawing_item_form(
    path: &str,
    text: &str,
    files: &Files,
    id: &str,
) -> Result<crate::feature_form::Form, EditFailure> {
    crate::drawing_edits::reopen::item_form(path, text, files, id)
}

/// Runs a catalog command on the part or assembly `path`.
/// `study.new` on a part or assembly: FEA's Simulation setup guide (`simulation_setup`) writes
/// the study, asking for the goal, supports, loads, material and acceptance limit, so the CAD
/// dispatcher writes no `.fea` of its own. The Desktop canvas starts that guide on the file; the
/// agent and the CLI get this reply, which names the guide to start.
fn study_handoff(path: &str) -> EditOutput {
    let name = path.rsplit('/').next().unwrap_or(path);
    EditOutput {
        files: Vec::new(),
        summary: format!(
            "New study on {name} is set up by the Simulation setup guide (simulation_setup): start it on {path}"
        ),
    }
}

/// Runs a catalog command on the part or assembly `path`. A command that writes a material on a
/// part (the material picker, structural members) also declares the material and imports it
/// ([`material_import`]).
pub fn edit(
    path: &str,
    text: &str,
    files: &Files,
    request: &EditRequest,
) -> Result<EditOutput, EditFailure> {
    material_import::edit(path, text, files, request, edit_file)
}

fn edit_file(
    path: &str,
    text: &str,
    files: &Files,
    request: &EditRequest,
) -> Result<EditOutput, EditFailure> {
    if request.command == "study.new" && (path.ends_with(".part") || path.ends_with(".assembly")) {
        return Ok(study_handoff(path));
    }
    // Results to .fea writes nothing either: it hands a dynamic study's joint loads to the same guide.
    if request.command == "motion.to-fea" && path.ends_with(".assembly") {
        return assembly::to_fea::handoff(path, text, files, &request.values, &request.selection);
    }
    // Confirm on a command Edit reopened on an annotation or a table of a drawing.
    if let (true, Some(id)) = (path.ends_with(".drawing"), request.replace.as_deref()) {
        if let Some(result) = crate::drawing_edits::reopen::replace(
            path,
            text,
            files,
            &request.command,
            &request.values,
            &request.selection,
            id,
        ) {
            let (changes, summary) = result?;
            return Ok(EditOutput {
                files: changes
                    .into_iter()
                    .map(|(p, old, change)| file_change(&p, &old, change))
                    .collect(),
                summary,
            });
        }
    }
    let (change, summary) = if path.ends_with(".drawing") {
        match request.command.as_str() {
            "drawing.auto" => crate::drawing::auto::auto(path, text, files, &request.values)?,
            other => match crate::drawing_views::view_edit(
                path,
                text,
                files,
                other,
                &request.values,
                &request.selection,
            ) {
                Some(result) => result?,
                None => match crate::drawing_edits::drawing_edit(
                    path,
                    text,
                    files,
                    other,
                    &request.values,
                    &request.selection,
                ) {
                    // Views, annotations and tables; tolerances and datums also change the part.
                    Some(result) => {
                        let (changes, summary) = result?;
                        return Ok(EditOutput {
                            files: changes
                                .into_iter()
                                .map(|(p, old, change)| file_change(&p, &old, change))
                                .collect(),
                            summary,
                        });
                    }
                    None => return Err(unhandled(other)),
                },
            },
        }
    } else if path.ends_with(".assembly") {
        let (change, summary, others) = assembly::edit(path, text, files, request)?;
        let mut out = vec![file_change(path, text, change)];
        out.extend(
            others
                .into_iter()
                .map(|(p, old, change)| file_change(&p, &old, change)),
        );
        return Ok(EditOutput {
            files: out,
            summary,
        });
    } else if let Some(result) = manage::settings::edit(path, text, files, request) {
        // The part's document settings, gauge and bend rule: they read the project's tables.
        result?
    } else if let Some(result) = library::edit(path, text, files, request) {
        // The profile and part libraries: they read the project's library folder, and saving a
        // profile writes a file there.
        let done = result?;
        let mut out: Vec<FileChange> = done
            .created
            .into_iter()
            .map(|(p, t)| {
                let change = SourceChange {
                    edits: vec![runmat_language::edit::TextEdit::replace(
                        runmat_types::Span { start: 0, end: 0 },
                        t.clone(),
                    )],
                    source: t,
                    reprinted: true,
                };
                file_change(&p, "", change)
            })
            .collect();
        if let Some(own) = done.own {
            let own = history::insert_at_bar(path, text, own)?;
            out.insert(0, file_change(path, text, own));
        }
        return Ok(EditOutput {
            files: out,
            summary: done.summary,
        });
    } else if request.command == "manage.split-to-files" {
        // New part files and an assembly beside this part, which stays as it is.
        let parsed = parse_part(path, text);
        let document = parsed
            .document
            .ok_or(EditFailure::Invalid(parsed.diagnostics))?;
        let (created, summary) = manage::split::split(path, text, files, request, &document)?;
        return Ok(EditOutput {
            files: created
                .into_iter()
                .map(|(p, old, change)| file_change(&p, &old, change))
                .collect(),
            summary,
        });
    } else if request.command == "manage.release" {
        // The part's text as its next released revision, in the release store beside it.
        let ((store, old, change), revision) = release::release(path, text, files)?;
        let name = path.rsplit('/').next().unwrap_or(path);
        return Ok(EditOutput {
            files: vec![file_change(&store, &old, change)],
            summary: format!("Released {name} as {revision}"),
        });
    } else if request.command == "repair.repair" {
        // Pins and publishes can change other files.
        let (changes, summary) =
            crate::repairs::repair_part_files(path, text, files, &request.values)?;
        return Ok(EditOutput {
            files: changes
                .into_iter()
                .map(|(p, old, change)| file_change(&p, &old, change))
                .collect(),
            summary,
        });
    } else if request.command == "part.rename"
        || (request.command == "part.set-property" && request.values.contains_key("name"))
    {
        // Properties' Name field renames through the same handler as Rename.
        let (change, summary, others) = history::rename(path, text, files, request)?;
        let mut out = vec![file_change(path, text, change)];
        out.extend(
            others
                .into_iter()
                .map(|(p, old, change)| file_change(&p, &old, change)),
        );
        return Ok(EditOutput {
            files: out,
            summary,
        });
    } else {
        let (change, summary) = part_edit(path, text, files, request)?;
        (history::insert_at_bar(path, text, change)?, summary)
    };
    // A command that writes nothing (Representation › Full) returns no file.
    let files = if change.edits.is_empty() && !change.reprinted && change.source == text {
        Vec::new()
    } else {
        vec![file_change(path, text, change)]
    };
    Ok(EditOutput { files, summary })
}

/// `edit` as JSON.
/// The reason `command` can't run on this part, when its catalog enablement needs sheet metal
/// and the part has none. The Desktop greys such a command out; the agent and the CLI get the
/// same reason here, before anything is written. (Weldment joint commands also work on plain
/// bodies, so their facet isn't enforced here.)
fn unmet_facet(command: &str, document: &PartDocument) -> Option<String> {
    use runmat_cad::commands::{Facet, Predicate};
    use runmat_cad::model::FeatureKind;
    use std::sync::OnceLock;
    static CATALOG: OnceLock<runmat_cad::commands::Catalog> = OnceLock::new();
    let catalog = CATALOG.get_or_init(runmat_cad::commands::catalog);
    let descriptor = catalog.command(command)?;
    fn needed(p: &Predicate, out: &mut Vec<(Facet, String)>) {
        match p {
            Predicate::Has { facet, reason } => out.push((*facet, reason.clone())),
            Predicate::All { all } => all.iter().for_each(|q| needed(q, out)),
            _ => {}
        }
    }
    let mut facets = Vec::new();
    needed(&descriptor.enabled, &mut facets);
    facets.into_iter().find_map(|(facet, reason)| {
        let has = match facet {
            Facet::SheetMetal => document
                .features
                .iter()
                .any(|f| matches!(f.kind, FeatureKind::SheetMetal(_))),
            _ => true,
        };
        (!has).then_some(reason)
    })
}

pub fn edit_json(path: &str, text: &str, files: &Files, request: &str) -> String {
    let request: EditRequest = match serde_json::from_str(request) {
        Ok(r) => r,
        Err(e) => return json!({ "ok": false, "message": format!("the edit request isn't valid: {e}"), "diagnostics": [] }).to_string(),
    };
    match edit(path, text, files, &request) {
        Ok(out) => json!({ "ok": true, "files": out.files, "summary": out.summary }).to_string(),
        Err(failure) => {
            let diagnostics: Vec<Value> = match &failure {
                EditFailure::Invalid(d) => d
                    .iter()
                    .map(|d| json!({ "path": path, "start": utf16(text, d.span.start), "end": utf16(text, d.span.end), "severity": "error", "message": d.message }))
                    .collect(),
                _ => Vec::new(),
            };
            json!({ "ok": false, "message": failure.to_string(), "diagnostics": diagnostics })
                .to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::compile_assembly;

    const PLATE: &str = "part plate {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [40 mm, 0 mm])\n        l2 = line(start = [40 mm, 0 mm], end = [40 mm, 20 mm])\n        l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])\n        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n    }\n}\n";

    fn run(path: &str, text: &str, request: Value) -> Value {
        serde_json::from_str(&edit_json(path, text, &Files::new(), &request.to_string())).unwrap()
    }

    #[test]
    fn new_study_on_a_part_or_assembly_hands_off_to_simulation_setup() {
        for path in ["/p/plate.part", "/p/frame.assembly"] {
            let out = run(
                path,
                PLATE,
                json!({ "command": "study.new", "values": { "physics": "structural" } }),
            );
            assert_eq!(out["ok"], true, "{out}");
            assert_eq!(
                out["files"],
                json!([]),
                "the CAD dispatcher writes no study"
            );
            let summary = out["summary"].as_str().unwrap();
            assert!(
                summary.contains("Simulation setup guide (simulation_setup)"),
                "{summary}"
            );
            assert!(
                summary.ends_with(&format!("start it on {path}")),
                "{summary}"
            );
        }
    }

    #[test]
    fn extrude_from_the_canvas_writes_one_statement_and_compiles() {
        let out = run(
            "/p/plate.part",
            PLATE,
            json!({ "command": "part.extrude", "values": { "profile": ["feature:s1"], "op": "new", "end": "blind", "distance": 12.5 } }),
        );
        assert_eq!(out["ok"], true, "{out}");
        let file = &out["files"][0];
        let new = file["text"].as_str().unwrap();
        assert!(new.contains("feature extrude1 = extrude("), "{new}");
        assert!(new.contains("12.5 mm"), "{new}");
        assert_eq!(file["reprinted"], false);
        // A minimal edit: one insertion, the sketch untouched.
        let edits = file["edits"].as_array().unwrap();
        assert_eq!(edits.len(), 1, "{edits:?}");
        assert_eq!(edits[0]["start"], edits[0]["end"]);
        assert!(new.starts_with(&PLATE[..PLATE.rfind('}').unwrap() - 1]));
        // The new text compiles to a body.
        let compiled: Value = serde_json::from_str(&crate::runtime::compile_json(
            "/p/plate.part",
            new,
            &Files::new(),
        ))
        .unwrap();
        assert!(!compiled["display"]["data"]["bodies"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(new.contains("feature extrude1"));
        // A second extrude takes the next name; a value edit carries its expression.
        let again = run(
            "/p/plate.part",
            new,
            json!({ "command": "part.extrude", "values": { "profile": ["feature:s1"], "op": "add", "end": "mid_plane", "distance": { "kind": "value", "value": { "form": "quantity", "value": 3, "unit": "mm" }, "text": "3 mm", "scope": { "scope": "all" } } } }),
        );
        assert_eq!(again["ok"], true, "{again}");
        assert!(again["files"][0]["text"]
            .as_str()
            .unwrap()
            .contains("feature extrude2"));
    }

    #[test]
    fn suppress_delete_and_reorder_edit_the_history() {
        let with = run(
            "/p/plate.part",
            PLATE,
            json!({ "command": "part.extrude", "values": { "profile": ["feature:s1"], "distance": 5 } }),
        );
        let text = with["files"][0]["text"].as_str().unwrap().to_owned();
        let suppressed = run(
            "/p/plate.part",
            &text,
            json!({ "command": "part.suppress", "selection": ["feature:extrude1"] }),
        );
        assert_eq!(suppressed["ok"], true, "{suppressed}");
        assert_ne!(suppressed["files"][0]["text"].as_str().unwrap(), text);
        let up = run(
            "/p/plate.part",
            &text,
            json!({ "command": "part.move-up", "selection": ["feature:extrude1"] }),
        );
        assert_eq!(up["ok"], true, "{up}");
        let moved = up["files"][0]["text"].as_str().unwrap();
        assert!(moved.find("feature extrude1").unwrap() < moved.find("sketch s1").unwrap());
        let deleted = run(
            "/p/plate.part",
            &text,
            json!({ "command": "part.delete", "selection": ["feature:extrude1"] }),
        );
        assert_eq!(deleted["ok"], true, "{deleted}");
        assert!(!deleted["files"][0]["text"]
            .as_str()
            .unwrap()
            .contains("extrude1"));
    }

    #[test]
    fn edits_it_cant_make_say_why() {
        let none = run(
            "/p/plate.part",
            PLATE,
            json!({ "command": "part.extrude", "values": { "distance": 5 } }),
        );
        assert_eq!(none["ok"], false);
        assert!(none["message"].as_str().unwrap().contains("sketch"));
        let face = run(
            "/p/plate.part",
            PLATE,
            json!({ "command": "part.extrude", "values": { "profile": ["feature:s1"], "end": "up_to_face" } }),
        );
        assert_eq!(face["ok"], false);
        // An end that names geometry asks for the pick.
        assert!(
            face["message"]
                .as_str()
                .unwrap()
                .contains("pick what the extrude goes up to"),
            "{face}"
        );
        let bad = run(
            "/p/plate.part",
            "part {",
            json!({ "command": "part.delete", "selection": ["feature:x"] }),
        );
        assert_eq!(bad["ok"], false);
    }

    #[test]
    fn assembly_components_delete_and_suppress_by_their_outline_ids() {
        let assembly = "import { plate } from \".\"\n\nassembly rig {\n    instance a : plate\n    instance b : plate = {\n        placement = offset(translation = [100 mm, 0 mm, 0 mm])\n    }\n}\n";
        let files: Files = [("/p/plate.part".to_owned(), PLATE.to_owned())].into();
        let (index, _, _) = compile_assembly("/p/rig.assembly", assembly, &files).unwrap();
        let b = index["occurrences"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["path"] == "b")
            .unwrap()["uuid"]
            .as_str()
            .unwrap()
            .to_owned();
        let req = |command: &str| {
            json!({ "command": command, "selection": [format!("occurrence:{b}")] }).to_string()
        };
        let out: Value = serde_json::from_str(&edit_json(
            "/p/rig.assembly",
            assembly,
            &files,
            &req("assembly.delete"),
        ))
        .unwrap();
        assert_eq!(out["ok"], true, "{out}");
        let text = out["files"][0]["text"].as_str().unwrap();
        assert!(
            text.contains("instance a : plate") && !text.contains("instance b"),
            "{text}"
        );
        let out: Value = serde_json::from_str(&edit_json(
            "/p/rig.assembly",
            assembly,
            &files,
            &req("assembly.suppress"),
        ))
        .unwrap();
        assert_eq!(out["ok"], true, "{out}");
        assert!(
            out["files"][0]["text"]
                .as_str()
                .unwrap()
                .contains("suppressed"),
            "{out}"
        );
    }
}

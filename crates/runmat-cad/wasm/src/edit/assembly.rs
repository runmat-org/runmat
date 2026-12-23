//! Assembly catalog commands from the canvas, as structured edits of the assembly document
//! written back as the smallest text change.
//!
//! - `assembly.delete`, `assembly.suppress`, `assembly.fix`: on the selected components.
//! - `assembly.insert`: a part, assembly or circuit board as a new component ([`place`]).
//! - `assembly.move`: the triad's translation and rotation added to the components' placement.
//! - `assembly.pattern`: a linear or circular component pattern.
//! - `assembly.mate`: coincident, concentric, distance, angle, parallel, perpendicular and
//!   tangent mates (and the connector-based joints) between faces, edges or whole components,
//!   each pick becoming a mate connector on its component ([`mate`], [`frames`]).
//! - `assembly.flip-mate`, `assembly.edit-mate`, `assembly.smart-mate`: mates that exist and
//!   the smart mate ([`mate_edits`]).
//! - `assembly.copy-with-mates`: components copied with their connectors and mates, each mate to
//!   an outside reference taking the next picked new reference ([`copy`]).
//! - `assembly.replace`, `assembly.subassembly`, `assembly.new-part`, `assembly.skeleton`:
//!   structure ([`structure`]).
//! - `assembly.sketch` and the `sketch.*` tools: sketches in the assembly ([`sketch`]).
//! - `assembly.feature`: a cut, holes or a weld bead through components ([`operation`]).
//! - `assembly.envelope`: a reserved box of space fitted round components, and Delete on its row
//!   ([`envelopes`]).
//! - `assembly.contacts`: contact regions between touching faces of components, whether each is
//!   bonded, and Delete on its row ([`contacts`]).
//! - `assembly.options-effectivity`, `assembly.options`: option axes, the serial range their
//!   values apply in and the values shown, and Delete on an option's row ([`product_options`]).
//! - `assembly.set-property`: Fixed, Flexible, Reference, Representation or Configuration of
//!   the selected components, from Properties ([`properties`]).
//! - `assembly.document-settings`: the units its readouts use ([`settings`]).
//! - `assembly.release`, `assembly.update-pins`: the components' files released as revisions,
//!   and the components pinned to their latest release or set to follow the live file ([`pins`]).
//! - `assembly.representation`: the components' representation (full, or envelope: drawn and
//!   checked as their box).
//! - `assembly.mate-connector`: a named connector on a pick, and Delete on its row
//!   ([`connector`]).
//! - `assembly.publish`: a connector or component published by name, and Delete on its row
//!   ([`publishes`]).
//! - `explode.new`, `explode.step`, `explode.radial`, `explode.lines`: exploded views, their
//!   steps and trail lines ([`explode`]).
//!
//! Picks are Outline IDs: `occurrence:<uuid>` for a component;
//! `occurrence:<uuid>/face:<body>:<face>`, `occurrence:<uuid>/edge:<body>:<edge>` or
//! `occurrence:<uuid>/vertex:<body>:<vertex>` for a face, edge or vertex of one, indexed into the
//! compiled display of its definition; `occurrence:<uuid>/datum:<feature>` for one of its part's
//! datum planes, axes, points, frames or mate connectors; `connector:<name>` for a connector
//! the assembly declares.

pub(crate) mod anchors;
mod configurations;
mod configure;
mod connector;
mod contacts;
mod copy;
mod envelopes;
mod explode;
pub(crate) mod frames;
mod drag;
pub(crate) mod item_form;
mod mate;
mod mate_edits;
mod mirror;
mod motion;
pub(super) mod to_fea;
mod operation;
mod path_picks;
mod pins;
mod place;
mod product_options;
mod properties;
mod publishes;
mod settings;
mod sketch;
mod structure;
mod use_edges;
#[cfg(test)]
mod anchors_tests;
#[cfg(test)]
mod configure_tests;
#[cfg(test)]
mod configurations_tests;
#[cfg(test)]
mod connector_tests;
#[cfg(test)]
mod contacts_tests;
#[cfg(test)]
mod copy_tests;
#[cfg(test)]
mod pins_tests;
#[cfg(test)]
mod product_options_tests;
#[cfg(test)]
mod operation_tests;
#[cfg(test)]
mod envelopes_tests;
#[cfg(test)]
mod explode_tests;
#[cfg(test)]
mod item_form_tests;
#[cfg(test)]
mod skeleton_tests;
#[cfg(test)]
mod drag_tests;
#[cfg(test)]
mod motion_tests;
#[cfg(test)]
mod to_fea_tests;
#[cfg(test)]
mod explode_auto_tests;
#[cfg(test)]
mod sketch_tests;
#[cfg(test)]
mod representation_tests;
#[cfg(test)]
mod structure_tests;
#[cfg(test)]
mod tests;

use super::{model, text_value, EditRequest};
use crate::runtime::{compile_assembly, Files};
use runmat_cad::assembly::model::AssemblyDocument;
use runmat_cad::syntax::edit::{diff_source_in, EditFailure, SourceChange};
use runmat_cad::syntax::{parse_assembly_in, print_assembly, ASSEMBLY};
use runmat_language::edit::TextEdit;
use runmat_types::Span;
use serde_json::{json, Value};

/// The compiled assembly an edit reads picks against: occurrence rows (uuid, path) and the
/// display (prototypes with their faces and edges, occurrence transforms).
pub(super) struct Compiled {
    rows: Vec<Value>,
    /// The top assembly's mate connectors as the compile resolved them, frames in assembly
    /// coordinates.
    connectors: Vec<Value>,
    display: Value,
    /// The files the assembly compiled from: the parts whose publishes connectors read.
    files: Files,
}

impl Compiled {
    fn new(path: &str, text: &str, files: &Files) -> Result<Self, EditFailure> {
        let (index, display, _) = compile_assembly(path, text, files)
            .map_err(|_| model("the assembly doesn't compile"))?;
        Ok(Self {
            rows: index["occurrences"].as_array().cloned().unwrap_or_default(),
            connectors: index["connectors"].as_array().cloned().unwrap_or_default(),
            display,
            files: files.clone(),
        })
    }

    /// The Z axis of mate connector `name` in assembly coordinates, as the compile resolved its
    /// frame (whatever rotation its anchor is written with).
    fn connector_z(&self, name: &str) -> Option<[f64; 3]> {
        let z = &self
            .connectors
            .iter()
            .find(|c| c["name"].as_str() == Some(name))?["frame"][2];
        let z = [0, 1, 2].map(|i| z[i].as_f64());
        Some([z[0]?, z[1]?, z[2]?])
    }

    /// The display occurrence of top-level component `name`: its prototype and transform.
    fn placed_named(&self, name: &str) -> Option<(usize, Vec<f64>)> {
        let uuid = self
            .rows
            .iter()
            .find(|r| r["path"].as_str() == Some(name))?["uuid"]
            .as_str()?;
        self.placed(uuid)
    }

    /// The frame prototype `prototype`'s part publishes as `name`, in the part's coordinates:
    /// a face, edge or vertex (found in the display by its reference) or a datum.
    fn published_frame(&self, prototype: usize, name: &str) -> Option<frames::Frame> {
        use runmat_cad::model::datum::DatumRef;
        use runmat_cad::model::items::PublishTarget;
        use runmat_cad::refs::{Reference, TopoKind};
        let file = self.prototype_file(prototype)?;
        let text = self.files.get(&file)?;
        let document = runmat_cad::syntax::parse_part(&file, text).document?;
        let entry = document
            .publishes
            .iter()
            .find(|p| p.name.as_str() == name)?;
        match &entry.target {
            PublishTarget::Datum {
                datum: DatumRef::Feature { feature },
            } => self
                .reference(prototype, &feature.0)
                .and_then(frames::datum_frame),
            PublishTarget::Entities { kind, references } if references.len() == 1 => {
                let (list, frame): (&str, fn(&Value) -> Option<frames::Frame>) = match kind {
                    TopoKind::Face => ("faces", frames::face_frame),
                    TopoKind::Edge => ("edges", frames::edge_frame),
                    TopoKind::Vertex => ("vertices", frames::vertex_frame),
                    _ => return None,
                };
                let picks = crate::picks::Picks::new(&document, &file, text);
                let same = |e: &&Value| {
                    e["reference"]
                        .as_str()
                        .and_then(|r| picks.reference(r).ok())
                        .and_then(|v| serde_json::from_value::<Reference>(v).ok())
                        .is_some_and(|r| r == references[0])
                };
                let bodies = self.display["prototypes"][prototype]["part"]["bodies"].as_array()?;
                bodies
                    .iter()
                    .flat_map(|b| b[list].as_array().into_iter().flatten())
                    .find(same)
                    .and_then(frame)
            }
            _ => None,
        }
    }

    /// The authored name of the top-level component `uuid` names.
    fn occurrence_name(&self, uuid: &str) -> Result<String, EditFailure> {
        let row = self
            .rows
            .iter()
            .find(|r| r["uuid"].as_str() == Some(uuid))
            .ok_or_else(|| model("the selected component isn't in this assembly any more"))?;
        let path = row["path"].as_str().unwrap_or_default();
        if path.contains('/') {
            return Err(model(format!(
                "`{path}` is inside a sub-assembly; open that assembly to change it"
            )));
        }
        Ok(path.to_owned())
    }

    /// The display occurrence `uuid` names: its prototype index and world transform.
    fn placed(&self, uuid: &str) -> Option<(usize, Vec<f64>)> {
        self.display["occurrences"]
            .as_array()?
            .iter()
            .find(|o| o["uuid"].as_str() == Some(uuid))
            .map(|o| {
                let prototype = o["prototype"].as_u64().unwrap_or(0) as usize;
                let transform = o["transform"]
                    .as_array()
                    .map(|t| t.iter().filter_map(Value::as_f64).collect())
                    .unwrap_or_default();
                (prototype, transform)
            })
    }

    /// The design file prototype `prototype` is made from.
    fn prototype_file(&self, prototype: usize) -> Option<String> {
        self.display["prototypes"][prototype]["file"]
            .as_str()
            .map(str::to_owned)
    }

    /// The drawn reference `feature` (a datum or mate connector) of prototype `prototype`'s part.
    fn reference(&self, prototype: usize, feature: &str) -> Option<&Value> {
        self.display["prototypes"][prototype]["part"]["references"]
            .as_array()?
            .iter()
            .find(|r| r["id"].as_str() == Some(feature))
    }

    /// The compiled assembly's display (bodies, sketches).
    fn display(&self) -> &Value {
        &self.display
    }

    /// A body of prototype `prototype`'s part display.
    fn body(&self, prototype: usize, body: usize) -> Option<&Value> {
        self.display["prototypes"][prototype]["part"]["bodies"]
            .as_array()?
            .iter()
            .find(|b| b["index"].as_u64() == Some(body as u64))
    }
}

/// A pick split into its component and, for a face or edge pick, the entity on it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Pick {
    pub uuid: String,
    pub entity: Option<Entity>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Entity {
    Face {
        body: usize,
        face: usize,
    },
    Edge {
        body: usize,
        edge: usize,
    },
    Vertex {
        body: usize,
        vertex: usize,
    },
    /// A datum plane, axis, point, frame or mate connector of the part, by feature id.
    Datum {
        feature: String,
    },
}

pub(super) fn parse_pick(id: &str) -> Option<Pick> {
    let rest = id.strip_prefix("occurrence:")?;
    let (uuid, entity) = match rest.split_once('/') {
        None => (rest, None),
        Some((uuid, tail)) => {
            let (kind, at) = tail.split_once(':')?;
            if kind == "datum" {
                return (!at.is_empty()).then(|| Pick {
                    uuid: uuid.to_owned(),
                    entity: Some(Entity::Datum {
                        feature: at.to_owned(),
                    }),
                });
            }
            let (body, index) = at.split_once(':')?;
            let (body, index) = (body.parse().ok()?, index.parse().ok()?);
            let entity = match kind {
                "face" => Entity::Face { body, face: index },
                "edge" => Entity::Edge { body, edge: index },
                "vertex" => Entity::Vertex {
                    body,
                    vertex: index,
                },
                _ => return None,
            };
            (uuid, Some(entity))
        }
    };
    Some(Pick {
        uuid: uuid.to_owned(),
        entity,
    })
}

/// The selected components' names (the command's `components` picks, else the selection).
fn selected_names(compiled: &Compiled, request: &EditRequest) -> Result<Vec<String>, EditFailure> {
    let mut ids = crate::features::picks_of(&request.values, "components");
    if ids.is_empty() {
        ids = request.selection.clone();
    }
    let mut names = Vec::new();
    for pick in ids.iter().filter_map(|id| parse_pick(id)) {
        let name = compiled.occurrence_name(&pick.uuid)?;
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if names.is_empty() {
        return Err(model("select a component first"));
    }
    Ok(names)
}

/// `assembly.representation`: sets the components' representation (`full` writes none, the
/// default). Only [`Representation::OFFERED`] ones: the others have no engine yet.
///
/// [`Representation::OFFERED`]: runmat_cad::assembly::model::Representation::OFFERED
fn representation(
    document: &mut AssemblyDocument,
    names: &[String],
    key: &str,
) -> Result<String, EditFailure> {
    use runmat_cad::assembly::model::Representation;
    let key = if key.is_empty() { "full" } else { key };
    let chosen = Representation::from_key(key)
        .filter(|r| Representation::OFFERED.contains(r))
        .ok_or_else(|| {
            model(format!(
                "`{key}` isn't a representation a component can take; choose {}",
                Representation::OFFERED
                    .map(|r| format!("`{}`", r.key()))
                    .join(" or ")
            ))
        })?;
    for name in names {
        let at = find(document, name)?;
        document.occurrences[at].representation =
            (chosen != Representation::Full).then_some(chosen);
    }
    Ok(format!(
        "Representation of {}: {}",
        names.join(", "),
        chosen.label()
    ))
}

/// A part analysis representation (`defeatured`, `midsurface`, `beam`) needs the component's
/// part to declare one of that kind; anything else passes.
fn declared_representations(
    compiled: &Compiled,
    files: &Files,
    names: &[String],
    key: &str,
) -> Result<(), EditFailure> {
    use runmat_cad::assembly::model::Representation;
    use runmat_cad::model::PartRepresentation;
    let Some(kind) =
        Representation::from_key(key).filter(|r| PartRepresentation::KINDS.contains(r))
    else {
        return Ok(());
    };
    for name in names {
        let Some(file) = compiled
            .rows
            .iter()
            .find(|r| r["path"].as_str() == Some(name.as_str()))
            .and_then(|r| r["definition"]["file"].as_str())
        else {
            continue;
        };
        let Some((path, text)) = files.iter().find(|(p, _)| {
            p.as_str() == file || p.ends_with(&format!("/{}", file.trim_start_matches("./")))
        }) else {
            continue;
        };
        if !path.ends_with(".part") {
            return Err(model(format!(
                "`{name}` isn't a part: a {} representation is a part's",
                kind.label().to_lowercase()
            )));
        }
        let declared = runmat_cad::syntax::parse_part(path, text)
            .document
            .is_some_and(|d| d.representations.iter().any(|r| r.kind == kind));
        if !declared {
            return Err(model(format!(
                "`{path}` declares no {} representation: add one in the part with Simulate › Representation",
                kind.key()
            )));
        }
    }
    Ok(())
}

fn find(document: &AssemblyDocument, name: &str) -> Result<usize, EditFailure> {
    document
        .occurrences
        .iter()
        .position(|o| o.name == name)
        .ok_or_else(|| model(format!("the assembly has no component `{name}`")))
}

/// After components `names` are deleted: the connectors on them (when no alternative of that
/// name is left) and the mates that join those connectors go too, so nothing is left pointing at
/// a component that is gone. Returns the summary's tail naming what went with them.
fn drop_dangling(document: &mut AssemblyDocument, names: &[String]) -> String {
    let gone: Vec<&String> = names
        .iter()
        .filter(|n| !document.occurrences.iter().any(|o| &o.name == *n))
        .collect();
    let connectors: Vec<String> = document
        .connectors
        .iter()
        .filter(|c| {
            c.occurrence
                .0
                .first()
                .is_some_and(|s| gone.contains(&&s.name))
        })
        .map(|c| c.name.clone())
        .collect();
    document
        .connectors
        .retain(|c| !connectors.contains(&c.name));
    let mates: Vec<String> = document
        .mates
        .iter()
        .filter(|m| connectors.contains(&m.a) || connectors.contains(&m.b))
        .map(|m| m.name.clone())
        .collect();
    document.mates.retain(|m| !mates.contains(&m.name));
    let with: Vec<String> = mates.into_iter().chain(connectors).collect();
    if with.is_empty() {
        String::new()
    } else {
        format!(" with {}", with.join(", "))
    }
}

/// Component `occurrence`, which must carry override `index`.
fn override_owner<'a>(
    document: &'a mut AssemblyDocument,
    occurrence: &str,
    index: usize,
) -> Result<&'a mut runmat_cad::assembly::Occurrence, EditFailure> {
    let o = document
        .occurrences
        .iter_mut()
        .find(|o| o.name == occurrence)
        .ok_or_else(|| model(format!("the assembly has no component `{occurrence}`")))?;
    if index >= o.overrides.len() {
        return Err(model(format!("{occurrence} has no override {index}")));
    }
    Ok(o)
}

/// Applies repair `values.repair` (an index, 0 when absent; `values.candidate` picks a
/// retarget's target) of the assembly's diagnostic
/// `values.diagnostic` (its id). This file's own repairs change `document`; pins and publishes
/// of other files come back as their changes ([`crate::xref_repairs`]).
fn repair(
    path: &str,
    text: &str,
    files: &Files,
    document: &mut AssemblyDocument,
    values: &serde_json::Map<String, serde_json::Value>,
    others: &mut Vec<crate::xref_repairs::FileEdit>,
) -> Result<String, EditFailure> {
    use runmat_cad::diagnostics::Repair;
    let number = |id: &str| {
        values
            .get(id)
            .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
            .map(|v| v as usize)
    };
    let id = number("diagnostic").ok_or_else(|| model("name the problem to repair"))?;
    let at = number("repair").unwrap_or(0);
    let (index, _, _) = crate::runtime::compile_assembly(path, text, files)
        .map_err(|_| model("the assembly doesn't compile; fix the source first"))?;
    let diagnostic = index["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|d| d["id"].as_u64() == Some(id as u64))
        .ok_or_else(|| model("that problem is gone; the assembly changed since it was reported"))?;
    let repair: Repair = serde_json::from_value(diagnostic["repairs"][at].clone())
        .map_err(|_| model("that problem has no such repair"))?;
    match repair {
        Repair::SuppressMate { assembly, mate } if assembly.0 == path => {
            let found = document
                .mates
                .iter_mut()
                .find(|m| m.name == mate)
                .ok_or_else(|| model(format!("the assembly has no mate `{mate}`")))?;
            found.suppressed = true;
            Ok(format!("Suppressed mate {mate}"))
        }
        Repair::RemoveOverride {
            assembly,
            occurrence,
            index,
        } if assembly.0 == path => {
            let o = override_owner(document, &occurrence, index)?;
            o.overrides.remove(index);
            Ok(format!("Removed override {index} of {occurrence}"))
        }
        Repair::RetargetOverride {
            assembly,
            occurrence,
            index,
            candidates,
        } if assembly.0 == path => {
            let candidate = number("candidate").unwrap_or(0);
            let target = candidates.get(candidate).cloned().ok_or_else(|| {
                model(format!(
                    "the repair offers {} targets; choose one of them",
                    candidates.len()
                ))
            })?;
            let o = override_owner(document, &occurrence, index)?;
            o.overrides[index].target = target.clone();
            Ok(format!(
                "Pointed override {index} of {occurrence} at {target}"
            ))
        }
        Repair::PinOccurrence {
            assembly,
            occurrence,
            revision,
        } if assembly.0 == path => {
            let o = document
                .occurrences
                .iter_mut()
                .find(|o| o.name == occurrence)
                .ok_or_else(|| model(format!("the assembly has no component `{occurrence}`")))?;
            o.source.context = runmat_cad::refs::XrefContext::Pinned {
                revision: revision.clone(),
            };
            Ok(format!("Pinned {occurrence} to revision {revision}"))
        }
        Repair::SuppressMate { assembly, .. }
        | Repair::RemoveOverride { assembly, .. }
        | Repair::RetargetOverride { assembly, .. } => Err(model(format!(
            "this repair edits {}; open it to apply",
            assembly.0
        ))),
        other => match crate::xref_repairs::apply(path, text, files, &other)? {
            Some((changes, summary)) => {
                others.extend(changes);
                Ok(summary)
            }
            None => Err(model(format!(
                "`{other:?}` is applied in the source editor: edit the line it names"
            ))),
        },
    }
}

pub(super) fn edit(
    path: &str,
    text: &str,
    files: &Files,
    request: &EditRequest,
) -> Result<(SourceChange, String, Vec<crate::xref_repairs::FileEdit>), EditFailure> {
    let scope = crate::runtime::module_scope(path, text, files);
    let mut others = Vec::new();
    let parsed = parse_assembly_in(path, text, &scope);
    let (Some(mut document), true) = (parsed.document, parsed.diagnostics.is_empty()) else {
        return Err(EditFailure::Invalid(parsed.diagnostics));
    };
    let compiled = Compiled::new(path, text, files)?;
    let mut publisher = anchors::Publisher::new(files);
    let summary = match request.replace.as_deref() {
        // Confirm on a command Edit reopened on an item: it runs with the item selected, and
        // what it added takes the item's place ([`item_form::swap`]).
        // A component reopens in Insert: the component it places takes the old one's place and name.
        Some(id) if id.starts_with("occurrence:") && request.command == "assembly.insert" => {
            let name = compiled.occurrence_name(&id["occurrence:".len()..])?;
            let before = document.occurrences.len();
            let mut request = request.clone();
            request.values.insert("quantity".into(), json!(1));
            run(
                path,
                text,
                files,
                &compiled,
                &mut publisher,
                &mut others,
                &mut document,
                &request,
            )?;
            place::replace_inserted(&mut document, &name, before)?;
            format!("Changed {name}")
        }
        Some(id) if !id.starts_with("feature:") => {
            let before = document.clone();
            let request = item_form::with_item(request, id);
            let summary = run(
                path,
                text,
                files,
                &compiled,
                &mut publisher,
                &mut others,
                &mut document,
                &request,
            )?;
            item_form::swap(
                &before,
                &mut document,
                id,
                text_value(&request.values, "name").into(),
            )?;
            summary
        }
        _ => run(
            path,
            text,
            files,
            &compiled,
            &mut publisher,
            &mut others,
            &mut document,
            request,
        )?,
    };
    publisher.finish(&mut others)?;
    // The minimal diff can't yet place every occurrence statement (one with a body block):
    // then the file is reprinted whole and the change says so.
    // Files the command creates (a new part or subassembly) are in scope for the read-back.
    let scope = if others.iter().any(|(_, old, _)| old.is_empty()) {
        let mut with = files.clone();
        with.extend(others.iter().map(|(p, _, c)| (p.clone(), c.source.clone())));
        crate::runtime::module_scope(path, text, &with)
    } else {
        scope
    };
    let change = match diff_source_in(&ASSEMBLY, path, text, &document, &parsed.uses, &[], &scope) {
        Ok(change) => change,
        Err(EditFailure::Model(_)) => {
            let printed = print_assembly(&document, &parsed.uses).map_err(EditFailure::Print)?;
            let printed = runmat_language::comments::keep_comments(text, &printed);
            SourceChange {
                edits: vec![TextEdit::replace(
                    Span {
                        start: 0,
                        end: text.len(),
                    },
                    printed.clone(),
                )],
                source: printed,
                reprinted: true,
            }
        }
        Err(other) => return Err(other),
    };
    Ok((change, summary, others))
}

/// Runs one catalog command on the assembly document.
#[allow(clippy::too_many_arguments)]
fn run(
    path: &str,
    text: &str,
    files: &Files,
    compiled: &Compiled,
    publisher: &mut anchors::Publisher,
    others: &mut Vec<crate::xref_repairs::FileEdit>,
    document: &mut AssemblyDocument,
    request: &EditRequest,
) -> Result<String, EditFailure> {
    Ok(match request.command.as_str() {
        "assembly.delete"
            if !crate::edit::sketch::selected_entities(&request.selection).is_empty() =>
        {
            sketch::delete_entities(document, request)?
        }
        "assembly.delete" | "assembly.suppress"
            if operation::selected(request).next().is_some() =>
        {
            operation::delete_or_suppress(document, request)?
        }
        "assembly.feature" => operation::apply(document, compiled, &request.values)?,
        "assembly.delete"
            if motion::selected(&request.selection).next().is_some()
                || motion::selected_positions(&request.selection)
                    .next()
                    .is_some() =>
        {
            motion::delete(document, &request.selection)?
        }
        "motion.mate-controller" => {
            motion::controller(document, &request.values, &request.selection)?
        }
        "motion.animation" => {
            motion::animation(document, compiled, &request.values, &request.selection)?
        }
        "motion.basic" => motion::basic(document, compiled, &request.values, &request.selection)?,
        "assembly.delete" if connector::selected(request).next().is_some() => {
            connector::delete(document, request)?
        }
        "assembly.delete" if publishes::selected(request).next().is_some() => {
            publishes::delete(document, request)?
        }
        "assembly.publish" => publishes::apply(document, compiled, &request.values)?,
        "assembly.delete" if configurations::selected(request).next().is_some() => {
            configurations::delete(document, request)?
        }
        "assembly.delete" if envelopes::selected(request).next().is_some() => {
            envelopes::delete(document, request)?
        }
        "assembly.envelope" => envelopes::apply(document, compiled, &request.values)?,
        "assembly.delete" if product_options::selected(request).next().is_some() => {
            product_options::delete(document, request)?
        }
        "assembly.options-effectivity" => product_options::define(document, &request.values)?,
        "assembly.options" => product_options::show(document, &request.values)?,
        "assembly.set-property" => properties::set(document, compiled, files, request)?,
        "assembly.document-settings" => settings::apply(document, &request.values)?,
        "assembly.update-pins" => pins::update(document, path, files, compiled, request)?,
        "assembly.release" => {
            pins::release(document, path, text, files, compiled, request, others)?
        }
        "assembly.delete" if contacts::selected(request).next().is_some() => {
            contacts::delete(document, request)?
        }
        "assembly.contacts" if contacts::selected(request).next().is_some() => {
            contacts::set_bonded(document, request)?
        }
        "assembly.contacts" => contacts::find(document, compiled, publisher, &request.values)?,
        "assembly.configurations" => configurations::apply(document, compiled, &request.values)?,
        "assembly.mate-connector" => {
            connector::apply(document, compiled, publisher, &request.values)?
        }
        "assembly.delete" | "assembly.suppress" if sketch::selected(request).next().is_some() => {
            sketch::delete_or_suppress(document, request)?
        }
        "assembly.delete" if explode::selected(&request.selection) => {
            explode::delete(document, &request.selection)?
        }
        "assembly.delete" => {
            let names = selected_names(compiled, request)?;
            for name in &names {
                let at = find(document, name)?;
                document.occurrences.remove(at);
            }
            let dropped = drop_dangling(document, &names);
            format!("Deleted {}{dropped}", names.join(", "))
        }
        "assembly.suppress" => {
            let names = selected_names(compiled, request)?;
            for name in &names {
                let at = find(document, name)?;
                document.occurrences[at].suppressed = true;
            }
            format!("Suppressed {}", names.join(", "))
        }
        "assembly.fix" => {
            let names = selected_names(compiled, request)?;
            let fixed = text_value(&request.values, "state") != "float";
            for name in &names {
                let at = find(document, name)?;
                document.occurrences[at].fixed = fixed;
            }
            format!(
                "{} {}",
                if fixed { "Fixed" } else { "Floated" },
                names.join(", ")
            )
        }
        "assembly.representation" => {
            let names = selected_names(compiled, request)?;
            let key = text_value(&request.values, "representation");
            declared_representations(compiled, files, &names, key)?;
            representation(document, &names, key)?
        }
        "assembly.insert" => place::insert(document, files, &request.values)?,
        "assembly.component-configuration" => {
            let names = selected_names(compiled, request)?;
            configure::configure(
                document,
                files,
                &names,
                text_value(&request.values, "configuration"),
            )?
        }
        "motion.drag" => drag::drag(document, compiled, path, text, files, request)?,
        "assembly.move" if request.values.get("mode").and_then(Value::as_str) == Some("drag") => {
            drag::drag(document, compiled, path, text, files, request)?
        }
        "assembly.move" => {
            let names = selected_names(compiled, request)?;
            place::move_components(document, &names, &request.values)?
        }
        "assembly.pattern" => {
            let names = selected_names(compiled, request)?;
            place::pattern(document, compiled, &names, &request.values)?
        }
        "assembly.mirror" => {
            let names = selected_names(compiled, request)?;
            mirror::mirror(document, compiled, files, &names, &request.values)?
        }
        "assembly.copy-with-mates" => {
            let names = selected_names(compiled, request)?;
            copy::copy_with_mates(document, compiled, publisher, &names, &request.values)?
        }
        "assembly.mate" => {
            let values = path_picks::publish_picked_path(compiled, files, &request.values, others)?;
            mate::mate(document, compiled, publisher, &values)?
        }
        "assembly.flip-mate" => mate_edits::flip(document, compiled, &request.selection)?,
        "assembly.edit-mate" => {
            let values = path_picks::publish_picked_path(compiled, files, &request.values, others)?;
            mate_edits::edit(document, compiled, publisher, &request.selection, &values)?
        }
        "assembly.smart-mate" => mate_edits::smart(document, compiled, publisher, &request.values)?,
        "assembly.replace" => {
            let names = selected_names(compiled, request)?;
            structure::replace(document, compiled, files, &names, &request.values)?
        }
        "assembly.subassembly" => {
            let names = selected_names(compiled, request)?;
            let (summary, created) =
                structure::subassembly(document, compiled, files, &names, &request.values)?;
            others.extend(created);
            summary
        }
        "assembly.skeleton" => {
            let (summary, created) = structure::skeleton(document, files, &request.values)?;
            others.extend(created);
            summary
        }
        "assembly.new-part" => {
            let (summary, created) =
                structure::new_part(document, compiled, files, &request.values)?;
            others.extend(created);
            summary
        }
        "repair.repair" => repair(path, text, files, document, &request.values, others)?,
        "explode.new" => explode::new_view(document, &request.values)?,
        "explode.step" | "explode.radial" => {
            let names = selected_names(compiled, request)?;
            let radial = request.command == "explode.radial";
            explode::step(
                document,
                compiled,
                &names,
                &request.values,
                &request.selection,
                radial,
            )?
        }
        "explode.lines" => explode::lines(document, &request.values, &request.selection)?,
        "explode.auto" => explode::auto(document, compiled, &request.values)?,
        "assembly.sketch" => sketch::new_sketch(document, compiled, publisher, &request.values)?,
        "sketch.use-edges" => use_edges::use_edges(
            document,
            compiled,
            publisher,
            &crate::edit::sketch::with_selection(&request.values, &request.selection),
        )?,
        "sketch.offset"
            if crate::features::picks_of(&request.values, "entities")
                .iter()
                .any(|p| use_edges::is_component_pick(p)) =>
        {
            use_edges::offset(document, compiled, publisher, &request.values)?
        }
        command if command.starts_with("sketch.") => sketch::tool(
            document,
            compiled,
            command,
            &crate::edit::sketch::with_selection(&request.values, &request.selection),
        )?,
        other => return Err(super::unhandled(other)),
    })
}

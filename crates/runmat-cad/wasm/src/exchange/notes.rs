//! What an export says about the parts it writes. A failed feature leaves a part with what its
//! other features make: the export writes it and names it, with the reason. A part whose gauge or
//! bend table can't be read would have wrong sizes: the export stops and names both.

use super::{file_name, regeneration_error};
use crate::runtime::{table_faults, AssemblyResolution, Files};
use runmat_cad::model::PartDocument;
use runmat_cad::regen::RegenResult;
use std::collections::BTreeSet;

/// The note for the part at `path` (`text`, when it is at hand) regenerated in `configuration`,
/// or `None` for a part without errors.
pub fn part_note(
    path: &str,
    text: Option<&str>,
    configuration: Option<&str>,
    result: &RegenResult,
) -> Option<String> {
    let error = regeneration_error(path, text, result)?;
    Some(match configuration {
        Some(name) => format!("May be incomplete in configuration `{name}`: {error}"),
        None => format!("May be incomplete: {error}"),
    })
}

/// `Ok` for a part whose gauge and bend tables can be read. Without them the part `document` at
/// `path` has the sizes written in its features, which may not be its own: no export writes it.
pub fn tables_read(path: &str, document: &PartDocument, files: &Files) -> Result<(), String> {
    match refusal(table_faults(path, document, files)) {
        Some(why) => Err(why),
        None => Ok(()),
    }
}

/// [`tables_read`] for every part the assembly `resolution` exports.
pub(super) fn assembly_tables_read(
    resolution: &AssemblyResolution,
    files: &Files,
) -> Result<(), String> {
    let resolved = &resolution.resolved;
    let exported = (0..resolved.nodes.len())
        .filter(|id| runmat_cad::assembly::representation::exported(resolved, *id as u32))
        .map(|id| resolved.nodes[id].source_key());
    let faults = exported
        .collect::<BTreeSet<String>>()
        .iter()
        .filter_map(|file| Some((file, resolution.documents.get(file)?)))
        .flat_map(|(file, document)| table_faults(file, document, files))
        .collect::<Vec<_>>();
    refusal(faults).map_or(Ok(()), Err)
}

/// The end of the message of an export that wrote nothing.
const NOTHING_EXPORTED: &str = "Nothing was exported.";

/// What an export that stops for `faults` ([`table_faults`]) says; `None` without any.
pub(crate) fn refusal<S: AsRef<str>>(faults: impl IntoIterator<Item = S>) -> Option<String> {
    let said: String = faults
        .into_iter()
        .map(|fault| format!("{}. ", fault.as_ref()))
        .collect();
    (!said.is_empty()).then(|| said + NOTHING_EXPORTED)
}

/// Whether `message` is a [`refusal`], a whole message by itself.
pub fn is_refusal(message: &str) -> bool {
    message.ends_with(NOTHING_EXPORTED)
}

/// Why the part at `path` can't be written when it has no body: its error, else that it has no
/// shape. `Ok` for a part with a body.
pub fn has_shape(path: &str, text: Option<&str>, result: &RegenResult) -> Result<(), String> {
    if !result.state.bodies.is_empty() {
        return Ok(());
    }
    Err(regeneration_error(path, text, result)
        .unwrap_or_else(|| format!("`{}` has no shape to export", file_name(path))))
}

/// The note for the component `name`, which places `file` and isn't written; `unbuilt` is the
/// assembly's own reason when it has one.
pub fn left_out(name: impl std::fmt::Display, file: &str, unbuilt: Option<&String>) -> String {
    match unbuilt {
        Some(reason) => format!("{name} isn't written: {reason}"),
        None => format!("{name} isn't written: {file} doesn't resolve"),
    }
}

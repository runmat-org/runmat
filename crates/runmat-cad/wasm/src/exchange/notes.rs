//! What an export says about the parts it writes. A failed feature leaves a part with what its
//! other features make, and a part whose gauge or bend table can't be read has the sizes written
//! in its features. The export writes the part and names it, with the reason.

use super::{file_name, regeneration_error};
use crate::runtime::{unread_tables, Files};
use runmat_cad::model::PartDocument;
use runmat_cad::regen::RegenResult;

/// The note for the part `document` at `path` (`text`, when it is at hand) regenerated in
/// `configuration`, or `None` for a part built as its file says.
pub fn part_note(
    path: &str,
    text: Option<&str>,
    configuration: Option<&str>,
    document: &PartDocument,
    result: &RegenResult,
    files: &Files,
) -> Option<String> {
    if let Some(error) = regeneration_error(path, text, result) {
        return Some(match configuration {
            Some(name) => format!("May be incomplete in configuration `{name}`: {error}"),
            None => format!("May be incomplete: {error}"),
        });
    }
    let tables = unread_tables(path, document, files);
    (!tables.is_empty()).then(|| {
        format!(
            "`{}` uses the sizes in its features: {}",
            file_name(path),
            tables.join("; ")
        )
    })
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

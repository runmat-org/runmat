//! A command that writes a material on a part declares it in the same edit: the part imports
//! the material and the project's `materials.module` declares it (created beside the part when
//! the host holds none, left alone when it declares the material already). A part that imports
//! the name already gets only the command's change. The edits are the undeclared-material quick
//! fix's ([`runmat_cad::model::materials::project`]).
//!
//! The command runs on the part's text with the import added, so the material reads back as
//! declared; its changes to the part are then mapped back onto the text the host holds.

use super::{file_change, text_value, utf16, EditOutput, EditRequest, FileChange, Utf16Edit};
use crate::runtime::{values_host::with_files, Files};
use runmat_cad::model::materials::project::{self, Insertion};
use runmat_cad::syntax::edit::{EditFailure, SourceChange};
use runmat_language::edit::TextEdit;

/// The material a part command writes: the picker's choice, or a structural member's grade
/// ([`crate::weldment_edits::MEMBER_MATERIAL`] when none is given).
fn written_material(request: &EditRequest) -> Result<Option<String>, EditFailure> {
    Ok(match request.command.as_str() {
        "manage.material" => Some(super::manage::library_material(request)?),
        "weldment.structural-member" => Some(member_material(request)),
        "weldment.profile-library" if text_value(&request.values, "action") != "save" => {
            Some(member_material(request))
        }
        _ => None,
    })
}

fn member_material(request: &EditRequest) -> String {
    match text_value(&request.values, "material").trim() {
        "" => crate::weldment_edits::MEMBER_MATERIAL.to_owned(),
        written => written.to_owned(),
    }
}

/// `run` on the part `path`, with the material it writes declared and imported.
pub(super) fn edit(
    path: &str,
    text: &str,
    files: &Files,
    request: &EditRequest,
    run: impl Fn(&str, &str, &Files, &EditRequest) -> Result<EditOutput, EditFailure>,
) -> Result<EditOutput, EditFailure> {
    if !path.ends_with(".part") {
        return run(path, text, files, request);
    }
    let Some(material) = written_material(request)? else {
        return run(path, text, files, request);
    };
    let uses = runmat_cad::syntax::parse_part(path, text).uses;
    let imported: Vec<&str> = uses
        .iter()
        .filter_map(|u| {
            u.alias
                .as_deref()
                .or(u.symbol.as_ref().map(|(_, name)| name.as_str()))
        })
        .collect();
    let Some(found) = project::declaring(path, text, &imported, files, &material) else {
        return run(path, text, files, request);
    };
    // The command reads the part with the import and the module with the declaration.
    let importing = project::apply(text, &found.import);
    let mut declared = files.clone();
    if let Some(insertion) = &found.declaration {
        let old = found.module_text.as_deref().unwrap_or("");
        declared.insert(found.module.clone(), project::apply(old, insertion));
    }
    // So does every rebuild on the way: with the project's files as they were, the import finds
    // nothing, the part doesn't build and none of its bodies can be picked.
    let mut out = with_files(&declared, || run(path, &importing, &declared, request))?;
    match out.files.iter_mut().find(|f| f.path == path) {
        Some(own) => after_import(text, &found.import, own),
        None => return Ok(out),
    }
    if let Some((at, inserted)) = found.declaration {
        let old = found.module_text.clone().unwrap_or_default();
        let change = SourceChange {
            source: project::apply(&old, &(at, inserted.clone())),
            edits: vec![TextEdit::insert(at, inserted)],
            reprinted: found.module_text.is_none(),
        };
        out.files.push(file_change(&found.module, &old, change));
    }
    Ok(out)
}

/// `own`, made on `text` with `import` inserted, as edits on `text`: the import, then `own`'s
/// edits moved back by its length. The import sits above the part, before every model edit; a
/// change that rewrites from above it becomes one whole-file replacement.
fn after_import(text: &str, import: &Insertion, own: &mut FileChange) {
    let (at, inserted) = import;
    let start = utf16(text, *at);
    let len = inserted.encode_utf16().count();
    if own.edits.iter().all(|e| e.start >= start + len) {
        for e in &mut own.edits {
            e.start -= len;
            e.end -= len;
        }
        own.edits.insert(
            0,
            Utf16Edit {
                start,
                end: start,
                text: inserted.clone(),
            },
        );
    } else {
        own.edits = vec![Utf16Edit {
            start: 0,
            end: utf16(text, text.len()),
            text: own.text.clone(),
        }];
        own.reprinted = true;
    }
}

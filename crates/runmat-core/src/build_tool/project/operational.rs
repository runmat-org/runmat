//! Admit only a fixed-path project known to need no environmental setup or
//! shutdown beyond its retained .m startup scripts.

use super::{
    fixed_path::FixedPathDirectory, invalid, read_descriptor, visit_descriptor, MARKER_NAMESPACE,
};
use quick_xml::name::ResolveResult;
use runmat_execution::Digest;
use runmat_filesystem::{CapturedReadScope, FsProvider};
use runmat_runtime::context::MatlabProjectNameEvidence;
use std::{io, path::Path};

pub(super) async fn check(
    filesystem: &CapturedReadScope,
    provider: &dyn FsProvider,
    root: &Path,
    marker: &[u8],
    definition: &[u8],
    fixed: &FixedPathDirectory,
    name: &MatlabProjectNameEvidence,
) -> io::Result<()> {
    // The pinned R2026a writer uses empty documents here for default settings.
    visit_descriptor(marker, |depth, namespace, element, opens| {
        if depth != 0
            || opens
            || !matches!(namespace, ResolveResult::Bound(ns) if ns.as_ref() == MARKER_NAMESPACE)
            || element.name().as_ref() != b"MATLABProject"
        {
            return Err(unsupported());
        }
        only_attributes(element, &[b"xmlns"])
    })?;
    empty_info(definition, &[b"MetadataType"])?;
    let root_settings = read_descriptor(
        filesystem,
        provider,
        &root.join("resources/project/rootp.xml"),
        16 * 1024,
    )
    .await?;
    empty_info(&root_settings, &[])?;
    for (stem, pointer) in fixed.pointers() {
        if !pointer.is_plain() || !fixed.has_single_pointer(stem) {
            return Err(unsupported());
        }
        match (pointer.location(), pointer.kind()) {
            (Some("Root"), Some("Files" | "Categories" | "EntryPoints" | "EntryPointGroups")) => {}
            (Some("ProjectData"), Some("Info")) => {
                let data = fixed.read_definition(filesystem, provider, stem).await?;
                if name.definition_digest() != Digest::sha256(&data) {
                    return Err(invalid("project name definition changed during admission"));
                }
                empty_info(&data, &[b"Name"])?;
            }
            // Includes ProjectPath, WorkingFolders, references, add-ons, and
            // extensions with settings that this loader cannot apply.
            _ => return Err(unsupported()),
        }
    }
    Ok(())
}

fn empty_info(bytes: &[u8], keys: &[&[u8]]) -> io::Result<()> {
    visit_descriptor(bytes, |depth, namespace, element, opens| {
        if depth != 0
            || opens
            || !matches!(namespace, ResolveResult::Unbound)
            || element.name().as_ref() != b"Info"
        {
            return Err(unsupported());
        }
        only_attributes(element, keys)
    })
}

fn only_attributes(element: &quick_xml::events::BytesStart<'_>, keys: &[&[u8]]) -> io::Result<()> {
    if !element
        .attributes()
        .all(|value| value.is_ok_and(|attribute| keys.contains(&attribute.key.as_ref())))
    {
        return Err(unsupported());
    }
    Ok(())
}

fn unsupported() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "project requires unimplemented lifecycle settings",
    )
}

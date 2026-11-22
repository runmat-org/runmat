//! Read only the authoritative name record in each pinned XML layout.

use super::{
    checked_read, invalid, invalid_xml, parse_descriptor, read_descriptor, valid_xml_character,
    visit_descriptor, BuildProjectLayout,
};
use quick_xml::{events::BytesStart, name::ResolveResult};
use runmat_execution::Digest;
use runmat_filesystem::{CapturedReadScope, DirEntry, FsFileType, FsProvider};
use runmat_runtime::context::MatlabProjectNameEvidence;
use std::{io, path::Path};

const STORE: &str = "resources/project";
const MAX_NAME_DIRECTORY_ENTRIES: usize = 256;
const MAX_NAME_DOCUMENT_BYTES: u64 = 16 * 1024;
const MAX_NAME_ATTRIBUTE_BYTES: usize = 4096;

pub(super) async fn capture(
    filesystem: &CapturedReadScope,
    provider: &dyn FsProvider,
    root: &Path,
    layout: BuildProjectLayout,
    definition: &[u8],
) -> io::Result<MatlabProjectNameEvidence> {
    match layout {
        BuildProjectLayout::SingleFile => {
            let name = monolithic_name(definition)?;
            Ok(evidence(name, definition, None))
        }
        BuildProjectLayout::MultiFile => {
            let path = root.join(STORE).join("ProjectData.type.Info.xml");
            let bytes =
                read_descriptor(filesystem, provider, &path, MAX_NAME_DOCUMENT_BYTES).await?;
            let name = name_definition(&bytes)?;
            Ok(evidence(name, &bytes, None))
        }
        BuildProjectLayout::FixedPathMultiFile => {
            let directory = root.join(STORE).join("root");
            if !checked_read(filesystem, provider.symlink_metadata(&directory))
                .await?
                .is_dir()
                || checked_read(filesystem, provider.canonicalize(&directory)).await? != directory
            {
                return Err(invalid("project name store is not an exact directory"));
            }
            let entries = checked_read(
                filesystem,
                provider.read_dir_bounded(&directory, MAX_NAME_DIRECTORY_ENTRIES),
            )
            .await?;
            if entries.len() > MAX_NAME_DIRECTORY_ENTRIES
                || checked_read(filesystem, provider.canonicalize(&directory)).await? != directory
            {
                return Err(invalid(
                    "project name directory changed or exceeded its limit",
                ));
            }
            let mut selected = None;
            for entry in &entries {
                let Some((stem, Side::Pointer)) = sidecar(entry) else {
                    continue;
                };
                require_direct_file(entry, &directory)?;
                let pointer =
                    read_descriptor(filesystem, provider, entry.path(), MAX_NAME_DOCUMENT_BYTES)
                        .await?;
                let selects_name = parse_descriptor(&pointer, |namespace, element| {
                    require_info(namespace, element)?;
                    Ok(
                        attribute(element, b"location")?.as_deref() == Some("ProjectData")
                            && attribute(element, b"type")?.as_deref() == Some("Info"),
                    )
                })?;
                if !selects_name {
                    continue;
                }
                if selected.is_some()
                    || entries
                        .iter()
                        .filter(|entry| sidecar(entry) == Some((stem, Side::Pointer)))
                        .count()
                        != 1
                {
                    return Err(invalid("ambiguous project name pointer"));
                }
                let mut definitions = entries
                    .iter()
                    .filter(|entry| sidecar(entry) == Some((stem, Side::Definition)));
                let definition = definitions
                    .next()
                    .ok_or_else(|| invalid("project name pointer has no definition"))?;
                if definitions.next().is_some() {
                    return Err(invalid("ambiguous project name definition"));
                }
                require_direct_file(definition, &directory)?;
                let bytes = read_descriptor(
                    filesystem,
                    provider,
                    definition.path(),
                    MAX_NAME_DOCUMENT_BYTES,
                )
                .await?;
                selected = Some(evidence(name_definition(&bytes)?, &bytes, Some(&pointer)));
            }
            selected.ok_or_else(|| invalid("no authoritative project name pointer"))
        }
    }
}

fn evidence(name: String, definition: &[u8], pointer: Option<&[u8]>) -> MatlabProjectNameEvidence {
    MatlabProjectNameEvidence::from_verified_record(
        name,
        Digest::sha256(definition),
        pointer.map(Digest::sha256),
    )
}

#[derive(PartialEq, Eq)]
enum Side {
    Pointer,
    Definition,
}

fn sidecar(entry: &DirEntry) -> Option<(&str, Side)> {
    let filename = entry.file_name().to_str()?;
    let filename = filename.strip_suffix(".xml")?;
    for (suffix, side) in [
        ("_sp", Side::Pointer),
        ("_sd", Side::Definition),
        ("p", Side::Pointer),
        ("d", Side::Definition),
    ] {
        if let Some(stem) = filename
            .strip_suffix(suffix)
            .filter(|stem| !stem.is_empty())
        {
            return Some((stem, side));
        }
    }
    None
}

fn require_direct_file(entry: &DirEntry, directory: &Path) -> io::Result<()> {
    if entry.file_type() != FsFileType::File
        || entry.path().parent() != Some(directory)
        || entry.path().file_name() != Some(entry.file_name().as_os_str())
    {
        return Err(invalid("project name record is not a direct regular file"));
    }
    Ok(())
}

fn monolithic_name(definition: &[u8]) -> io::Result<String> {
    let mut saw_project_data = false;
    let mut in_project_data = false;
    let mut name = None;
    visit_descriptor(definition, |depth, namespace, element, opens| {
        let info =
            matches!(namespace, ResolveResult::Unbound) && element.local_name().as_ref() == b"Info";
        if depth == 1 {
            in_project_data =
                info && attribute(element, b"Location")?.as_deref() == Some("ProjectData");
            if in_project_data {
                if saw_project_data {
                    return Err(invalid("ambiguous project name entity"));
                }
                saw_project_data = true;
                in_project_data = opens;
            }
        } else if depth == 2
            && in_project_data
            && info
            && attribute(element, b"Location")?.is_none()
        {
            if name.is_some() {
                return Err(invalid("ambiguous project name definition"));
            }
            name = Some(required_name(element)?);
        }
        Ok(())
    })?;
    name.ok_or_else(|| invalid("no authoritative project name definition"))
}

fn name_definition(bytes: &[u8]) -> io::Result<String> {
    parse_descriptor(bytes, |namespace, element| {
        require_info(namespace, element)?;
        required_name(element)
    })
}

fn require_info(namespace: ResolveResult<'_>, element: &BytesStart<'_>) -> io::Result<()> {
    if matches!(namespace, ResolveResult::Unbound) && element.local_name().as_ref() == b"Info" {
        Ok(())
    } else {
        Err(invalid("project name record has the wrong XML element"))
    }
}

fn required_name(element: &BytesStart<'_>) -> io::Result<String> {
    attribute(element, b"Name")?
        .filter(|name| !name.is_empty())
        .ok_or_else(|| invalid("project name record has no authored name"))
}

fn attribute(element: &BytesStart<'_>, key: &[u8]) -> io::Result<Option<String>> {
    let Some(attribute) = element.try_get_attribute(key).map_err(invalid_xml)? else {
        return Ok(None);
    };
    if attribute.value.len() > MAX_NAME_ATTRIBUTE_BYTES {
        return Err(invalid("project name metadata exceeds its attribute limit"));
    }
    let raw = std::str::from_utf8(&attribute.value).map_err(invalid_xml)?;
    // XML 1.0 normalizes literal whitespace in attributes. Character
    // references are decoded afterward and can carry a literal newline.
    let mut normalized = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                normalized.push(' ');
            }
            '\n' | '\t' => normalized.push(' '),
            _ => normalized.push(ch),
        }
    }
    let text = quick_xml::escape::unescape(&normalized)
        .map_err(invalid_xml)?
        .into_owned();
    if !text.chars().all(valid_xml_character) {
        return Err(invalid(
            "project name metadata contains an invalid XML character",
        ));
    }
    Ok(Some(text))
}

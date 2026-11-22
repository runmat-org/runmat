//! Read only the authoritative name record in each pinned XML layout.

use super::{
    fixed_path::FixedPathDirectory, invalid, invalid_xml, parse_descriptor, read_descriptor,
    valid_xml_character, visit_descriptor, BuildProjectLayout,
};
use quick_xml::{events::BytesStart, name::ResolveResult};
use runmat_execution::Digest;
use runmat_filesystem::{CapturedReadScope, FsProvider};
use runmat_runtime::context::MatlabProjectNameEvidence;
use std::{io, path::Path};

const STORE: &str = "resources/project";
const MAX_NAME_DOCUMENT_BYTES: u64 = 16 * 1024;
const MAX_METADATA_ATTRIBUTE_BYTES: usize = 4096;

pub(super) async fn capture(
    filesystem: &CapturedReadScope,
    provider: &dyn FsProvider,
    root: &Path,
    layout: BuildProjectLayout,
    definition: &[u8],
    fixed_root: Option<&FixedPathDirectory>,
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
            let fixed_root =
                fixed_root.ok_or_else(|| invalid("project name store is unavailable"))?;
            let mut selected = None;
            for (stem, pointer) in fixed_root.pointers() {
                if !pointer.is("ProjectData", "Info") {
                    continue;
                }
                if selected.is_some() {
                    return Err(invalid("ambiguous project name pointer"));
                }
                let bytes = fixed_root
                    .read_definition(filesystem, provider, stem)
                    .await?;
                selected = Some(evidence(
                    name_definition(&bytes)?,
                    &bytes,
                    Some(pointer.digest()),
                ));
            }
            selected.ok_or_else(|| invalid("no authoritative project name pointer"))
        }
    }
}

fn evidence(name: String, definition: &[u8], pointer: Option<Digest>) -> MatlabProjectNameEvidence {
    MatlabProjectNameEvidence::from_verified_record(name, Digest::sha256(definition), pointer)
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

pub(super) fn require_info(
    namespace: ResolveResult<'_>,
    element: &BytesStart<'_>,
) -> io::Result<()> {
    if matches!(namespace, ResolveResult::Unbound) && element.local_name().as_ref() == b"Info" {
        Ok(())
    } else {
        Err(invalid("project record has the wrong XML element"))
    }
}

fn required_name(element: &BytesStart<'_>) -> io::Result<String> {
    attribute(element, b"Name")?
        .filter(|name| !name.is_empty())
        .ok_or_else(|| invalid("project name record has no authored name"))
}

pub(super) fn attribute(element: &BytesStart<'_>, key: &[u8]) -> io::Result<Option<String>> {
    let Some(attribute) = element.try_get_attribute(key).map_err(invalid_xml)? else {
        return Ok(None);
    };
    if attribute.value.len() > MAX_METADATA_ATTRIBUTE_BYTES {
        return Err(invalid("project metadata exceeds its attribute limit"));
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
            "project metadata contains an invalid XML character",
        ));
    }
    Ok(Some(text))
}

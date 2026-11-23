//! Describe the MATLAB project selected by a captured BuildFile. The probe
//! reads descriptor evidence; it does not open a project or interpret hooks.

mod fixed_path;
mod name;
mod operational;
mod startup;

use quick_xml::{
    events::{BytesStart, Event},
    name::ResolveResult,
    reader::NsReader,
};
use runmat_execution::Digest;
use runmat_filesystem::{FsFileType, FsProvider};
use runmat_runtime::context::{MatlabProjectReadback, RuntimeContext};
use std::{
    future::Future,
    io::{self, Read},
    path::{Path, PathBuf},
};

const DEFINITION: &str = "resources/project/Project.xml";
const MARKER_NAMESPACE: &[u8] = b"http://www.mathworks.com/MATLABProjectFile";
const MAX_DIRECTORY_ENTRIES: usize = 16_384;
const MAX_MARKER_BYTES: u64 = 16 * 1024;
const MAX_DEFINITION_BYTES: u64 = 16 * 1024 * 1024;
const MAX_XML_DEPTH: usize = 256;

pub use runmat_runtime::context::{
    CapturedMatlabProject as BuildProjectDescriptor, MatlabProjectLayout as BuildProjectLayout,
};

/// `Absent` means that the selected provider completed the whole ancestor
/// search. An unavailable, denied or invalid descriptor is not absence.
#[derive(Debug)]
pub enum BuildProjectAssociation {
    Absent,
    Present(BuildProjectDescriptor),
    Unavailable(BuildProjectProbeError),
}

#[derive(Debug)]
pub struct BuildProjectProbeError {
    path: PathBuf,
    cause: io::Error,
}

impl BuildProjectProbeError {
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn cause(&self) -> &io::Error {
        &self.cause
    }
}

impl BuildProjectAssociation {
    pub(super) fn unavailable(path: &Path, cause: io::Error) -> Self {
        Self::Unavailable(BuildProjectProbeError {
            path: path.to_path_buf(),
            cause,
        })
    }

    pub(crate) fn language_projection(
        &self,
    ) -> runmat_runtime::context::BuildPlanProjectProjection {
        use runmat_runtime::context::BuildPlanProjectProjection;
        match self {
            Self::Absent => BuildPlanProjectProjection::ConfirmedAbsent,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Present(project) => project.retained_local_project().map_or(
                BuildPlanProjectProjection::Unavailable,
                BuildPlanProjectProjection::SelectedLocalProject,
            ),
            _ => BuildPlanProjectProjection::Unavailable,
        }
    }
}

/// Run only inside the original `CapturedReadScope` and selected runtime.
pub(crate) async fn probe(
    build_file: &Path,
    filesystem: &runmat_filesystem::CapturedReadScope,
    runtime: &RuntimeContext,
) -> Result<BuildProjectAssociation, runmat_runtime::RuntimeError> {
    if let Err(cause) = filesystem.check_active_read() {
        return Ok(BuildProjectAssociation::unavailable(build_file, cause));
    }
    let provider = runmat_filesystem::current_provider();
    let namespace = provider.path_namespace();
    let Some(folder) = build_file
        .parent()
        .filter(|path| namespace.is_absolute(path))
    else {
        return Ok(BuildProjectAssociation::unavailable(
            build_file,
            invalid("BuildFile has no absolute captured folder"),
        ));
    };
    probe_folder(folder, filesystem, runtime).await
}

/// Probe the original selected folder of a standalone Plan without looking
/// for a BuildFile. Canonicalize and traverse only through that read scope.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn probe_standalone_folder(
    folder: &Path,
    filesystem: &runmat_filesystem::CapturedReadScope,
    runtime: &RuntimeContext,
) -> Result<BuildProjectAssociation, runmat_runtime::RuntimeError> {
    if let Err(cause) = filesystem.check_active_read() {
        return Ok(BuildProjectAssociation::unavailable(folder, cause));
    }
    let provider = runmat_filesystem::current_provider();
    let resolved = match checked_read(filesystem, provider.canonicalize(folder)).await {
        Ok(resolved) if provider.path_namespace().is_absolute(&resolved) => resolved,
        Ok(_) => {
            return Ok(BuildProjectAssociation::unavailable(
                folder,
                invalid("Plan root has no absolute captured folder"),
            ));
        }
        Err(cause) => return Ok(BuildProjectAssociation::unavailable(folder, cause)),
    };
    probe_folder(&resolved, filesystem, runtime).await
}

async fn probe_folder(
    folder: &Path,
    filesystem: &runmat_filesystem::CapturedReadScope,
    runtime: &RuntimeContext,
) -> Result<BuildProjectAssociation, runmat_runtime::RuntimeError> {
    if let Err(cause) = filesystem.check_active_read() {
        return Ok(BuildProjectAssociation::unavailable(folder, cause));
    }
    let provider = runmat_filesystem::current_provider();
    let namespace = provider.path_namespace();
    let mut cooperation = runtime.cpu_cooperation();
    for root in folder
        .ancestors()
        .take_while(|path| namespace.is_absolute(path))
    {
        cooperation
            .checkpoint(1)
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        super::check_task_admission(runtime)?;
        let observed = probe_root(filesystem, provider.as_ref(), root, runtime).await;
        super::check_task_admission(runtime)?;
        if let Err(cause) = filesystem.check_active_read() {
            return Ok(BuildProjectAssociation::unavailable(root, cause));
        }
        match observed {
            Ok(Some(descriptor)) => return Ok(BuildProjectAssociation::Present(descriptor)),
            Ok(None) => continue,
            Err((path, cause)) => return Ok(BuildProjectAssociation::unavailable(&path, cause)),
        }
    }
    Ok(BuildProjectAssociation::Absent)
}

async fn probe_root(
    filesystem: &runmat_filesystem::CapturedReadScope,
    provider: &dyn FsProvider,
    root: &Path,
    runtime: &RuntimeContext,
) -> Result<Option<BuildProjectDescriptor>, (PathBuf, io::Error)> {
    let for_root = |cause| (root.to_path_buf(), cause);
    let definition = root.join(DEFINITION);
    let marker = checked_read(
        filesystem,
        provider.unique_directory_entry_with_extension(root, "prj", MAX_DIRECTORY_ENTRIES),
    )
    .await
    .map_err(for_root)?;
    let Some(marker) = marker else {
        return match checked_read(filesystem, provider.symlink_metadata(&definition)).await {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(cause) => Err((definition, cause)),
            Ok(_) => Err((
                definition,
                invalid("project store has no unique .prj marker"),
            )),
        };
    };
    if marker.file_type() != FsFileType::File
        || marker.path().parent() != Some(root)
        || marker.path().file_name() != Some(marker.file_name().as_os_str())
    {
        return Err(for_root(invalid(
            "project marker is not a direct regular file",
        )));
    }
    let marker = marker.into_path();
    let marker_bytes = read_descriptor(filesystem, provider, &marker, MAX_MARKER_BYTES)
        .await
        .map_err(|cause| (marker.clone(), cause))?;
    parse_descriptor(&marker_bytes, |namespace, element| {
        if matches!(namespace, ResolveResult::Bound(ns) if ns.as_ref() == MARKER_NAMESPACE)
            && element.local_name().as_ref() == b"MATLABProject"
        {
            Ok(())
        } else {
            Err(invalid(
                "project marker has the wrong XML root or namespace",
            ))
        }
    })
    .map_err(|cause| (marker.clone(), cause))?;
    let definition_bytes = read_descriptor(filesystem, provider, &definition, MAX_DEFINITION_BYTES)
        .await
        .map_err(|cause| {
            let cause = if cause.kind() == io::ErrorKind::NotFound {
                invalid(".prj marker has no sibling project definition")
            } else {
                cause
            };
            (definition.clone(), cause)
        })?;
    let layout = parse_descriptor(&definition_bytes, definition_layout)
        .map_err(|cause| (definition.clone(), cause))?;
    let fixed_root = if layout == BuildProjectLayout::FixedPathMultiFile {
        fixed_path::FixedPathDirectory::open(
            filesystem,
            provider,
            root.join("resources/project/root"),
        )
        .await
        .ok()
    } else {
        None
    };
    let name = name::capture(
        filesystem,
        provider,
        root,
        layout,
        &definition_bytes,
        fixed_root.as_ref(),
    )
    .await
    .ok();
    let mut can_open = false;
    let startup = match &fixed_root {
        Some(fixed_root) => startup::capture(filesystem, provider, runtime, root, fixed_root)
            .await
            .ok(),
        None => None,
    };
    if let (Some((_, true)), Some(fixed_root), Some(name)) = (&startup, &fixed_root, &name) {
        can_open = operational::check(
            filesystem,
            provider,
            root,
            &marker_bytes,
            &definition_bytes,
            fixed_root,
            name,
        )
        .await
        .is_ok();
    }
    Ok(Some(BuildProjectDescriptor::from_verified_descriptor(
        runtime,
        root.to_path_buf(),
        marker,
        layout,
        Digest::sha256(&marker_bytes),
        Digest::sha256(&definition_bytes),
        MatlabProjectReadback {
            name,
            startup: startup.map(|(inputs, _)| inputs),
            can_open,
        },
    )))
}

async fn checked_read<T>(
    filesystem: &runmat_filesystem::CapturedReadScope,
    read: impl Future<Output = io::Result<T>>,
) -> io::Result<T> {
    filesystem.check_active_read()?;
    let result = read.await;
    filesystem.check_active_read()?;
    result
}

async fn read_descriptor(
    filesystem: &runmat_filesystem::CapturedReadScope,
    provider: &dyn FsProvider,
    path: &Path,
    maximum: u64,
) -> io::Result<Vec<u8>> {
    if !checked_read(filesystem, provider.symlink_metadata(path))
        .await?
        .is_file()
        || checked_read(filesystem, provider.canonicalize(path))
            .await?
            .as_path()
            != path
    {
        return Err(invalid("project descriptor is not an exact regular file"));
    }
    let mut input = checked_read(filesystem, provider.open_bounded_input(path))
        .await?
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "project descriptor has no bounded read owner",
            )
        })?;
    let extent = input.opened_extent();
    if extent > maximum {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "project descriptor exceeds the selected byte limit",
        ));
    }
    let count = usize::try_from(extent).map_err(io::Error::other)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(count).map_err(io::Error::other)?;
    bytes.resize(count, 0);
    filesystem.check_active_read()?;
    input.read_exact(&mut bytes)?;
    if !input.is_valid()
        || checked_read(filesystem, provider.canonicalize(path))
            .await?
            .as_path()
            != path
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "project descriptor read authority changed",
        ));
    }
    Ok(bytes)
}

fn definition_layout(
    namespace: ResolveResult<'_>,
    element: &BytesStart<'_>,
) -> io::Result<BuildProjectLayout> {
    if !matches!(namespace, ResolveResult::Unbound) {
        return Err(invalid(
            "project definition has an unexpected XML namespace",
        ));
    }
    let mut kind = None;
    for attribute in element.attributes() {
        let attribute = attribute.map_err(invalid_xml)?;
        if attribute.key.as_ref() == b"MetadataType" {
            kind = Some(attribute.value);
        }
    }
    match (element.local_name().as_ref(), kind.as_deref()) {
        (b"Info", Some(b"fixedPathV2")) => Ok(BuildProjectLayout::FixedPathMultiFile),
        (b"Info", Some(b"distributed")) => Ok(BuildProjectLayout::MultiFile),
        (b"project", None | Some(b"monolithic")) => Ok(BuildProjectLayout::SingleFile),
        (b"Info" | b"project", _) => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "unrecognized MATLAB project definition layout",
        )),
        _ => Err(invalid("project definition has an unexpected XML root")),
    }
}

fn parse_descriptor<T>(
    bytes: &[u8],
    mut root: impl FnMut(ResolveResult<'_>, &BytesStart<'_>) -> io::Result<T>,
) -> io::Result<T> {
    let mut result = None;
    visit_descriptor(bytes, |depth, namespace, element, _| {
        if depth == 0 {
            result = Some(root(namespace, element)?);
        }
        Ok(())
    })?;
    result.ok_or_else(|| invalid("project descriptor has no XML root"))
}

fn valid_xml_character(ch: char) -> bool {
    matches!(ch, '\t' | '\n' | '\r' | ' '..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}')
}

fn visit_descriptor(
    bytes: &[u8],
    mut visit: impl FnMut(usize, ResolveResult<'_>, &BytesStart<'_>, bool) -> io::Result<()>,
) -> io::Result<()> {
    let source = std::str::from_utf8(bytes).map_err(invalid_xml)?;
    if !source.chars().all(valid_xml_character) {
        return Err(invalid(
            "project descriptor contains an invalid XML character",
        ));
    }
    let mut reader = NsReader::from_str(source);
    reader.config_mut().check_comments = true;
    let mut found_root = false;
    let mut depth = 0_usize;
    let mut first_event = true;
    loop {
        let (namespace, event) = reader.read_resolved_event().map_err(invalid_xml)?;
        let opens = matches!(&event, Event::Start(_));
        match event {
            Event::Start(element) | Event::Empty(element) => {
                if matches!(namespace, ResolveResult::Unknown(_)) {
                    return Err(invalid("project descriptor has an unbound XML prefix"));
                }
                for attribute in element.attributes() {
                    let attribute = attribute.map_err(invalid_xml)?;
                    let value = std::str::from_utf8(&attribute.value).map_err(invalid_xml)?;
                    if value.contains('<') {
                        return Err(invalid(
                            "project descriptor attribute contains unescaped markup",
                        ));
                    }
                    quick_xml::escape::unescape(value).map_err(invalid_xml)?;
                }
                if depth == 0 {
                    if found_root {
                        return Err(invalid("project descriptor has more than one XML root"));
                    }
                    found_root = true;
                }
                visit(depth, namespace, &element, opens)?;
                depth += usize::from(opens);
                if depth > MAX_XML_DEPTH {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "project descriptor exceeds the XML depth limit",
                    ));
                }
            }
            Event::End(_) => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| invalid("unmatched XML element"))?
            }
            Event::Text(text)
                if depth != 0 || text.iter().all(|byte| b" \n\r\t".contains(byte)) => {}
            Event::GeneralRef(reference) if depth != 0 => {
                let reference_name: &[u8] = &reference;
                if !matches!(reference_name, b"amp" | b"lt" | b"gt" | b"apos" | b"quot")
                    && reference.resolve_char_ref().map_err(invalid_xml)?.is_none()
                {
                    return Err(invalid("project descriptor requires an unknown XML entity"));
                }
            }
            Event::CData(_) if depth != 0 => {}
            Event::Comment(_) => {}
            Event::Decl(declaration) if first_event => {
                declaration.version().map_err(invalid_xml)?;
                if declaration
                    .encoding()
                    .transpose()
                    .map_err(invalid_xml)?
                    .is_some_and(|encoding| !encoding.eq_ignore_ascii_case(b"UTF-8"))
                {
                    return Err(invalid("project descriptor does not declare UTF-8"));
                }
            }
            Event::Eof if depth == 0 && found_root => return Ok(()),
            Event::Eof if !found_root => return Err(invalid("project descriptor has no XML root")),
            _ => return Err(invalid("unexpected XML content in project descriptor")),
        }
        first_event = false;
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn invalid_xml(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}

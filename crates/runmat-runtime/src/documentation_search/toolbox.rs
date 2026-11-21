//! Resolve a documented toolbox folder through the invocation's selected path.

use super::selected::{Directory, PathFence};
use super::*;
use crate::builtins::common::path_state::PathOrigin;
use crate::builtins::io::repl_fs::xml::parse_flat_metadata_from_bytes;
use crate::context::host_allocation::CapturedHostAllocation;
use std::{
    future::{poll_fn, Future},
    path::{Component, PathBuf},
    task::Poll,
};

const MAX_SEARCH_ROOTS: usize = 2048;
const MAX_INFO_BYTES: usize = 64 * 1024;
const FIELDS: [&str; 6] = [
    "matlabrelease",
    "name",
    "type",
    "icon",
    "help_location",
    "help_contents_icon",
];

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalToolboxKind {
    Matlab,
    Package,
    Simulink,
    Blockset,
    LinksTargets,
    Other,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LocalToolboxDocumentation {
    pub name: String,
    pub kind: LocalToolboxKind,
    /// Release named by the author, not evidence of binary compatibility.
    pub authored_release: String,
}

impl LocalToolboxDocumentation {
    pub(super) fn is_valid(&self) -> bool {
        fn authored_text(text: &str) -> bool {
            !text.is_empty() && text.len() <= MAX_PATH_BYTES && !text.contains('\0')
        }
        authored_text(&self.name) && authored_text(&self.authored_release)
    }
}

pub(super) async fn resolve(
    runtime: &RuntimeContext,
    allocation: CapturedHostAllocation,
    folder: &str,
) -> BuiltinResult<(Directory, Option<LocalToolboxDocumentation>)> {
    if folder.is_empty() || folder.len() > MAX_PATH_BYTES || folder.contains('\0') {
        return Err(limit(
            "toolbox documentation folder must be nonempty literal path text",
        ));
    }
    runtime
        .service_ports()
        .require_selected_local_effect(runmat_types::EffectKind::EnvironmentRead)?;
    let owner = runtime
        .search_path()
        .ok_or_else(|| limit("no selected toolbox search path is available"))?;
    let (generation, entries) = owner
        .snapshot_bounded(MAX_SEARCH_ROOTS, MAX_PATH_BYTES)
        .map_err(failure)?;
    let installation = owner
        .installation_root_at(generation, MAX_PATH_BYTES)
        .map_err(failure)?;
    let folder = Path::new(folder);
    let paths: Vec<_> = std::iter::once(folder)
        .chain(entries.iter().map(|entry| Path::new(&entry.path)))
        .chain(installation.as_deref().map(Path::new))
        .collect();
    let selected = Directory::capture_with_paths(
        runtime,
        allocation,
        folder,
        &paths,
        Some(PathFence {
            owner: owner.clone(),
            generation,
        }),
    )
    .await?;
    let requested_absolute = selected.namespace().is_absolute(folder);
    if let Some(installation) = installation {
        if selected
            .search_root(runtime, Path::new(&installation), true)
            .await?
            .is_some_and(|root| selected.root().starts_with(root))
        {
            return Err(limit(
                "cannot index the selected installation documentation",
            ));
        }
    }
    let mut on_path = false;
    let mut metadata = None;
    let mut visited = BTreeSet::new();
    for entry in entries {
        if entry.path.contains('\0') {
            return Err(limit(
                "selected toolbox search path contains an invalid literal root",
            ));
        }
        let protected = entry.origin == PathOrigin::Installation;
        let Some(root) = selected
            .search_root(runtime, Path::new(&entry.path), protected)
            .await?
        else {
            continue;
        };
        if !selected.root().starts_with(&root) {
            continue;
        }
        if protected {
            return Err(limit(
                "cannot index the selected installation documentation",
            ));
        }
        if !visited.insert(root.clone()) {
            continue;
        }
        on_path |= selected.root() == root.as_path();
        let Some(bytes) = selected
            .read_info_xml(runtime, &root, MAX_INFO_BYTES)
            .await?
        else {
            continue;
        };
        let (info, location) = read_info(runtime, &selected, &bytes).await?;
        // Compare the authored relative location with the already selected
        // root. Never ask the provider to open a different path from XML.
        if location
            .as_ref()
            .is_some_and(|location| root.join(location).as_path() == selected.root())
        {
            if metadata.is_some() {
                return Err(limit(
                    "several selected toolboxes declare the same help folder",
                ));
            }
            metadata = Some(info);
        }
    }
    selected.check(runtime)?;
    if metadata.is_some() || (requested_absolute && on_path) {
        Ok((selected, metadata))
    } else {
        Err(limit(if requested_absolute {
            "absolute documentation folder must be an exact path entry or a selected toolbox's declared help folder"
        } else {
            "relative documentation folder must match an on-path toolbox's declared help_location"
        }))
    }
}

async fn read_info(
    runtime: &RuntimeContext,
    selected: &Directory,
    bytes: &[u8],
) -> BuiltinResult<(LocalToolboxDocumentation, Option<PathBuf>)> {
    let mut read = std::pin::pin!(parse_flat_metadata_from_bytes(
        runtime,
        bytes,
        "productinfo",
        FIELDS.len(),
    ));
    let fields = poll_fn(|cx| {
        if let Err(error) = selected.check(runtime) {
            return Poll::Ready(Err(error));
        }
        match read.as_mut().poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(result) => Poll::Ready(selected.check(runtime).and(result)),
        }
    })
    .await?;
    if fields.len() < 4
        || fields
            .iter()
            .zip(FIELDS)
            .any(|((name, _), expected)| name.as_str() != expected)
    {
        return Err(limit(
            "info.xml productinfo fields must appear in documented order",
        ));
    }
    let kind = match fields[2].1.trim() {
        "matlab" => LocalToolboxKind::Matlab,
        "toolbox" | "package" => LocalToolboxKind::Package,
        "simulink" => LocalToolboxKind::Simulink,
        "blockset" => LocalToolboxKind::Blockset,
        "links_targets" => LocalToolboxKind::LinksTargets,
        "other" => LocalToolboxKind::Other,
        _ => return Err(limit("info.xml contains an unsupported product type")),
    };
    let info = LocalToolboxDocumentation {
        name: fields[1].1.trim().to_owned(),
        kind,
        authored_release: fields[0].1.trim().to_owned(),
    };
    if !info.is_valid() {
        return Err(limit(
            "info.xml name or authored release is empty or too long",
        ));
    }
    let location = fields
        .get(4)
        .map(|(_, text)| within_toolbox_help_location(text.trim()))
        .transpose()?
        .flatten();
    Ok((info, location))
}

fn within_toolbox_help_location(text: &str) -> BuiltinResult<Option<PathBuf>> {
    if text.is_empty() || text.len() > MAX_PATH_BYTES || text.contains('\0') {
        return Err(limit(
            "info.xml help_location must be a nonempty relative folder path",
        ));
    }
    let mut relative = PathBuf::new();
    for part in Path::new(text).components() {
        match part {
            Component::Normal(name) if name.to_str().is_some_and(valid_component) => {
                relative.push(name)
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if !relative.pop() {
                    // The metadata is allowed to refer to a sibling for
                    // MATLAB. It does not grant RunMat broader access.
                    return Ok(None);
                }
            }
            _ => {
                return Err(limit(
                    "info.xml help_location must be a literal relative folder path",
                ))
            }
        }
    }
    Ok(Some(relative))
}

//! Capture, publication and receipt lookup for a scope inside a native mount.
//!
//! A caller with the in-process journal names a virtual root such as
//! `/.artifacts/fea`. The scope keeps its own journal and lock inside its
//! directory, exactly as coherent workspace access does for the same subtree,
//! so both routes publish into one journal. The mount-wide lock is held for
//! the whole operation, as coherent access holds it. A scope must resolve to a
//! directory inside the mount without symbolic links and outside the mount's
//! publication journal; anything else is refused before any effect.
use super::*;
use crate::workspace::*;

/// A resolved scope: the directory that acts as the workspace root, and the
/// mount-wide lock held while it is in use. The mount root itself has no
/// separate lock.
struct Scope {
    directory: PathBuf,
    _mount: Option<Guard>,
}

fn scope(mount: &Path, root: &Path, create: bool) -> io::Result<Scope> {
    let mut relative = PathBuf::new();
    for part in root.components() {
        match part {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => relative.push(name),
            Component::ParentDir | Component::Prefix(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "workspace root escapes its mount",
                ))
            }
        }
    }
    if relative.as_os_str().is_empty() {
        return Ok(Scope {
            directory: mount.to_path_buf(),
            _mount: None,
        });
    }
    let directory = confined(mount, &relative)?;
    protected(mount, &directory)?;
    if !create {
        match fs::symlink_metadata(&directory) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => return Err(invalid("workspace root is not a directory")),
            // A missing scope stays missing: reading or capturing it creates
            // nothing. A writable caller creates the directory and retries.
            Err(error) => return Err(error),
        }
    }
    Ok(Scope {
        _mount: guard(mount, true)?,
        directory,
    })
}

fn at_mount_root(root: &Path) -> bool {
    root.components()
        .all(|part| matches!(part, Component::RootDir | Component::CurDir))
}

pub(crate) fn capture(
    mount: &Path,
    mut request: WorkspaceCaptureRequest,
) -> io::Result<WorkspaceSnapshot> {
    if at_mount_root(&request.root) {
        return super::capture(mount, request);
    }
    let scope = scope(mount, &request.root, false)?;
    let root = std::mem::replace(&mut request.root, "/".into());
    let requested = request.excluded_subtrees.clone();
    let mut snapshot = super::capture(&scope.directory, request)?;
    // The scope's own journal is the provider's reservation, not part of the
    // caller's selection. Its exclusion still enters the revision, which the
    // publication recomputes the same way.
    snapshot
        .excluded_subtrees
        .retain(|path| path != Path::new(JOURNAL) || requested.contains(path));
    snapshot.root = root;
    Ok(snapshot)
}

pub(crate) async fn publish(
    mount: &Path,
    mut request: WorkspacePublicationRequest,
    budget: WorkspaceBudget,
) -> io::Result<WorkspacePublicationOutcome> {
    if at_mount_root(&request.root) {
        return super::publish(mount, request, budget).await;
    }
    let scope = scope(mount, &request.root, true)?;
    request.root = "/".into();
    super::publish(&scope.directory, request, budget).await
}

pub(crate) fn lookup(
    mount: &Path,
    request: &WorkspacePublicationRequest,
) -> io::Result<Option<WorkspacePublicationOutcome>> {
    if at_mount_root(&request.root) {
        return super::lookup(mount, request);
    }
    let scope = match scope(mount, &request.root, false) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        scope => scope?,
    };
    let mut request = request.clone();
    request.root = "/".into();
    super::lookup(&scope.directory, &request)
}

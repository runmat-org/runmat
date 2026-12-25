//! Capture, publication and receipt lookup for a scope inside a native mount.
//!
//! A caller with the in-process journal names a virtual root such as
//! `/.artifacts/fea`. The scope keeps its own journal and lock inside its
//! directory, exactly as coherent workspace access does for the same subtree,
//! so both routes publish into one journal. The mount-wide lock is held for
//! the whole operation, as coherent access holds it. A scope must resolve to a
//! directory inside the mount without symbolic links and outside the mount's
//! publication journal; anything else is refused before any effect. A scope
//! may contain the mount's journal, as `/.artifacts` does. That journal is
//! then left out of the scope's capture and publication like the scope's own:
//! it is never captured, written or removed through the scope.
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
    // A scope may be a journal ancestor such as `.artifacts`; selecting it
    // destroys nothing. A scope inside the journal is refused.
    protected_contents(mount, &directory)?;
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

impl Scope {
    /// The mount's journal relative to this scope, when the scope contains it.
    fn mount_journal(&self, mount: &Path) -> Option<PathBuf> {
        if self.directory == mount {
            return None;
        }
        mount
            .join(JOURNAL)
            .strip_prefix(&self.directory)
            .ok()
            .map(Path::to_path_buf)
    }
}

/// Leave the mount's journal out of a scope that contains it. The exclusion
/// enters the revision on capture and publication alike.
fn exclude(excluded: &mut Vec<PathBuf>, journal: Option<&PathBuf>) {
    if let Some(journal) = journal {
        if !excluded.contains(journal) {
            excluded.push(journal.clone());
        }
    }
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
    let mount_journal = scope.mount_journal(mount);
    exclude(&mut request.excluded_subtrees, mount_journal.as_ref());
    let mut snapshot = super::capture(&scope.directory, request)?;
    // The scope's own journal and a mount journal inside the scope are the
    // provider's reservations, not part of the caller's selection. Their
    // exclusions still enter the revision, which the publication recomputes
    // the same way.
    snapshot.excluded_subtrees.retain(|path| {
        (path != Path::new(JOURNAL) && Some(path) != mount_journal.as_ref())
            || requested.contains(path)
    });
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
    let mount_journal = scope.mount_journal(mount);
    for edit in &request.edits {
        let paths = match edit {
            WorkspaceEdit::Write { path, .. } | WorkspaceEdit::Remove { path } => vec![path],
            WorkspaceEdit::Rename { from, to } => vec![from, to],
        };
        for path in paths {
            protected_contents(mount, &confined(&scope.directory, path)?)?;
        }
    }
    exclude(&mut request.excluded_subtrees, mount_journal.as_ref());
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
    exclude(
        &mut request.excluded_subtrees,
        scope.mount_journal(mount).as_ref(),
    );
    request.root = "/".into();
    super::lookup(&scope.directory, &request)
}

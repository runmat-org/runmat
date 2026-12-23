use std::path::{Path, PathBuf};

pub(crate) fn resolve() -> PathBuf {
    select(
        crate::builtins::common::env::var("RUNMAT_ROOT")
            .ok()
            .map(PathBuf::from),
        executable_path(),
        runmat_filesystem::current_dir().ok(),
    )
}

/// Factory search-path contribution known independently of the implicit
/// current directory. The executable/configured installation root is captured
/// by the session; an absent root is not replaced by ".". The root must be
/// absolute in `namespace`, the captured provider's path grammar: the
/// executable's folder is a host path, which names nothing under a virtual
/// provider on Windows (`E:\target\debug`), so it contributes no folder there.
pub(crate) fn configured_factory_root(
    namespace: runmat_filesystem::FsPathNamespace,
    cwd: &Path,
) -> Option<PathBuf> {
    let configured = crate::builtins::common::env::var("RUNMAT_ROOT")
        .ok()
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty());
    select_factory(namespace, configured, executable_path(), cwd)
}

fn select_factory(
    namespace: runmat_filesystem::FsPathNamespace,
    configured: Option<PathBuf>,
    executable: Option<PathBuf>,
    cwd: &Path,
) -> Option<PathBuf> {
    configured
        .map(|path| {
            if namespace.is_absolute(&path) {
                path
            } else {
                cwd.join(path)
            }
        })
        .or_else(|| executable.and_then(|path| path.parent().map(Path::to_path_buf)))
        .filter(|root| namespace.is_absolute(root))
}

fn select(
    configured: Option<PathBuf>,
    executable: Option<PathBuf>,
    current: Option<PathBuf>,
) -> PathBuf {
    configured
        .filter(|path| !path.as_os_str().is_empty())
        .or_else(|| executable.and_then(|path| path.parent().map(Path::to_path_buf)))
        .or(current)
        .unwrap_or_else(|| PathBuf::from("."))
}

#[cfg(not(target_arch = "wasm32"))]
fn executable_path() -> Option<PathBuf> {
    std::env::current_exe().ok()
}

#[cfg(target_arch = "wasm32")]
fn executable_path() -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests;

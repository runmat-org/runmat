use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Weak};

use crate::FsProvider;

/// Paths resolved by the existing invocation/host selection, plus its
/// exact filesystem owner. A cloned provider alone cannot distinguish two
/// invocations that happen to share it.
pub struct CapturedProviderPaths {
    provider: Arc<dyn FsProvider>,
    invocation: Option<crate::invocation::InvocationFilesystem>,
    resource: Option<crate::CapturedFsResourceLease>,
    /// The paths are remote locations served by `provider`.
    remote: Option<PathBuf>,
}

impl CapturedProviderPaths {
    pub fn capture(paths: &[&Path]) -> io::Result<(Self, Vec<PathBuf>)> {
        use crate::invocation::InvocationFilesystemSelection;
        let invocation = match crate::invocation::selected() {
            Some(InvocationFilesystemSelection::Selected(owner)) => Some(owner),
            Some(InvocationFilesystemSelection::Denied { .. }) => {
                return Err(crate::invocation::denied_environment())
            }
            None => None,
        };
        let (provider, directory) = capture_provider_for_paths(paths)?;
        let namespace = provider.path_namespace();
        let resolved = paths
            .iter()
            .map(|path| {
                resolve_with_cwd(namespace, path, directory.clone(), || {
                    Err(crate::captured_read::missing_directory())
                })
            })
            .collect::<io::Result<_>>()?;
        let remote = paths
            .first()
            .filter(|path| crate::remote_location::is_remote_location(path))
            .map(|path| path.to_path_buf());
        let resource = if remote.is_some() {
            None
        } else {
            crate::capture_resource_lease_for_effect(Arc::clone(&provider))?
        };
        let captured = Self {
            provider,
            invocation,
            resource,
            remote,
        };
        captured.check()?;
        Ok((captured, resolved))
    }

    pub fn provider(&self) -> &Arc<dyn FsProvider> {
        &self.provider
    }

    /// Compare one grant-free weak identity with this operation's provider.
    pub fn matches_provider_identity(&self, original: &Weak<dyn Send + Sync>) -> bool {
        original.ptr_eq(&provider_identity(&self.provider))
    }

    pub fn resource_revision(&self) -> Option<[u8; 32]> {
        self.resource
            .as_ref()
            .map(|lease| *lease.contract().revision.bytes())
    }

    /// Revalidate authority without re-resolving paths or adopting a new CWD.
    pub fn check(&self) -> io::Result<()> {
        use crate::invocation::InvocationFilesystemSelection;
        if let Some(path) = &self.remote {
            // Still routed, to the same storage provider.
            let current = crate::remote_location::route(path)
                .expect("remote location")?
                .0;
            if !Arc::ptr_eq(&self.provider, &current) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "original filesystem authority is no longer selected",
                ));
            }
            return Ok(());
        }
        let matches_invocation = match (&self.invocation, crate::invocation::selected()) {
            (Some(original), Some(InvocationFilesystemSelection::Selected(current))) => {
                original.same_owner(&current)
            }
            (None, None) => true,
            _ => false,
        };
        if !matches_invocation
            || !Arc::ptr_eq(&self.provider, &snapshot_provider()?.0)
            || self
                .resource
                .as_ref()
                .is_some_and(|lease| !lease.is_valid())
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "original filesystem authority is no longer selected",
            ));
        }
        Ok(())
    }
}

/// The erased identity has no filesystem operations and never keeps an old
/// provider selected or alive. It may only be compared with another capture.
pub(crate) fn provider_identity(provider: &Arc<dyn FsProvider>) -> Weak<dyn Send + Sync> {
    Arc::downgrade(provider) as Weak<dyn Send + Sync>
}

pub(crate) const MAX_PORTABLE_RELATIVE_BYTES: usize = 4096;

/// Validate the portable spelling used by selected relative file grants.
/// Each component is nonempty; paths cannot contain a prefix or traversal.
pub fn is_portable_relative(name: &str) -> bool {
    name.len() <= MAX_PORTABLE_RELATIVE_BYTES
        && !name.contains(['\\', '\0', ':'])
        && name
            .split('/')
            .all(|part| !part.is_empty() && !matches!(part, "." | ".."))
}

/// Resolve virtual path components from `/`, rejecting traversal above it.
/// The result is spelled with `/` on every host: a virtual path is not a host
/// path, so it never takes the host separator (`\` on Windows).
pub fn normalize_virtual_path(path: &Path) -> io::Result<PathBuf> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "path prefixes are not supported by a virtual filesystem",
                ));
            }
            Component::RootDir => parts.clear(),
            Component::CurDir => {}
            Component::ParentDir => {
                if parts.pop().is_none() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "parent directory traversal is not allowed",
                    ));
                }
            }
            Component::Normal(part) => parts.push(part),
        }
    }
    let mut normalized = std::ffi::OsString::from("/");
    for (index, part) in parts.into_iter().enumerate() {
        if index > 0 {
            normalized.push("/");
        }
        normalized.push(part);
    }
    Ok(PathBuf::from(normalized))
}

/// Report a provider path as the logical `/`-separated string that records,
/// manifests, operation data and other providers exchange. Paths built with
/// `PathBuf` joins carry the host separator (`\` on Windows); this replaces the
/// host separator with `/` so a project path reads identically on every OS.
/// A `\` inside a file name on a `/`-separator host is kept.
pub fn logical_path_string(path: &Path) -> String {
    let host_path = matches!(
        path.components().next(),
        Some(std::path::Component::Prefix(_))
    );
    with_logical_separators(
        &path.to_string_lossy(),
        std::path::MAIN_SEPARATOR,
        host_path,
    )
}

/// A path that starts with a host prefix (a Windows drive, UNC share or
/// verbatim `\\?\` path) is a host filesystem path: it keeps its native
/// spelling, because rewriting a verbatim prefix changes what it names.
/// Project-relative and rooted logical paths use '/' separators.
fn with_logical_separators(text: &str, host_separator: char, host_path: bool) -> String {
    if host_separator == '/' || host_path {
        text.to_owned()
    } else {
        text.replace(host_separator, "/")
    }
}

/// The ordinary spelling of a Windows host path written with a verbatim
/// prefix: `\\?\C:\data\a.m` is `C:\data\a.m` and `\\?\UNC\server\share\a.m`
/// is `\\server\share\a.m`. Other paths, including virtual and remote paths,
/// come back unchanged.
///
/// `std::fs::canonicalize` returns verbatim paths on Windows, while the
/// process working directory and user-typed paths use the ordinary spelling.
/// Callers that compare, key or display a canonical host path use this so
/// that both spellings of one file agree. A verbatim path keeps its prefix
/// when the ordinary spelling would name a different file or exceed the
/// legacy length limit: a component ending in `.` or space, a reserved device
/// name, a `/` inside a component, or 260 or more characters.
pub fn ordinary_host_path(path: &Path) -> PathBuf {
    match path.to_str().and_then(ordinary_verbatim_text) {
        Some(ordinary) => PathBuf::from(ordinary),
        None => path.to_path_buf(),
    }
}

/// Text form of [`ordinary_host_path`]; `None` when `text` has no verbatim
/// prefix or has no equivalent ordinary spelling. Pure text, so it behaves
/// the same on every host OS.
fn ordinary_verbatim_text(text: &str) -> Option<String> {
    const LEGACY_MAX_PATH: usize = 260;
    let rest = text.strip_prefix(r"\\?\")?;
    let (ordinary, body) = if let Some(unc) = rest
        .strip_prefix(r"UNC\")
        .or_else(|| rest.strip_prefix(r"unc\"))
    {
        (format!(r"\\{unc}"), unc)
    } else {
        let bytes = rest.as_bytes();
        let drive = bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2] == b'\\';
        if !drive {
            return None;
        }
        (rest.to_owned(), &rest[3..])
    };
    let representable = ordinary.len() < LEGACY_MAX_PATH
        && !body.contains('/')
        && body
            .split('\\')
            .filter(|part| !part.is_empty())
            .all(|part| {
                !matches!(part, "." | "..")
                    && !part.ends_with(['.', ' '])
                    && !is_reserved_device_name(part)
            });
    representable.then_some(ordinary)
}

fn is_reserved_device_name(component: &str) -> bool {
    let stem = component
        .split('.')
        .next()
        .unwrap_or(component)
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    let port = stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"));
    port.is_some_and(|digit| {
        matches!(
            digit,
            "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "\u{b9}" | "\u{b2}" | "\u{b3}"
        )
    })
}

/// Join one entry name below `folder`. A remote location keeps `/`
/// separators on every host (`s3://bucket/data` + `a.csv` is
/// `s3://bucket/data/a.csv`); a host or virtual folder uses `Path::join`.
pub fn join_child_path(folder: &Path, name: &std::ffi::OsStr) -> PathBuf {
    if crate::remote_location::is_remote_location(folder) {
        if let (Some(folder), Some(name)) = (folder.to_str(), name.to_str()) {
            return PathBuf::from(format!("{}/{name}", folder.trim_end_matches('/')));
        }
    }
    folder.join(name)
}

/// Whether `path` names its location without a working directory, in the
/// grammar of the filesystem provider selected now (see
/// [`crate::current_provider`]). On a Windows host a selected virtual
/// provider treats `/project/a.m` as absolute, and the native provider
/// treats `C:\project\a.m`, `\\server\share\a.m` and `\\?\C:\project\a.m` as
/// absolute.
pub fn is_absolute_in_selected_namespace(path: &Path) -> bool {
    crate::current_provider().path_namespace().is_absolute(path)
}

/// Absolute-path grammar owned by a filesystem provider. A rooted virtual
/// path is independent of process CWD even on native Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsPathNamespace {
    NativeOs,
    VirtualRooted,
}

impl FsPathNamespace {
    pub fn is_absolute(self, path: &Path) -> bool {
        // A remote location is absolute in every namespace: it never joins
        // the current folder.
        if crate::remote_location::is_remote_location(path) {
            return true;
        }
        match self {
            Self::NativeOs => path.is_absolute(),
            Self::VirtualRooted => {
                path.has_root() && !matches!(path.components().next(), Some(Component::Prefix(_)))
            }
        }
    }
}

fn snapshot_provider() -> io::Result<(Arc<dyn FsProvider>, Option<PathBuf>)> {
    if let Some((provider, directory)) = crate::invocation::snapshot() {
        return Ok((crate::captured_read::selected_view(&provider)?, directory));
    }
    if let Some(selected) = crate::captured_read::snapshot() {
        return Ok(selected);
    }
    Ok(crate::ambient_state())
}

fn captured_cwd(virtual_dir: Option<PathBuf>) -> io::Result<PathBuf> {
    if let Some(dir) = virtual_dir {
        return Ok(dir);
    }
    if crate::captured_read::snapshot().is_some() {
        return Err(crate::captured_read::missing_directory());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::current_dir()
    }
    #[cfg(target_arch = "wasm32")]
    {
        Ok(PathBuf::from("/"))
    }
}

fn resolve_with_cwd(
    namespace: FsPathNamespace,
    path: &Path,
    virtual_dir: Option<PathBuf>,
    fallback: impl FnOnce() -> io::Result<PathBuf>,
) -> io::Result<PathBuf> {
    if namespace.is_absolute(path) {
        return Ok(path.to_path_buf());
    }
    Ok(virtual_dir.map_or_else(fallback, Ok)?.join(path))
}

/// Capture path and provider as one authority. Provider callbacks and process
/// CWD lookup occur after releasing the registry lock. Absolute paths need no
/// working-directory service.
pub fn capture_provider_path(path: &Path) -> io::Result<(Arc<dyn FsProvider>, PathBuf)> {
    if let Some(routed) = crate::remote_location::route(path) {
        return routed;
    }
    let (provider, virtual_dir) = snapshot_provider()?;
    let resolved = resolve_with_cwd(provider.path_namespace(), path, virtual_dir, || {
        captured_cwd(None)
    })?;
    Ok((provider, resolved))
}

/// Resolve a local file URL under the same selected provider that will read it.
/// The URL has no authority to change the provider or select a network share.
pub fn capture_provider_file_url(url: &url::Url) -> io::Result<(Arc<dyn FsProvider>, PathBuf)> {
    let (provider, _) = snapshot_provider()?;
    let path = local_file_url_path(url, provider.path_namespace())?;
    Ok((provider, path))
}

fn local_file_url_path(url: &url::Url, namespace: FsPathNamespace) -> io::Result<PathBuf> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "invalid local file URL");
    if url.scheme() != "file" || url.has_host() || !url.path().starts_with('/') {
        return Err(invalid());
    }
    let mut decoded = Vec::new();
    decoded
        .try_reserve_exact(url.path().len())
        .map_err(io::Error::other)?;
    let mut bytes = url.path().bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let hex = |value: u8| char::from(value).to_digit(16).map(|digit| digit as u8);
            let hi = bytes.next().and_then(hex).ok_or_else(invalid)?;
            let lo = bytes.next().and_then(hex).ok_or_else(invalid)?;
            let byte = hi * 16 + lo;
            // A percent escape names a byte in one path component. Letting
            // it produce a separator changes the provider's path geometry.
            if matches!(byte, 0 | b'/' | b'\\') {
                return Err(invalid());
            }
            decoded.push(byte);
        } else {
            decoded.push(byte);
        }
    }
    let decoded = String::from_utf8(decoded).map_err(|_| invalid())?;
    if decoded.starts_with("//") {
        return Err(invalid());
    }
    #[cfg(windows)]
    let path = if namespace == FsPathNamespace::NativeOs {
        // Strip the URL root before a drive letter, never for a virtual path.
        let drive = &decoded[1..];
        if !matches!(drive.as_bytes(), [letter, b':', b'/', ..] if letter.is_ascii_alphabetic()) {
            return Err(invalid());
        }
        PathBuf::from(drive)
    } else {
        PathBuf::from(decoded)
    };
    #[cfg(not(windows))]
    let path = PathBuf::from(decoded);

    if !namespace.is_absolute(&path) {
        return Err(invalid());
    }
    Ok(path)
}

/// The provider for a path that an owner resolves after it captured
/// `captured` (and its current folder): the remote backend for a remote
/// location, else `captured`. Owners that capture before their file name is
/// known use this so that a remote location never reaches a local provider.
pub fn provider_for_captured_path(
    captured: &Arc<dyn FsProvider>,
    path: &Path,
) -> io::Result<Arc<dyn FsProvider>> {
    match crate::remote_location::route(path) {
        Some(routed) => Ok(routed?.0),
        None => Ok(Arc::clone(captured)),
    }
}

/// One provider for a set of paths that includes remote locations. `None`
/// when no path is remote. All paths must route to the same storage
/// location; a mix of local and remote paths, or of two storage locations,
/// fails with `CrossesDevices` (callers that copy between them read from
/// one provider and write to the other).
fn route_remote_set(paths: &[&Path]) -> io::Result<Option<Arc<dyn FsProvider>>> {
    if !paths
        .iter()
        .any(|path| crate::remote_location::is_remote_location(path))
    {
        return Ok(None);
    }
    let mut selected: Option<Arc<dyn FsProvider>> = None;
    for path in paths {
        let provider = match crate::remote_location::route(path) {
            Some(routed) => routed?.0,
            None => return Err(crosses(paths)),
        };
        match &selected {
            Some(existing) if !Arc::ptr_eq(existing, &provider) => return Err(crosses(paths)),
            Some(_) => {}
            None => selected = Some(provider),
        }
    }
    Ok(selected)
}

fn crosses(paths: &[&Path]) -> io::Error {
    let names: Vec<String> = paths
        .iter()
        .map(|path| path.display().to_string())
        .collect();
    io::Error::new(
        io::ErrorKind::CrossesDevices,
        format!(
            "these paths are in different storage locations: {}",
            names.join(", ")
        ),
    )
}

/// Capture one provider and only the CWD demanded by the known path set.
/// Callers with a path materialized later must explicitly capture CWD then.
pub fn capture_provider_for_paths(
    paths: &[&Path],
) -> io::Result<(Arc<dyn FsProvider>, Option<PathBuf>)> {
    if let Some(provider) = route_remote_set(paths)? {
        return Ok((provider, None));
    }
    let (provider, virtual_dir) = snapshot_provider()?;
    let namespace = provider.path_namespace();
    let cwd = if paths.iter().all(|path| namespace.is_absolute(path)) {
        None
    } else {
        Some(captured_cwd(virtual_dir)?)
    };
    Ok((provider, cwd))
}

pub(super) fn capture_provider_pair(
    from: &Path,
    to: &Path,
) -> io::Result<(Arc<dyn FsProvider>, PathBuf, PathBuf)> {
    if let Some(provider) = route_remote_set(&[from, to])? {
        return Ok((provider, from.to_path_buf(), to.to_path_buf()));
    }
    let (provider, virtual_dir) = snapshot_provider()?;
    let namespace = provider.path_namespace();
    let cwd = if namespace.is_absolute(from) && namespace.is_absolute(to) {
        None
    } else {
        Some(captured_cwd(virtual_dir)?)
    };
    let resolve = |path: &Path| {
        if namespace.is_absolute(path) {
            path.to_path_buf()
        } else {
            cwd.as_ref()
                .expect("relative path requires captured CWD")
                .join(path)
        }
    };
    Ok((provider, resolve(from), resolve(to)))
}

pub(super) fn capture_provider_many(
    paths: &[PathBuf],
) -> io::Result<(Arc<dyn FsProvider>, Vec<PathBuf>)> {
    let borrowed: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    if let Some(provider) = route_remote_set(&borrowed)? {
        return Ok((provider, paths.to_vec()));
    }
    let (provider, virtual_dir) = snapshot_provider()?;
    let namespace = provider.path_namespace();
    let cwd = if paths.iter().all(|path| namespace.is_absolute(path)) {
        None
    } else {
        Some(captured_cwd(virtual_dir)?)
    };
    let resolved = paths
        .iter()
        .map(|path| {
            if namespace.is_absolute(path) {
                path.clone()
            } else {
                cwd.as_ref()
                    .expect("relative path requires captured CWD")
                    .join(path)
            }
        })
        .collect();
    Ok((provider, resolved))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{provider_override_lock, replace_provider, File, MemoryFsProvider};
    use std::io::{ErrorKind, Read};

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn virtual_paths_are_spelled_with_slashes_on_every_host() {
        // A host join gives `\` separators on Windows; the virtual path does not.
        let joined = Path::new("/project").join("src").join("a.m");
        let normalized = normalize_virtual_path(&joined).unwrap();
        assert_eq!(normalized.to_str(), Some("/project/src/a.m"));
        let traversed = normalize_virtual_path(Path::new("/project/./lib/../src/a.m")).unwrap();
        assert_eq!(traversed.to_str(), Some("/project/src/a.m"));
        assert_eq!(
            normalize_virtual_path(Path::new("")).unwrap().to_str(),
            Some("/")
        );
        assert!(normalize_virtual_path(Path::new("/..")).is_err());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn logical_path_strings_use_slash_separators() {
        assert_eq!(
            with_logical_separators(r"/.artifacts\studies\sweeps\sweep_a\plan.json", '\\', false),
            "/.artifacts/studies/sweeps/sweep_a/plan.json"
        );
        assert_eq!(
            with_logical_separators(r"/.artifacts/name\with\backslash", '/', false),
            r"/.artifacts/name\with\backslash"
        );
        // Host paths keep their native spelling, including verbatim prefixes.
        for host in [
            r"\\?\C:\Users\ci\store\publications\abc\manifest.json",
            r"C:\Users\ci\store\manifest.json",
        ] {
            assert_eq!(with_logical_separators(host, '\\', true), host);
        }
        let joined = PathBuf::from("/.artifacts")
            .join("studies")
            .join("sweeps")
            .join("plan.json");
        assert!(
            joined.to_string_lossy().contains(std::path::MAIN_SEPARATOR),
            "the join uses the host separator"
        );
        assert_eq!(
            logical_path_string(&joined),
            "/.artifacts/studies/sweeps/plan.json"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn relative_paths_require_working_directory_capture() {
        for path in ["", ".", "data.bin", "folder/data.bin"] {
            assert!(!FsPathNamespace::NativeOs.is_absolute(Path::new(path)));
            assert!(!FsPathNamespace::VirtualRooted.is_absolute(Path::new(path)));
        }
    }

    #[cfg(all(not(windows), not(target_arch = "wasm32")))]
    #[test]
    fn rooted_provider_paths_are_absolute() {
        for path in ["/", "/data.bin", "/folder/data.bin"] {
            assert!(FsPathNamespace::NativeOs.is_absolute(Path::new(path)));
            assert!(FsPathNamespace::VirtualRooted.is_absolute(Path::new(path)));
        }
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test::wasm_bindgen_test]
    fn browser_virtual_roots_do_not_depend_on_os_absolute_rules() {
        assert!(FsPathNamespace::VirtualRooted.is_absolute(Path::new("/data.bin")));
    }

    #[cfg(windows)]
    #[test]
    fn windows_paths_require_drive_or_network_qualification() {
        assert_eq!(
            MemoryFsProvider::new().path_namespace(),
            FsPathNamespace::VirtualRooted
        );
        assert_eq!(
            crate::NativeFsProvider.path_namespace(),
            FsPathNamespace::NativeOs
        );
        assert!(!FsPathNamespace::NativeOs.is_absolute(Path::new(r"\folder\data.bin")));
        assert!(FsPathNamespace::VirtualRooted.is_absolute(Path::new(r"\folder\data.bin")));
        assert!(FsPathNamespace::NativeOs.is_absolute(Path::new(r"C:\folder\data.bin")));
        assert!(FsPathNamespace::NativeOs.is_absolute(Path::new(r"\\server\share\data.bin")));
        assert!(!FsPathNamespace::VirtualRooted.is_absolute(Path::new(r"C:\folder\data.bin")));
        for host in [
            r"C:/folder/data.bin",
            r"\\?\C:\folder\data.bin",
            r"\\?\UNC\server\share\data.bin",
        ] {
            assert!(
                FsPathNamespace::NativeOs.is_absolute(Path::new(host)),
                "{host}"
            );
            assert!(
                !FsPathNamespace::VirtualRooted.is_absolute(Path::new(host)),
                "{host}"
            );
        }
        assert!(!FsPathNamespace::NativeOs.is_absolute(Path::new("C:folder")));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn verbatim_host_paths_have_one_ordinary_spelling() {
        for (verbatim, ordinary) in [
            (r"\\?\C:\work\a.m", r"C:\work\a.m"),
            (r"\\?\d:\", r"d:\"),
            (r"\\?\UNC\server\share\a.m", r"\\server\share\a.m"),
        ] {
            assert_eq!(
                ordinary_verbatim_text(verbatim).as_deref(),
                Some(ordinary),
                "{verbatim}"
            );
        }
        // Spellings that the ordinary form would change keep the prefix.
        let long = format!(r"\\?\C:\{}", "a".repeat(300));
        for verbatim in [
            r"\\?\C:\work\trailing.",
            r"\\?\C:\work\space \a.m",
            r"\\?\C:\work\NUL.txt",
            r"\\?\C:\work\com1",
            r"\\?\C:\work\..\a.m",
            r"\\?\C:\work/a.m",
            r"\\?\Volume{0000}\a.m",
            long.as_str(),
        ] {
            assert_eq!(ordinary_verbatim_text(verbatim), None, "{verbatim}");
        }
        for unchanged in [
            r"C:\work\a.m",
            "/work/a.m",
            r"\\server\share\a.m",
            "s3://b/k",
        ] {
            assert_eq!(ordinary_verbatim_text(unchanged), None, "{unchanged}");
            assert_eq!(
                ordinary_host_path(Path::new(unchanged)),
                Path::new(unchanged)
            );
        }
        assert!(!is_reserved_device_name("console.m"));
        assert!(!is_reserved_device_name("com10"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn remote_children_join_with_slashes_on_every_host() {
        use std::ffi::OsStr;
        assert_eq!(
            join_child_path(
                Path::new("runmat-server://acme/wing/made"),
                OsStr::new("one.txt")
            ),
            Path::new("runmat-server://acme/wing/made/one.txt")
        );
        assert_eq!(
            join_child_path(Path::new("s3://bucket/data/"), OsStr::new("a.csv")),
            Path::new("s3://bucket/data/a.csv")
        );
        assert_eq!(
            join_child_path(Path::new("/project"), OsStr::new("a.csv")),
            Path::new("/project").join("a.csv")
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn captured_virtual_root_keeps_original_provider_after_swap() {
        let _lock = provider_override_lock();
        let first = Arc::new(MemoryFsProvider::with_current_dir("/reports"));
        let second = Arc::new(MemoryFsProvider::with_current_dir("/reports"));
        first
            .write_project_path("/reports/data.txt", b"first")
            .unwrap();
        second
            .write_project_path("/reports/data.txt", b"second")
            .unwrap();
        let _first = replace_provider(first.clone());
        let (provider, path) = capture_provider_path(Path::new("/reports/data.txt")).unwrap();
        let first_dyn: Arc<dyn FsProvider> = first.clone();
        assert!(Arc::ptr_eq(&provider, &first_dyn));
        let _second = replace_provider(second);
        let mut file = File::open_on(provider.as_ref(), &path).unwrap();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"first");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn captured_open_rejects_relative_path_before_provider_effect() {
        let provider = MemoryFsProvider::with_current_dir("/reports");
        assert_eq!(
            File::open_on(&provider, Path::new("data.txt"))
                .expect_err("relative captured path is invalid")
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            futures::executor::block_on(File::open_async_on(&provider, Path::new("data.txt")))
                .expect_err("relative captured path is invalid")
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn rooted_virtual_path_does_not_request_unavailable_cwd() {
        let root = Path::new("/data.txt");
        let resolved = resolve_with_cwd(FsPathNamespace::VirtualRooted, root, None, || {
            Err(io::Error::other("CWD is unavailable"))
        })
        .expect("rooted path does not need CWD");
        assert_eq!(resolved, root);
        assert_eq!(
            resolve_with_cwd(
                FsPathNamespace::VirtualRooted,
                Path::new("data.txt"),
                None,
                || { Err(io::Error::other("CWD is unavailable")) }
            )
            .unwrap_err()
            .to_string(),
            "CWD is unavailable"
        );
    }
}

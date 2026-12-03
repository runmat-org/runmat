//! Read-only snapshots of one document and a host-admitted set of relative
//! resources. The selected host, not Runtime, owns the presentation origin.
#[cfg(feature = "linux-passive-web")]
use super::passive_document;
use super::{WebFileLocation, MAX_VIEWER_DOCUMENT_BYTES};
use crate::context::{
    host_allocation::require_unbounded_workspace, selected_file_input::read_exact_extent,
    RuntimeContext,
};
use crate::RuntimeError;
use bytes::Bytes;
use runmat_execution::CancellationToken;
use runmat_filesystem as fs;
use runmat_process_host::local_document::MAX_PASSIVE_ASSETS;
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Weak,
    },
};

const MAX_RESOURCE_PATH_BYTES: usize = 1024;

#[derive(Clone, Copy)]
enum DocumentAssets<'a> {
    Explicit(&'a [WebDocumentResourcePath]),
    #[cfg(feature = "linux-passive-web")]
    Passive,
}

/// One normalized relative resource name. A host transport must decode the
/// URL path exactly once, before constructing this key.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct WebDocumentResourcePath(PathBuf);

impl WebDocumentResourcePath {
    pub fn from_decoded(name: &str) -> io::Result<Self> {
        if !runmat_process_host::local_document::is_resource_name(name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a confined relative HTML resource name",
            ));
        }
        Ok(Self(PathBuf::from(name)))
    }

    /// A normalized relative resource path; never an OS filesystem path.
    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

/// A selected session's prepared document, independent of any browser origin.
/// The host must retain this lease through display and retire it on expiry or
/// an abandoned launch. No web origin or launch is created by this type.
pub struct SelectedWebDocumentLease {
    authority: DocumentAuthority,
    retired: AtomicBool,
    primary: WebDocumentResourcePath,
    query: Option<String>,
    fragment: Option<String>,
    resources: BTreeMap<WebDocumentResourcePath, Bytes>,
}

impl SelectedWebDocumentLease {
    pub fn primary(&self) -> &WebDocumentResourcePath {
        &self.primary
    }

    pub fn query(&self) -> Option<&str> {
        self.query.as_deref()
    }

    pub fn fragment(&self) -> Option<&str> {
        self.fragment.as_deref()
    }

    pub fn check_original_invocation(&self, runtime: &RuntimeContext) -> io::Result<()> {
        if !self.authority.session.ptr_eq(&runtime.session_lease())
            || !self
                .authority
                .cancellation
                .same_generation(&runtime.cancellation())
        {
            return Err(retired());
        }
        let _selected = runtime.enter();
        let (provider, _) = fs::capture_provider_for_paths(&[])?;
        if !Arc::ptr_eq(&provider, self.authority.provider.provider()) {
            return Err(retired());
        }
        self.check_current()
    }

    /// Serve only a key admitted and snapshotted at preparation. Never open a
    /// resource name supplied by a browser against the live workspace.
    pub fn resource(&self, path: &WebDocumentResourcePath) -> io::Result<Option<&[u8]>> {
        self.check_current()?;
        Ok(self.resources.get(path).map(Bytes::as_ref))
    }

    /// Project immutable bytes into the selected native presenter's transport.
    /// The host still owns socket lifetime, consent and acknowledged launch.
    pub fn snapshot_for_local_origin(
        &self,
        runtime: &RuntimeContext,
    ) -> io::Result<runmat_process_host::local_document::LocalDocumentSnapshot> {
        self.check_original_invocation(runtime)?;
        fn key(path: &WebDocumentResourcePath) -> &str {
            path.as_path()
                .to_str()
                .expect("admitted UTF-8 resource key")
        }
        let snapshot = runmat_process_host::local_document::LocalDocumentSnapshot::new(
            key(&self.primary),
            self.resources
                .iter()
                .map(|(path, body)| (key(path).to_owned(), body.clone())),
        )?;
        self.check_original_invocation(runtime)?;
        Ok(snapshot)
    }

    pub fn retire(&self) {
        self.retired.store(true, Ordering::Release);
    }

    pub fn check_current(&self) -> io::Result<()> {
        if self.retired.load(Ordering::Acquire) {
            return Err(retired());
        }
        self.authority.check()
    }
}

struct DocumentAuthority {
    session: Weak<()>,
    cancellation: CancellationToken,
    provider: fs::CapturedFsResourceLease,
    directory: Arc<fs::FsScopedInputDirectory>,
}

impl DocumentAuthority {
    fn check(&self) -> io::Result<()> {
        if self.session.strong_count() == 0
            || self.cancellation.is_cancelled()
            || !self.provider.is_valid()
        {
            return Err(retired());
        }
        self.directory.check_current()
    }

    fn snapshot(
        &self,
        resource: &WebDocumentResourcePath,
        remaining: &mut usize,
    ) -> io::Result<Bytes> {
        self.check()?;
        let source = self.directory.open_member(resource.as_path())?;
        let size = usize::try_from(source.opened_extent())
            .ok()
            .filter(|size| *size <= *remaining)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "HTML document and assets exceed the selected byte limit",
                )
            })?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(io::Error::other)?;
        bytes.resize(size, 0);
        read_exact_extent(source, &mut bytes, "HTML document", || self.check())?;
        self.check()?;
        *remaining -= size;
        Ok(bytes.into())
    }
}

impl RuntimeContext {
    /// Prepare the exact selected HTML document plus resources explicitly
    /// admitted by its host. The byte limit is aggregate, including the HTML.
    /// Unsupported providers are not translated to the native filesystem.
    pub async fn prepare_local_web_document(
        &self,
        location: &WebFileLocation<'_>,
        assets: &[WebDocumentResourcePath],
        maximum_bytes: usize,
    ) -> Result<SelectedWebDocumentLease, RuntimeError> {
        self.prepare_local_web_document_with(
            location,
            DocumentAssets::Explicit(assets),
            maximum_bytes,
        )
        .await
    }

    /// Admit a passive report's declared local resource graph before there
    /// is any browser origin. Unsupported content fails the whole preparation.
    #[cfg(feature = "linux-passive-web")]
    pub async fn prepare_passive_local_web_document(
        &self,
        location: &WebFileLocation<'_>,
        maximum_bytes: usize,
    ) -> Result<SelectedWebDocumentLease, RuntimeError> {
        self.prepare_local_web_document_with(location, DocumentAssets::Passive, maximum_bytes)
            .await
    }

    /// Prepare a passive document for `web(file)`. Returns `None` when the
    /// document declares content the passive origin does not serve, so the
    /// caller hands the file itself to the browser instead.
    #[cfg(feature = "linux-passive-web")]
    pub(super) async fn prepare_passive_web_document_or_file(
        &self,
        location: &WebFileLocation<'_>,
    ) -> Result<Option<SelectedWebDocumentLease>, RuntimeError> {
        require_unbounded_workspace(
            Some(self),
            "web",
            "local HTML presentation requires an unbounded workspace",
        )?;
        if self.execution_assignment().is_some() {
            return Err(document_error(retired()));
        }
        let prepared = self
            .scope(async {
                self.prepare_local_web_document_inner(
                    location,
                    DocumentAssets::Passive,
                    MAX_VIEWER_DOCUMENT_BYTES,
                )
            })
            .await;
        match prepared {
            Ok(lease) => Ok(Some(lease)),
            Err(error) if error.kind() == io::ErrorKind::InvalidData => Ok(None),
            Err(error) => Err(document_error(error)),
        }
    }

    async fn prepare_local_web_document_with(
        &self,
        location: &WebFileLocation<'_>,
        assets: DocumentAssets<'_>,
        maximum_bytes: usize,
    ) -> Result<SelectedWebDocumentLease, RuntimeError> {
        require_unbounded_workspace(
            Some(self),
            "web",
            "local HTML presentation requires an unbounded workspace",
        )?;
        if self.execution_assignment().is_some() {
            return Err(document_error(retired()));
        }
        self.scope(async { self.prepare_local_web_document_inner(location, assets, maximum_bytes) })
            .await
            .map_err(document_error)
    }

    fn prepare_local_web_document_inner(
        &self,
        location: &WebFileLocation<'_>,
        assets: DocumentAssets<'_>,
        maximum_bytes: usize,
    ) -> io::Result<SelectedWebDocumentLease> {
        let cancellation = self.cancellation();
        if cancellation.is_cancelled() {
            return Err(retired());
        }
        if matches!(assets, DocumentAssets::Explicit(keys) if keys.len() > MAX_PASSIVE_ASSETS) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "too many HTML document assets",
            ));
        }
        if let WebFileLocation::AbsoluteFileUrl(url) = location {
            if url
                .query()
                .is_some_and(|value| value.len() > MAX_RESOURCE_PATH_BYTES)
                || url
                    .fragment()
                    .is_some_and(|value| value.len() > MAX_RESOURCE_PATH_BYTES)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "HTML navigation suffix exceeds its byte limit",
                ));
            }
        }
        let (provider, selected) = match location {
            WebFileLocation::Path(path) => fs::capture_provider_path(Path::new(path)),
            WebFileLocation::AbsoluteFileUrl(url) => fs::capture_provider_file_url(url),
        }?;
        let primary = selected
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the selected HTML file needs a UTF-8 filename",
                )
            })?;
        if !selected
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                extension.eq_ignore_ascii_case("html")
                    || extension.eq_ignore_ascii_case("htm")
                    || (matches!(assets, DocumentAssets::Explicit(_))
                        && extension.eq_ignore_ascii_case("xhtml"))
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the selected document must be an HTML file",
            ));
        }
        let primary = WebDocumentResourcePath::from_decoded(primary)?;
        let parent = selected.parent().ok_or_else(unavailable)?;
        let provider = fs::capture_resource_lease_for_effect(provider)?.ok_or_else(unavailable)?;
        let directory = provider
            .provider()
            .capture_scoped_input_directory(parent)?
            .ok_or_else(unavailable)?;
        let authority = DocumentAuthority {
            session: self.session_lease(),
            cancellation,
            provider,
            directory,
        };
        let mut remaining = maximum_bytes.min(MAX_VIEWER_DOCUMENT_BYTES);
        let mut resources = BTreeMap::new();
        let html = authority.snapshot(&primary, &mut remaining)?;
        match assets {
            DocumentAssets::Explicit(assets) => {
                resources.insert(primary.clone(), html);
                for asset in assets {
                    if resources.contains_key(asset) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "HTML resource was admitted twice",
                        ));
                    }
                    resources.insert(asset.clone(), authority.snapshot(asset, &mut remaining)?);
                }
            }
            #[cfg(feature = "linux-passive-web")]
            DocumentAssets::Passive => {
                use runmat_process_host::local_document::PassiveAssetKind;
                let check = || authority.check();
                let mut admitted = passive_document::html(&html, &primary, &check)?;
                resources.insert(primary.clone(), html);
                while let Some((key, kind)) = admitted
                    .iter()
                    .find(|(key, _)| !resources.contains_key(*key))
                    .map(|(key, kind)| (key.clone(), *kind))
                {
                    let bytes = authority.snapshot(&key, &mut remaining)?;
                    if kind == PassiveAssetKind::Stylesheet {
                        let next = passive_document::stylesheet(&bytes, &key, &check)?;
                        passive_document::merge(&mut admitted, next)?;
                    }
                    resources.insert(key, bytes);
                }
            }
        }
        authority.check()?;
        let (query, fragment) = match location {
            WebFileLocation::Path(_) => (None, None),
            WebFileLocation::AbsoluteFileUrl(url) => (
                url.query().map(str::to_owned),
                url.fragment().map(str::to_owned),
            ),
        };
        Ok(SelectedWebDocumentLease {
            authority,
            retired: AtomicBool::new(false),
            primary,
            query,
            fragment,
            resources,
        })
    }
}

fn retired() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "selected HTML document authority has retired",
    )
}

fn unavailable() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "the selected filesystem cannot snapshot a scoped HTML document",
    )
}

fn document_error(source: io::Error) -> RuntimeError {
    crate::build_runtime_error(format!(
        "web: could not prepare the selected HTML document: {source}"
    ))
    .with_builtin("web")
    .with_identifier("RunMat:web:DocumentReadFailed")
    .with_source(source)
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}

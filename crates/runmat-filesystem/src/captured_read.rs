//! Poll/thread-local read selection for host tooling. Never swaps the process
//! provider, never masks a selected Runtime invocation, and never holds a lock
//! or local selection across suspension. Read attenuation reuses the existing
//! provider wrapper; no new filesystem authority is issued.
use crate::{
    pinned::{InputManifest, PinnedFsProvider, RunInputSelection},
    FsProvider, SelectedFsProvider,
};

mod selected_pinned;
pub use selected_pinned::{
    PinnedRangeRevoker, SelectedPinnedFile, SelectedPinnedFileIdentity, SelectedPinnedRangeGrant,
};
use std::{
    cell::RefCell,
    future::{poll_fn, Future},
    io,
    marker::PhantomData,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

#[derive(Clone)]
struct Selection {
    provider: Arc<dyn FsProvider>,
    invocation_provider: Arc<dyn FsProvider>,
    invocation_owner: Option<crate::invocation::InvocationFilesystem>,
    directory: Option<crate::invocation::InvocationFilesystem>,
    isolated_directory: bool,
    readonly: bool,
    pinned_inputs: Option<Arc<PinnedFsProvider>>,
}
thread_local! { static READ_SCOPE: RefCell<Option<Selection>> = const { RefCell::new(None) }; }

#[derive(Clone)]
pub struct CapturedReadScope {
    original: Arc<dyn FsProvider>,
    selected: Selection,
    original_selection: bool,
}

impl CapturedReadScope {
    /// Issue a grant-free identity for reports about the exact selected
    /// source provider. Pinning and editor/read overlays remain inspection
    /// only: their analysis cannot later authorize an edit to a live file.
    pub fn original_provider_identity(&self) -> Option<std::sync::Weak<dyn Send + Sync>> {
        self.original_selection
            .then(|| crate::provider_path::provider_identity(&self.original))
    }

    /// Snapshot open editor sources in a virtual host filesystem. The resulting
    /// view can read the captured provider but cannot derive execution authority.
    /// A selected Runtime invocation must admit its sources through its own owner.
    pub fn with_virtual_sources(
        &self,
        sources: std::collections::BTreeMap<PathBuf, String>,
    ) -> io::Result<Self> {
        if !self.original_selection || self.selected.invocation_owner.is_some() {
            return Err(derivation_denied());
        }
        if self.original.path_namespace() != crate::FsPathNamespace::VirtualRooted {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "editor source overlays require a virtual filesystem",
            ));
        }
        let provider = Arc::new(crate::source_overlay::SourceOverlayProvider::new(
            self.selected.provider.clone(),
            sources,
        )?);
        Ok(Self {
            original: self.original.clone(),
            original_selection: false,
            selected: Selection {
                provider: provider.clone(),
                invocation_provider: provider,
                readonly: true,
                ..self.selected.clone()
            },
        })
    }

    /// Capture original provider and only the CWD required by known relative
    /// paths, atomically under the existing admission port. Empty paths are valid
    /// but do not grant an ambient CWD. Inputs attenuate reads before discovery.
    pub fn capture(
        paths: &[&Path],
        inputs: Option<InputManifest>,
    ) -> io::Result<(Self, Vec<PathBuf>)> {
        Self::capture_selected(paths, inputs.map(Into::into))
    }

    pub fn capture_selected(
        paths: &[&Path],
        inputs: Option<RunInputSelection>,
    ) -> io::Result<(Self, Vec<PathBuf>)> {
        let (original, directory) = crate::capture_provider_for_paths(paths)?;
        let local = READ_SCOPE.with(|slot| slot.borrow().clone());
        let invocation_owner = match crate::invocation::selected() {
            Some(crate::invocation::InvocationFilesystemSelection::Selected(owner)) => Some(owner),
            Some(crate::invocation::InvocationFilesystemSelection::Denied { .. }) => {
                return Err(crate::invocation::denied_environment())
            }
            None => None,
        };
        let directory_owner = match &invocation_owner {
            Some(owner) => Some(owner.clone()),
            None if local.is_some() => local.as_ref().and_then(|scope| scope.directory.clone()),
            None => directory
                .as_ref()
                .map(|directory| {
                    crate::invocation::InvocationFilesystem::new(
                        original.clone(),
                        directory.clone(),
                        true,
                        true,
                    )
                })
                .transpose()?,
        };
        let namespace = original.path_namespace();
        let resolved = paths
            .iter()
            .map(|path| {
                if namespace.is_absolute(path) {
                    Ok(path.to_path_buf())
                } else {
                    Ok(directory.as_ref().ok_or_else(missing_directory)?.join(path))
                }
            })
            .collect::<io::Result<Vec<_>>>()?;
        let original_selection = inputs.is_none()
            && !local
                .as_ref()
                .is_some_and(|scope| scope.readonly || scope.isolated_directory);
        let provider: Arc<dyn FsProvider> = match inputs {
            Some(inputs) => Arc::new(PinnedFsProvider::from_selection(original.clone(), inputs)?),
            None => original.clone(),
        };
        let invocation_provider = provider.clone();
        let provider = Arc::new(SelectedFsProvider::new(provider, true, false)?);
        Ok((
            Self {
                original,
                selected: Selection {
                    provider,
                    invocation_provider,
                    invocation_owner,
                    directory: directory_owner,
                    isolated_directory: local.is_some_and(|scope| scope.isolated_directory),
                    readonly: true,
                    pinned_inputs: None,
                },
                original_selection,
            },
            resolved,
        ))
    }

    /// Construct the canonical input owner over this exact captured effective
    /// provider, without exposing or re-capturing its underlying authority.
    pub fn pin_inputs(&self, inputs: InputManifest) -> io::Result<Arc<PinnedFsProvider>> {
        self.pin_selected_inputs(inputs.into())
    }

    pub fn pin_selected_inputs(
        &self,
        inputs: RunInputSelection,
    ) -> io::Result<Arc<PinnedFsProvider>> {
        if !self.original_selection {
            return Err(derivation_denied());
        }
        PinnedFsProvider::from_selection(self.original.clone(), inputs).map(Arc::new)
    }

    /// Explicit original execution/publication view, never an unwrapped provider.
    pub fn execution(&self) -> io::Result<CapturedExecutionScope> {
        if !self.original_selection {
            return Err(derivation_denied());
        }
        let directory = self
            .selected
            .directory
            .clone()
            .ok_or_else(missing_directory)?;
        Ok(CapturedExecutionScope {
            scope: Self {
                original: self.original.clone(),
                original_selection: false,
                selected: Selection {
                    provider: self.original.clone(),
                    invocation_provider: self.original.clone(),
                    invocation_owner: self.selected.invocation_owner.clone(),
                    directory: Some(directory),
                    isolated_directory: false,
                    readonly: false,
                    pinned_inputs: None,
                },
            },
        })
    }

    /// Give an ordinary captured provider a private execution directory.
    /// The caller selects the absolute directory in the captured provider's
    /// namespace. This does not grant access beyond the provider's policy.
    /// An active selected invocation or enclosing scoped provider must use its
    /// own authority; this scope cannot displace either one.
    pub async fn isolated_execution_at(
        &self,
        directory: &Path,
    ) -> io::Result<CapturedExecutionScope> {
        if !self.original_selection || self.selected.invocation_owner.is_some() {
            return Err(derivation_denied());
        }
        require_isolated_entry()?;
        let directory_owner = crate::invocation::InvocationFilesystem::new(
            self.original.clone(),
            directory.to_path_buf(),
            true,
            true,
        )?;
        let execution = CapturedExecutionScope {
            scope: Self {
                original: self.original.clone(),
                original_selection: false,
                selected: Selection {
                    provider: self.original.clone(),
                    invocation_provider: self.original.clone(),
                    invocation_owner: None,
                    directory: Some(directory_owner),
                    isolated_directory: true,
                    readonly: false,
                    pinned_inputs: None,
                },
            },
        };
        if !execution
            .run(crate::metadata_async(directory))
            .await??
            .is_dir()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "isolated execution root is not a directory",
            ));
        }
        Ok(execution)
    }

    /// Reuse this exact existing immutable-input/owned-output owner. A read
    /// overlay cannot nominate another provider or create a new output registry.
    /// Include a relative path (e.g. ".") at original capture to retain CWD.
    pub fn pinned(&self, provider: Arc<PinnedFsProvider>) -> io::Result<CapturedPinnedScope> {
        if !self.original_selection || !provider.base_matches(&self.original) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "pinned execution provider does not match the captured base owner",
            ));
        }
        let directory = self
            .selected
            .directory
            .clone()
            .ok_or_else(missing_directory)?;
        let provider_view: Arc<dyn FsProvider> = provider.clone();
        Ok(CapturedPinnedScope {
            scope: Self {
                original: self.original.clone(),
                selected: Selection {
                    invocation_provider: provider_view.clone(),
                    invocation_owner: self.selected.invocation_owner.clone(),
                    provider: provider_view,
                    directory: Some(directory),
                    isolated_directory: false,
                    readonly: false,
                    pinned_inputs: Some(provider),
                },
                original_selection: false,
            },
        })
    }

    /// The private !Send guard exists only inside a poll. It is dropped before
    /// Pending/Ready returns, restoring ONLY the current thread's previous view.
    pub async fn run<F: Future>(&self, future: F) -> io::Result<F::Output> {
        let mut future = std::pin::pin!(future);
        poll_fn(|cx| {
            let _guard = match self.enter() {
                Ok(guard) => guard,
                Err(error) => return std::task::Poll::Ready(Err(error)),
            };
            future.as_mut().poll(cx).map(Ok)
        })
        .await
    }

    /// Run code which needs relative resolution after an absolute-only
    /// capture. Retain any admitted directory; otherwise accept the caller's
    /// exact directory in this provider's namespace. The directory and
    /// provider remain read-only, and no surrounding owner is replaced.
    pub async fn run_with_default_directory<F: Future>(
        &self,
        directory: &Path,
        future: F,
    ) -> io::Result<F::Output> {
        if self.selected.directory.is_some() {
            return self.run(future).await;
        }
        self.run_in_read_directory(directory, future).await
    }

    /// Run relative reads from an explicitly admitted directory rather than
    /// the caller's CWD. A different directory needs an original read capture
    /// and an isolated entry, just like default-directory derivation.
    pub async fn run_with_selected_read_directory<F: Future>(
        &self,
        directory: &Path,
        future: F,
    ) -> io::Result<F::Output> {
        if self
            .selected
            .directory
            .as_ref()
            .is_some_and(|current| current.captured_dir() == directory)
        {
            return self.run(future).await;
        }
        self.run_in_read_directory(directory, future).await
    }

    async fn run_in_read_directory<F: Future>(
        &self,
        directory: &Path,
        future: F,
    ) -> io::Result<F::Output> {
        if !self.original_selection
            || !self.selected.readonly
            || self.selected.invocation_owner.is_some()
        {
            return Err(derivation_denied());
        }
        require_isolated_entry()?;
        let mut read = self.clone();
        read.original_selection = false;
        read.selected.directory = Some(crate::invocation::InvocationFilesystem::new(
            self.selected.invocation_provider.clone(),
            directory.to_owned(),
            true,
            false,
        )?);
        read.selected.isolated_directory = true;
        let mut execution = std::pin::pin!(read.run(async {
            if !crate::metadata_async(directory).await?.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "selected read scope root is not a directory",
                ));
            }
            Ok(future.await)
        }));
        poll_fn(|cx| {
            require_isolated_entry()?;
            execution.as_mut().poll(cx)
        })
        .await?
    }

    /// Require this exact attenuated view before obtaining the active
    /// provider. Callers must not fall back to the process provider.
    pub fn check_active_read(&self) -> io::Result<()> {
        self.check_invocation(crate::invocation::snapshot())?;
        check_owner(&self.selected)?;
        READ_SCOPE.with(|slot| {
            slot.borrow()
                .as_ref()
                .filter(|view| {
                    view.readonly && Arc::ptr_eq(&view.provider, &self.selected.provider)
                })
                .map(|_| ())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "captured read scope is not active",
                    )
                })
        })
    }

    fn check_invocation(
        &self,
        selected: Option<(Arc<dyn FsProvider>, Option<PathBuf>)>,
    ) -> io::Result<()> {
        if let Some((provider, _)) = selected {
            // An overlay is not permission to replace a live invocation's exact
            // filesystem. The caller must admit that snapshot through its owner.
            if !Arc::ptr_eq(&provider, &self.selected.invocation_provider) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "captured read scope does not match the selected invocation filesystem",
                ));
            }
        }
        Ok(())
    }
    fn enter(&self) -> io::Result<Guard> {
        if self.selected.isolated_directory && !self.selected.readonly {
            require_isolated_entry()?;
        }
        self.check_invocation(crate::invocation::snapshot())?;
        check_owner(&self.selected)?;
        let previous = READ_SCOPE.with(|slot| slot.replace(Some(self.selected.clone())));
        Ok(Guard {
            previous,
            _not_send: PhantomData,
        })
    }
    fn attenuated(&self) -> io::Result<Self> {
        let provider = Arc::new(SelectedFsProvider::new(
            self.selected.provider.clone(),
            true,
            false,
        )?);
        Ok(Self {
            original: self.original.clone(),
            original_selection: false,
            selected: Selection {
                provider,
                readonly: true,
                ..self.selected.clone()
            },
        })
    }
}

fn derivation_denied() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "an attenuated read view cannot derive execution authority",
    )
}

fn require_isolated_entry() -> io::Result<()> {
    if crate::invocation::selected().is_some() || READ_SCOPE.with(|slot| slot.borrow().is_some()) {
        return Err(isolated_owner_changed());
    }
    Ok(())
}

fn isolated_owner_changed() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "isolated execution cannot replace another invocation filesystem",
    )
}

pub struct CapturedExecutionScope {
    scope: CapturedReadScope,
}
impl CapturedExecutionScope {
    pub async fn run<F: Future>(&self, future: F) -> io::Result<F::Output> {
        self.scope.run(future).await
    }
    pub fn read_scope(&self) -> io::Result<CapturedReadScope> {
        self.scope.attenuated()
    }
}

/// Only the actual existing PinnedFsProvider may supply this execution view.
/// Its canonical immutable inputs and admitted owned-output registry remain
/// authoritative; unlike CapturedReadScope, outputs are not attenuated away.
pub struct CapturedPinnedScope {
    scope: CapturedReadScope,
}
impl CapturedPinnedScope {
    pub async fn run<F: Future>(&self, future: F) -> io::Result<F::Output> {
        self.scope.run(future).await
    }
    pub fn read_scope(&self) -> io::Result<CapturedReadScope> {
        self.scope.attenuated()
    }

    /// Select only the immutable inventory for tools that must not compile
    /// against a previous invocation's owned outputs or auxiliary mounts.
    pub fn immutable_input_read_scope(&self) -> io::Result<CapturedReadScope> {
        let selected = self
            .scope
            .selected
            .pinned_inputs
            .as_ref()
            .ok_or_else(pinned_scope_required)?;
        let provider = Arc::new(SelectedFsProvider::new(
            Arc::new(selected.immutable_input_view()),
            true,
            false,
        )?);
        let mut read = self.scope.clone();
        read.selected.provider = provider;
        read.selected.readonly = true;
        Ok(read)
    }
}

// A standalone CLI script may run without a selected deployment. Bind
// its datastore identity to the original provider for each poll, never
// to other tasks driven by the same executor.
#[derive(Clone)]
struct ScriptInput {
    provider: Arc<dyn FsProvider>,
    generation: Arc<()>,
}
thread_local! {
    static SCRIPT_INPUT: RefCell<Option<ScriptInput>> = const { RefCell::new(None) };
}
struct ScriptGuard(Option<ScriptInput>);
impl Drop for ScriptGuard {
    fn drop(&mut self) {
        SCRIPT_INPUT.with(|slot| slot.replace(self.0.take()));
    }
}

/// Read live files only on an explicitly selected native provider. A
/// retained plan carries identity only and cannot grant read access.
pub struct LiveDatastoreScope {
    script_generation: Option<std::sync::Weak<()>>,
    read: CapturedReadScope,
    directory: PathBuf,
}

impl LiveDatastoreScope {
    pub async fn run_native_script<F: Future>(future: F) -> F::Output {
        let input = if crate::invocation::selected().is_none()
            && READ_SCOPE.with(|s| s.borrow().is_none())
        {
            let (provider, _) = crate::ambient_state();
            provider.supports_live_datastore().then(|| ScriptInput {
                provider,
                generation: Arc::new(()),
            })
        } else {
            None
        };
        let mut work = std::pin::pin!(future);
        poll_fn(|cx| {
            let _guard = ScriptGuard(SCRIPT_INPUT.with(|slot| slot.replace(input.clone())));
            work.as_mut().poll(cx)
        })
        .await
    }

    fn native_script() -> io::Result<ScriptInput> {
        if crate::invocation::selected().is_some() || READ_SCOPE.with(|s| s.borrow().is_some()) {
            return Err(pinned_scope_required());
        }
        let input = SCRIPT_INPUT
            .with(|slot| slot.borrow().clone())
            .ok_or_else(pinned_scope_required)?;
        if !Arc::ptr_eq(&input.provider, &crate::ambient_state().0) {
            return Err(pinned_scope_required());
        }
        Ok(input)
    }

    pub fn capture() -> io::Result<Self> {
        let mut script_generation = None;
        let provider = match crate::invocation::selected() {
            Some(crate::invocation::InvocationFilesystemSelection::Selected(owner)) => {
                owner.provider().clone()
            }
            Some(crate::invocation::InvocationFilesystemSelection::Denied { .. }) => {
                return Err(pinned_scope_required())
            }
            None => {
                let input = Self::native_script()?;
                script_generation = Some(Arc::downgrade(&input.generation));
                input.provider
            }
        };
        if !provider.supports_live_datastore() {
            return Err(pinned_scope_required());
        }
        let (read, _) = CapturedReadScope::capture(&[Path::new(".")], None)?;
        if !read.original_selection || !Arc::ptr_eq(&provider, &read.original) {
            return Err(pinned_scope_required());
        }
        let view = Self {
            script_generation,
            directory: read
                .selected
                .directory
                .as_ref()
                .ok_or_else(pinned_scope_required)?
                .captured_dir(),
            read,
        };
        view.input_generation()?;
        Ok(view)
    }

    pub fn input_generation(&self) -> io::Result<std::sync::Weak<()>> {
        let Some(owner) = self.read.selected.invocation_owner.as_ref() else {
            let input = Self::native_script()?;
            if !self
                .script_generation
                .as_ref()
                .is_some_and(|weak| weak.ptr_eq(&Arc::downgrade(&input.generation)))
                || !Arc::ptr_eq(&input.provider, &self.read.original)
            {
                return Err(pinned_scope_required());
            }
            return Ok(Arc::downgrade(&input.generation));
        };
        check_owner(&self.read.selected)?;
        READ_SCOPE.with(|slot| {
            if let Some(scope) = slot.borrow().as_ref() {
                if scope.readonly
                    || scope.isolated_directory
                    || scope.pinned_inputs.is_some()
                    || !Arc::ptr_eq(&scope.provider, owner.provider())
                {
                    return Err(pinned_scope_required());
                }
            }
            Ok(Arc::downgrade(&owner.datastore_generation))
        })
    }

    pub fn resolve_path(&self, path: &Path) -> io::Result<PathBuf> {
        self.input_generation()?;
        let (provider, _) = crate::capture_provider_for_paths(&[path])?;
        if !Arc::ptr_eq(&provider, &self.read.original) {
            return Err(pinned_scope_required());
        }
        Ok(self.directory.join(path))
    }

    pub async fn run_readonly<F: Future>(&self, future: F) -> io::Result<F::Output> {
        let mut execution = std::pin::pin!(self.read.run(future));
        poll_fn(|cx| {
            self.input_generation()?;
            let result = execution.as_mut().poll(cx);
            self.input_generation()?;
            result
        })
        .await
    }
}

/// Retain one pinned input inventory and its original working directory.
/// This never captures the process-global provider or inherits its outputs.
pub struct SelectedPinnedInputView {
    scope: Selection,
    directory: PathBuf,
}

impl SelectedPinnedInputView {
    pub fn capture() -> io::Result<Self> {
        let scope = READ_SCOPE
            .with(|slot| slot.borrow().clone())
            .ok_or_else(pinned_scope_required)?;
        let directory = scope
            .directory
            .as_ref()
            .ok_or_else(missing_directory)?
            .captured_dir();
        let view = Self { scope, directory };
        view.revalidate()?;
        Ok(view)
    }

    fn revalidate(&self) -> io::Result<()> {
        let selected = &self.scope;
        if selected.readonly || selected.pinned_inputs.is_none() {
            return Err(pinned_scope_required());
        }
        check_owner(selected)?;
        if let Some(active) = crate::invocation::selected() {
            match active {
                crate::invocation::InvocationFilesystemSelection::Selected(owner)
                    if Arc::ptr_eq(owner.provider(), &selected.invocation_provider) => {}
                _ => return Err(pinned_scope_required()),
            }
        }
        let directory = selected.directory.as_ref().ok_or_else(missing_directory)?;
        READ_SCOPE.with(|slot| {
            slot.borrow()
                .as_ref()
                .filter(|current| {
                    !current.readonly && Arc::ptr_eq(&current.provider, &selected.provider)
                })
                .and_then(|current| current.directory.as_ref())
                .filter(|current| current.same_owner(directory))
                .map(|_| ())
                .ok_or_else(pinned_scope_required)
        })
    }

    /// Weak identity of this exact pinned-input generation. A deferred host
    /// plan can check it later without keeping the selected provider alive.
    pub fn input_generation(&self) -> io::Result<std::sync::Weak<()>> {
        self.revalidate()?;
        Ok(self
            .scope
            .pinned_inputs
            .as_ref()
            .ok_or_else(pinned_scope_required)?
            .input_generation())
    }

    pub fn resolve_path(&self, path: &Path) -> io::Result<PathBuf> {
        self.revalidate()?;
        let provider = self
            .scope
            .pinned_inputs
            .as_ref()
            .ok_or_else(pinned_scope_required)?;
        if provider.path_namespace().is_absolute(path) {
            Ok(path.to_owned())
        } else {
            Ok(self.directory.join(path))
        }
    }

    /// Prove that this path is an explicit immutable input, without reading
    /// its bytes or accepting a same-name dependency or output.
    pub async fn require_explicit_file(&self, path: &Path) -> io::Result<()> {
        match self.entry(path).await?.content {
            crate::pinned::PinnedContent::File { .. } => Ok(()),
            crate::pinned::PinnedContent::Directory {} => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "input is a directory",
            )),
        }
    }

    /// Poll work under the original pinned filesystem with write permission
    /// removed. No ambient provider or output authority can replace it.
    pub async fn run_readonly<F: Future>(&self, future: F) -> io::Result<F::Output> {
        self.revalidate()?;
        let capture = CapturedReadScope {
            original: self.scope.invocation_provider.clone(),
            selected: self.scope.clone(),
            original_selection: false,
        }
        .attenuated()?;
        let mut execution = std::pin::pin!(capture.run(future));
        poll_fn(|cx| {
            self.revalidate()?;
            let result = execution.as_mut().poll(cx);
            self.revalidate()?;
            result
        })
        .await
    }

    /// Read one explicit manifest entry. Neither new outputs nor mounted
    /// dependencies can satisfy this read.
    pub async fn read(&self, path: &Path, limit: u64) -> io::Result<Vec<u8>> {
        self.revalidate()?;
        let provider = self
            .scope
            .pinned_inputs
            .as_ref()
            .ok_or_else(pinned_scope_required)?;
        let absolute = if provider.path_namespace().is_absolute(path) {
            path.to_path_buf()
        } else {
            self.directory.join(path)
        };
        let mut read = std::pin::pin!(provider.read_explicit_input(&absolute, limit));
        poll_fn(|cx| {
            self.revalidate()?;
            let result = read.as_mut().poll(cx);
            if result.is_ready() {
                self.revalidate()?;
            }
            result
        })
        .await
    }
}

fn pinned_scope_required() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "an exact pinned project input view is required",
    )
}

struct Guard {
    previous: Option<Selection>,
    _not_send: PhantomData<Rc<()>>,
}
impl Drop for Guard {
    fn drop(&mut self) {
        READ_SCOPE.with(|slot| {
            let _ = slot.replace(self.previous.take());
        });
    }
}
// A RuntimeContext may be entered inside the polled future. Check captures too,
// not only poll entry: never let that change silently bypass pinned selection.
pub(super) fn check_selected(provider: &Arc<dyn FsProvider>) -> io::Result<()> {
    READ_SCOPE.with(|slot| {
        if slot
            .borrow()
            .as_ref()
            .is_some_and(|scope| !Arc::ptr_eq(provider, &scope.invocation_provider))
        {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "captured filesystem differs from the selected invocation",
            ))
        } else {
            slot.borrow().as_ref().map_or(Ok(()), check_owner)
        }
    })
}
fn check_owner(scope: &Selection) -> io::Result<()> {
    if scope.isolated_directory && crate::invocation::selected().is_some() {
        return Err(isolated_owner_changed());
    }
    if let Some(expected) = &scope.invocation_owner {
        if !matches!(crate::invocation::selected(), Some(crate::invocation::InvocationFilesystemSelection::Selected(ref current)) if current.same_owner(expected))
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "captured invocation filesystem owner changed",
            ));
        }
    }
    Ok(())
}
pub(super) fn snapshot() -> Option<(Arc<dyn FsProvider>, Option<PathBuf>)> {
    READ_SCOPE.with(|slot| {
        slot.borrow().as_ref().map(|selected| {
            if check_owner(selected).is_err() {
                return (
                    Arc::new(crate::UnavailableFsProvider) as Arc<dyn FsProvider>,
                    None,
                );
            }
            (
                selected.provider.clone(),
                selected
                    .directory
                    .as_ref()
                    .map(|directory| directory.captured_dir()),
            )
        })
    })
}
/// The read-only view of the active pinned run, when its input inventory
/// lists this remote location (a file or a folder). `None` refuses it.
pub(crate) fn pinned_remote_input(path: &Path) -> Option<Arc<dyn FsProvider>> {
    READ_SCOPE.with(|slot| {
        let selected = slot.borrow();
        let selected = selected.as_ref()?;
        check_owner(selected).ok()?;
        selected
            .pinned_inputs
            .as_ref()?
            .lists_input(path)
            .then(|| selected.provider.clone())
    })
}
pub(super) fn selected_view(provider: &Arc<dyn FsProvider>) -> io::Result<Arc<dyn FsProvider>> {
    check_selected(provider)?;
    Ok(READ_SCOPE
        .with(|slot| slot.borrow().as_ref().map(|scope| scope.provider.clone()))
        .unwrap_or_else(|| provider.clone()))
}
pub(super) fn require_directory_write() -> io::Result<()> {
    if READ_SCOPE.with(|slot| slot.borrow().as_ref().is_some_and(|scope| scope.readonly)) {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "captured read scope cannot publish a working directory",
        ))
    } else {
        Ok(())
    }
}
pub(super) async fn set_local_directory(path: &Path) -> io::Result<bool> {
    let Some(selected) = READ_SCOPE.with(|slot| slot.borrow().clone()) else {
        return Ok(false);
    };
    require_directory_write()?;
    let directory = selected.directory.as_ref().ok_or_else(missing_directory)?;
    let target = if selected.provider.path_namespace().is_absolute(path) {
        path.to_path_buf()
    } else {
        directory.current_dir()?.join(path)
    };
    let canonical = selected
        .provider
        .canonicalize(&target)
        .await
        .unwrap_or_else(|_| target.clone());
    if !selected.provider.metadata(&canonical).await?.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "selected working directory is not a directory",
        ));
    }
    let same = crate::invocation::selected().is_none()
        && READ_SCOPE.with(|slot| {
            slot.borrow().as_ref().is_some_and(|current| {
                !current.readonly
                    && Arc::ptr_eq(&current.provider, &selected.provider)
                    && current
                        .directory
                        .as_ref()
                        .is_some_and(|current| current.same_owner(directory))
            })
        });
    if !same {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "filesystem owner changed before local working-directory publication",
        ));
    }
    directory.publish_current_dir(canonical)?;
    Ok(true)
}
pub(super) fn missing_directory() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "captured read scope has no admitted working directory",
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{provider_override_lock, replace_provider, MemoryFsProvider};

    #[test]
    fn editor_sources_keep_captured_provider_and_cannot_derive_execution() {
        let _serial = provider_override_lock();
        let base = Arc::new(MemoryFsProvider::with_current_dir("/workspace"));
        base.write_project_path("/workspace/helper.m", b"saved")
            .unwrap();
        base.write_project_path("/workspace/other.m", b"original provider")
            .unwrap();
        let _restore = replace_provider(base.clone());
        let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
        let sources = std::collections::BTreeMap::from([
            (PathBuf::from("/workspace/./helper.m"), "unsaved".to_owned()),
            (PathBuf::from("/workspace/new.m"), "new source".to_owned()),
        ]);
        let overlay = scope.with_virtual_sources(sources).unwrap();
        assert!(overlay.execution().is_err());
        assert!(overlay.with_virtual_sources(Default::default()).is_err());
        assert!(overlay
            .check_invocation(Some((scope.original.clone(), None)))
            .is_err());
        crate::set_provider(Arc::new(MemoryFsProvider::new()));
        let mut yielded = false;
        futures::executor::block_on(overlay.run(async {
            poll_fn(|cx| {
                if yielded {
                    return std::task::Poll::Ready(());
                }
                yielded = true;
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            })
            .await;
            assert_eq!(crate::read_async("helper.m").await.unwrap(), b"unsaved");
            assert_eq!(
                crate::read_async("other.m").await.unwrap(),
                b"original provider"
            );
            assert_eq!(crate::read_async("new.m").await.unwrap(), b"new source");
            let entries = crate::read_dir_async(".").await.unwrap();
            assert_eq!(entries.len(), 3);
            assert!(crate::write_async("helper.m", b"forbidden").await.is_err());
            assert!(crate::write_async("other.m", b"forbidden").await.is_err());
            assert_eq!(
                crate::canonicalize_async("./helper.m").await.unwrap(),
                PathBuf::from("/workspace/helper.m")
            );
        }))
        .unwrap();
        assert_eq!(
            base.read_project_path("/workspace/helper.m").unwrap(),
            b"saved"
        );
        let mut invocation = scope.clone();
        invocation.selected.invocation_owner = Some(
            crate::InvocationFilesystem::new(base, PathBuf::from("/workspace"), true, true)
                .unwrap(),
        );
        assert!(invocation.with_virtual_sources(Default::default()).is_err());
    }

    #[test]
    fn virtual_source_identity_rejects_escape_and_duplicate_normalized_paths() {
        let _serial = provider_override_lock();
        let _restore = replace_provider(Arc::new(MemoryFsProvider::new()));
        let (scope, _) = CapturedReadScope::capture(&[], None).unwrap();
        for sources in [
            std::collections::BTreeMap::from([(PathBuf::from("/../escape.m"), String::new())]),
            std::collections::BTreeMap::from([
                (PathBuf::from("/a/../same.m"), "first".to_owned()),
                (PathBuf::from("/same.m"), "second".to_owned()),
            ]),
        ] {
            assert!(scope.with_virtual_sources(sources).is_err());
        }
    }

    #[test]
    fn local_read_scope_keeps_poll_thread_process_and_invocation_ownership_separate() {
        let _serial = provider_override_lock();
        {
            let _native = crate::pin_thread_provider(Arc::new(crate::NativeFsProvider));
            futures::executor::block_on(async {
                assert!(LiveDatastoreScope::capture().is_err());
                let retained = LiveDatastoreScope::run_native_script(async {
                    let live = LiveDatastoreScope::capture().unwrap();
                    live.run_readonly(async {
                        assert!(LiveDatastoreScope::capture().is_err());
                    })
                    .await
                    .unwrap();
                    LiveDatastoreScope::run_native_script(async {
                        assert!(live.input_generation().is_err());
                    })
                    .await;
                    assert!(live.input_generation().is_ok());
                    live
                })
                .await;
                assert!(retained.input_generation().is_err());
                LiveDatastoreScope::run_native_script(async {
                    assert!(retained.input_generation().is_err());
                })
                .await;
            });
        }
        let first = Arc::new(MemoryFsProvider::with_current_dir("/first"));
        first.write_project_path("/first/a.m", b"first").unwrap();
        first
            .write_project_path("/first/sub/a.m", b"selected")
            .unwrap();
        let first: Arc<dyn FsProvider> = first;
        let _restore = replace_provider(first.clone());
        let (scope, paths) = CapturedReadScope::capture(&[Path::new("a.m")], None).unwrap();
        assert_eq!(paths, vec![PathBuf::from("/first/a.m")]);
        let (absolute, _) = CapturedReadScope::capture(&[Path::new("/first/a.m")], None).unwrap();
        let second: Arc<dyn FsProvider> = Arc::new(MemoryFsProvider::with_current_dir("/second"));
        crate::set_provider(second.clone());
        // Provider replacement retains an existing virtual CWD. The local
        // execution scope must preserve that exact ambient state, not install
        // the replacement provider's suggested default.
        let ambient_directory = crate::current_dir().unwrap();
        futures::executor::block_on(absolute.run(async {
            assert!(crate::current_dir().is_err());
        }))
        .unwrap();
        futures::executor::block_on(absolute.run_with_default_directory(
            Path::new("/first"),
            async {
                assert_eq!(crate::current_dir().unwrap(), Path::new("/first"));
                assert_eq!(crate::read_async("a.m").await.unwrap(), b"first");
                assert!(crate::write_async("a.m", b"denied").await.is_err());
                assert!(crate::set_current_dir_async("/").await.is_err());
            },
        ))
        .unwrap();
        futures::executor::block_on(scope.run_with_selected_read_directory(
            Path::new("/first/sub"),
            async {
                assert_eq!(crate::current_dir().unwrap(), Path::new("/first/sub"));
                assert_eq!(crate::read_async("a.m").await.unwrap(), b"selected");
                assert!(crate::write_async("a.m", b"denied").await.is_err());
                assert!(crate::set_current_dir_async("/").await.is_err());
            },
        ))
        .unwrap();
        futures::executor::block_on(scope.run(async {
            assert!(absolute
                .run_with_default_directory(Path::new("/first"), async {
                    panic!("a default directory displaced the active read selection");
                })
                .await
                .is_err());
            assert!(scope
                .run_with_selected_read_directory(Path::new("/first/sub"), async {
                    panic!("an explicit directory displaced the active read selection");
                })
                .await
                .is_err());
        }))
        .unwrap();
        assert_eq!(crate::current_dir().unwrap(), ambient_directory);
        assert!(Arc::ptr_eq(&crate::current_provider(), &second));
        let mut ready = false;
        let mut future = std::pin::pin!(scope.run(poll_fn(|cx| {
            assert_eq!(crate::current_dir().unwrap(), PathBuf::from("/first"));
            if !ready {
                ready = true;
                cx.waker().wake_by_ref();
                return std::task::Poll::Pending;
            }
            std::task::Poll::Ready(())
        })));
        let waker = futures::task::noop_waker();
        let mut context = std::task::Context::from_waker(&waker);
        assert!(future.as_mut().poll(&mut context).is_pending());
        assert!(Arc::ptr_eq(&crate::current_provider(), &second));
        assert!(future.as_mut().poll(&mut context).is_ready());
        assert!(Arc::ptr_eq(&crate::current_provider(), &second));
        let value = futures::executor::block_on(scope.run(async {
            assert!(check_selected(&first).is_ok());
            assert!(check_selected(&second).is_err());
            assert!(selected_view(&first)
                .unwrap()
                .write(Path::new("/first/attenuation"), b"denied")
                .await
                .is_err());
            std::thread::scope(|threads| {
                threads
                    .spawn(|| {
                        assert!(Arc::ptr_eq(&crate::current_provider(), &second));
                    })
                    .join()
                    .unwrap();
            });
            assert!(crate::write_async(Path::new("/first/no-write"), b"denied")
                .await
                .is_err());
            assert!(crate::set_current_dir_async("/").await.is_err());
            crate::read_async(Path::new("/first/a.m")).await.unwrap()
        }))
        .unwrap();
        assert_eq!(value, b"first");
        let original_execution = scope.execution().unwrap();
        futures::executor::block_on(original_execution.run(async {
            crate::set_current_dir_async("/").await.unwrap();
            let mut pending = true;
            poll_fn(|cx| {
                if pending {
                    pending = false;
                    cx.waker().wake_by_ref();
                    std::task::Poll::Pending
                } else {
                    std::task::Poll::Ready(())
                }
            })
            .await;
            assert_eq!(crate::current_dir().unwrap(), PathBuf::from("/"));
            crate::write_async("local.txt", b"local").await.unwrap();
        }))
        .unwrap();
        assert_eq!(crate::current_dir().unwrap(), ambient_directory);
        assert!(Arc::ptr_eq(&crate::current_provider(), &second));
        assert!(original_execution
            .read_scope()
            .unwrap()
            .execution()
            .is_err());
        futures::executor::block_on(scope.run(async {
            let (nested, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
            assert!(nested.execution().is_err());
        }))
        .unwrap();
        let private =
            futures::executor::block_on(scope.isolated_execution_at(Path::new("/first"))).unwrap();
        futures::executor::block_on(private.run(async {
            assert_eq!(crate::current_dir().unwrap(), Path::new("/first"));
            let (nested, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
            assert!(nested.execution().is_err());
            crate::set_current_dir_async("/").await.unwrap();
        }))
        .unwrap();
        let next =
            futures::executor::block_on(scope.isolated_execution_at(Path::new("/first"))).unwrap();
        let nested = futures::executor::block_on(scope.run(
            next.run(async { panic!("an isolated scope cannot replace the outer read scope") }),
        ))
        .unwrap();
        assert_eq!(nested.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(crate::current_dir().unwrap(), ambient_directory);
        let hook_path = Path::new("/first/taskStartup.m");
        let hook_version =
            futures::executor::block_on(first.publish_output(hook_path, b"pinned hook", None))
                .unwrap();
        assert!(SelectedPinnedInputView::capture().is_err());
        let pinned = Arc::new(
            PinnedFsProvider::new(
                first.clone(),
                InputManifest {
                    snapshot_id: "retained".into(),
                    entries: vec![crate::pinned::PinnedEntry {
                        path: hook_path.to_str().unwrap().into(),
                        content: crate::pinned::PinnedContent::File {
                            version_id: hook_version,
                            size: 11,
                        },
                    }],
                },
            )
            .unwrap(),
        );
        let execution = scope.pinned(pinned.clone()).unwrap();
        let view = futures::executor::block_on(execution.run(async {
            let view = SelectedPinnedInputView::capture().unwrap();
            assert_eq!(view.read(hook_path, 11).await.unwrap(), b"pinned hook");
            assert_eq!(
                view.read(hook_path, 10).await.unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            crate::write_async("/first/owned.txt", b"one")
                .await
                .unwrap();
            assert_eq!(
                view.read(Path::new("/first/owned.txt"), 32)
                    .await
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::NotFound
            );
            view
        }))
        .unwrap();
        assert!(futures::executor::block_on(view.read(hook_path, 11)).is_err());
        let same_execution = scope.pinned(pinned.clone()).unwrap();
        let output =
            futures::executor::block_on(same_execution.run(crate::read_async("/first/owned.txt")))
                .unwrap()
                .unwrap();
        assert_eq!(output, b"one");
        let read = same_execution.read_scope().unwrap();
        assert!(futures::executor::block_on(
            read.run(crate::write_async("/first/owned.txt", b"denied"))
        )
        .unwrap()
        .is_err());
        let selected: Arc<dyn FsProvider> = pinned;
        assert!(execution
            .scope
            .check_invocation(Some((selected, Some("/first".into()))))
            .is_ok());
        assert!(execution
            .scope
            .check_invocation(Some((first.clone(), Some("/first".into()))))
            .is_err());
        let foreign = Arc::new(
            PinnedFsProvider::new(
                second.clone(),
                InputManifest {
                    snapshot_id: "foreign".into(),
                    entries: Vec::new(),
                },
            )
            .unwrap(),
        );
        assert!(scope.pinned(foreign).is_err());
        assert!(scope
            .check_invocation(Some((first.clone(), Some("/first".into()))))
            .is_ok());
        assert!(scope
            .check_invocation(Some((second, Some("/second".into()))))
            .is_err());
        // The compatible selected invocation keeps ownership of its own CWD.
        assert!(scope
            .check_invocation(Some((first, Some("/changed".into()))))
            .is_ok());
        assert!(!Arc::ptr_eq(&crate::current_provider(), &scope.original));
    }
}

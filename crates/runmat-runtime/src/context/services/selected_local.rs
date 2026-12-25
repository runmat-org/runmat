//! Selected native local-effect identity, separate from generic host ports.
//!
//! The AOT owner must install this for every selected product, even when its
//! local effect set is empty. An empty selected scope denies ambient provider
//! fallback rather than behaving like an ordinary unselected RuntimeContext.

use super::RuntimeServicePorts;
use runmat_execution::host::{
    NativeDeploymentProfile, NativeDeploymentServiceKind, NativeFilesystemEntry,
    NativeLocalServiceInputs, NativeSelectedProductBinding, VerifiedNativeServiceIssuer,
};
use runmat_execution::Digest;
use runmat_filesystem::{
    FsProvider, InvocationFilesystem, InvocationFilesystemSelection, MemoryFsProvider,
    SelectedFsProvider,
};
use runmat_types::EffectKind;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

/// A policy refusal contains no worker-local runtime resources. Both the
/// language diagnostic and filesystem/environment I/O adapters retain this
/// same typed cause, including on WebAssembly where language errors may own
/// thread-local resources that cannot be put inside `std::io::Error`.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("selected native invocation lacks local effect {effect:?}")]
pub(crate) struct SelectedLocalEffectDenied {
    effect: EffectKind,
}

#[derive(Clone)]
pub struct RuntimeSelectedLocalServices {
    product: Digest,
    invocation: Digest,
    issuers: BTreeMap<NativeDeploymentServiceKind, VerifiedNativeServiceIssuer>,
    /// Admitted local effects. A native product admits exactly its issuer
    /// kinds; a durable local batch job admits the effects of its worker.
    effects: BTreeSet<EffectKind>,
    filesystem: Option<InvocationFilesystem>,
    directory: Option<PathBuf>,
    temporary_directory: Option<PathBuf>,
    /// The files of a computation-only session ([`super::ComputationFiles`]).
    computation_only: bool,
    /// Whether a computation-only session may run outside code.
    outside_code: bool,
    /// Where that code finds the Python modules beside the function called.
    python_modules: Option<PathBuf>,
}

impl RuntimeSelectedLocalServices {
    fn fork_invocation(&self) -> Self {
        let mut fork = self.clone();
        fork.filesystem = self
            .filesystem
            .as_ref()
            .map(InvocationFilesystem::fork_invocation);
        fork
    }
    /// Materialize one exact selected local service set. Deterministic input
    /// bytes are data, never issuer authority; hosted providers are created
    /// only for effects selected by the verified product.
    pub fn materialize(
        product: &NativeSelectedProductBinding,
        invocation: Digest,
        issuers: impl IntoIterator<Item = VerifiedNativeServiceIssuer>,
        inputs: Option<&NativeLocalServiceInputs>,
    ) -> Result<Self, crate::RuntimeError> {
        runmat_execution::host::validate_native_local_inputs(Some(product), inputs)
            .map_err(|error| mismatch(&error.to_string()))?;
        let has = |effect| {
            product
                .services
                .iter()
                .any(|service| service.kind == NativeDeploymentServiceKind::Effect(effect))
        };
        let environment_read = has(EffectKind::EnvironmentRead);
        let environment_write = has(EffectKind::EnvironmentWrite);
        let filesystem_read = has(EffectKind::FilesystemRead);
        let filesystem_write = has(EffectKind::FilesystemWrite);
        let deterministic = product.profile == NativeDeploymentProfile::DeterministicDeployed;
        let directory = if deterministic {
            let declared = inputs
                .and_then(|inputs| inputs.environment.as_ref())
                .map(|environment| PathBuf::from(&environment.current_directory));
            declared.or_else(|| (filesystem_read || filesystem_write).then(|| PathBuf::from("/")))
        } else if environment_read || filesystem_read || filesystem_write {
            // A hosted filesystem resolves relative paths against its own
            // captured native directory. This is not permission to expose
            // `pwd`: InvocationFilesystem gates that separate environment read.
            // A synthetic "/" would change relative-path semantics and is
            // not an absolute native path on Windows.
            Some(std::env::current_dir().map_err(|error| mismatch(&error.to_string()))?)
        } else {
            None
        };
        let filesystem = if filesystem_read || filesystem_write {
            let provider: Arc<dyn FsProvider> = if deterministic {
                let inputs = inputs
                    .and_then(|inputs| inputs.filesystem.as_ref())
                    .ok_or_else(|| mismatch("selected virtual filesystem inputs are absent"))?;
                let memory = MemoryFsProvider::new();
                for entry in &inputs.entries {
                    match entry {
                        NativeFilesystemEntry::Directory { path } => memory
                            .create_dir_project_path(Path::new(path.as_str()), true)
                            .map_err(|error| mismatch(&error.to_string()))?,
                        NativeFilesystemEntry::File {
                            path,
                            bytes,
                            readonly,
                        } => {
                            memory
                                .write_project_path(Path::new(path.as_str()), bytes)
                                .map_err(|error| mismatch(&error.to_string()))?;
                            memory
                                .set_readonly_project_path(Path::new(path.as_str()), *readonly)
                                .map_err(|error| mismatch(&error.to_string()))?;
                        }
                    }
                }
                if let Some(directory) = &directory {
                    let metadata = memory
                        .metadata_project_path(directory)
                        .map_err(|error| mismatch(&error.to_string()))?;
                    if !metadata.is_dir() {
                        return Err(mismatch("selected working directory is not a directory"));
                    }
                }
                Arc::new(memory)
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    Arc::new(runmat_filesystem::NativeFsProvider)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    return Err(mismatch(
                        "HostedNative filesystem is unavailable in the browser",
                    ));
                }
            };
            let attenuated = Arc::new(
                SelectedFsProvider::new(provider, filesystem_read, filesystem_write)
                    .map_err(|error| mismatch(&error.to_string()))?,
            ) as Arc<dyn FsProvider>;
            Some(
                InvocationFilesystem::new(
                    attenuated,
                    directory.clone().unwrap_or_else(|| PathBuf::from("/")),
                    environment_read,
                    environment_write,
                )
                .map_err(|error| mismatch(&error.to_string()))?,
            )
        } else {
            None
        };
        Self::new(product, invocation, issuers, filesystem, directory)
    }

    pub fn new(
        product: &NativeSelectedProductBinding,
        invocation: Digest,
        issuers: impl IntoIterator<Item = VerifiedNativeServiceIssuer>,
        filesystem: Option<InvocationFilesystem>,
        directory: Option<PathBuf>,
    ) -> Result<Self, crate::RuntimeError> {
        let product_identity = product
            .fingerprint()
            .map_err(|error| mismatch(&error.to_string()))?;
        if invocation.bytes().iter().all(|byte| *byte == 0) {
            return Err(mismatch("missing selected invocation identity"));
        }
        let mut selected = BTreeMap::new();
        for issuer in issuers {
            let kind = issuer.binding().kind;
            if !kind.is_local_effect_service()
                || issuer.product() != product_identity
                || product.services.iter().find(|service| service.kind == kind)
                    != Some(issuer.binding())
            {
                return Err(mismatch("local issuer differs from selected product/kind"));
            }
            if selected.insert(kind, issuer).is_some() {
                return Err(mismatch("duplicate selected local issuer"));
            }
        }
        if product
            .services
            .iter()
            .filter(|service| service.kind.is_local_effect_service())
            .any(|service| !selected.contains_key(&service.kind))
        {
            return Err(mismatch("selected local issuer set is incomplete"));
        }
        let filesystem_selected = selected.keys().any(|kind| {
            matches!(
                kind,
                NativeDeploymentServiceKind::Effect(
                    EffectKind::FilesystemRead | EffectKind::FilesystemWrite
                )
            )
        });
        if filesystem.is_some() != filesystem_selected {
            return Err(mismatch("selected filesystem provider/issuer mismatch"));
        }
        if filesystem.is_some() && directory.is_none() {
            return Err(mismatch(
                "selected filesystem has no invocation working directory",
            ));
        }
        let temporary_directory = selected
            .contains_key(&NativeDeploymentServiceKind::Effect(
                EffectKind::EnvironmentRead,
            ))
            .then(|| match product.profile {
                NativeDeploymentProfile::HostedNative => std::env::temp_dir(),
                NativeDeploymentProfile::DeterministicDeployed => PathBuf::from("/tmp"),
            });
        let effects = selected
            .keys()
            .filter_map(|kind| match kind {
                NativeDeploymentServiceKind::Effect(effect) => Some(*effect),
                _ => None,
            })
            .collect();
        Ok(Self {
            product: product_identity,
            invocation,
            effects,
            issuers: selected,
            filesystem,
            directory,
            temporary_directory,
            computation_only: false,
            outside_code: false,
            python_modules: None,
        })
    }

    pub fn require(
        &self,
        issuer: &VerifiedNativeServiceIssuer,
        invocation: Digest,
    ) -> Result<(), crate::RuntimeError> {
        if self.invocation != invocation
            || issuer.product() != self.product
            || self.issuers.get(&issuer.binding().kind) != Some(issuer)
        {
            return Err(mismatch(
                "live local service differs from selected issuer/invocation",
            ));
        }
        Ok(())
    }

    pub(crate) fn filesystem_selection(&self) -> InvocationFilesystemSelection {
        if let Some(owner) = &self.filesystem {
            return InvocationFilesystemSelection::Selected(owner.clone());
        }
        InvocationFilesystemSelection::Denied {
            directory: self.directory.clone(),
            environment_read: self.has(EffectKind::EnvironmentRead),
        }
    }

    pub fn has(&self, effect: EffectKind) -> bool {
        self.effects.contains(&effect)
    }

    /// Local effects of one durable local batch job (MATLAB workers on the
    /// client's machine): environment, workspace, randomness and the native
    /// filesystem, with a working directory owned by this invocation and
    /// started at the job's `CurrentFolder`. The job's identity never matches
    /// a native product, so verified native issuers cannot be satisfied by it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn for_local_job(
        job: runmat_execution::JobId,
        current_folder: PathBuf,
    ) -> Result<Self, crate::RuntimeError> {
        Self::for_local_job_with_attachments(job, current_folder, None)
    }

    /// A local Script job with attached files: the native filesystem, except
    /// that the staged attachment `root` is read-only through `attached` and
    /// the root's parent staging folder is hidden.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn for_local_job_with_attachments(
        job: runmat_execution::JobId,
        current_folder: PathBuf,
        attachments: Option<(Arc<dyn FsProvider>, &Path)>,
    ) -> Result<Self, crate::RuntimeError> {
        let metadata = std::fs::metadata(&current_folder).map_err(|error| {
            invalid_folder(&format!(
                "batch CurrentFolder {} is not available: {error}",
                current_folder.display()
            ))
        })?;
        if !metadata.is_dir() || !current_folder.is_absolute() {
            return Err(invalid_folder(&format!(
                "batch CurrentFolder {} is not an absolute folder",
                current_folder.display()
            )));
        }
        let invocation = Digest::sha256_parts([
            b"runmat-local-batch-job-services-v1\0".as_slice(),
            job.to_string().as_bytes(),
        ]);
        let native = Arc::new(runmat_filesystem::NativeFsProvider) as Arc<dyn FsProvider>;
        let native = match attachments {
            Some((attached, root)) => Arc::new(
                runmat_filesystem::LocalJobAttachmentFilesystem::new(native, attached, root)
                    .map_err(|error| mismatch(&error.to_string()))?,
            ) as Arc<dyn FsProvider>,
            None => native,
        };
        let provider = Arc::new(
            SelectedFsProvider::new(native, true, true)
                .map_err(|error| mismatch(&error.to_string()))?,
        ) as Arc<dyn FsProvider>;
        let filesystem = InvocationFilesystem::new(provider, current_folder.clone(), true, true)
            .map_err(|error| mismatch(&error.to_string()))?;
        Ok(Self {
            product: invocation,
            invocation,
            issuers: BTreeMap::new(),
            effects: BTreeSet::from([
                EffectKind::WorkspaceRead,
                EffectKind::WorkspaceWrite,
                EffectKind::EnvironmentRead,
                EffectKind::EnvironmentWrite,
                EffectKind::SecretRead,
                EffectKind::FilesystemRead,
                EffectKind::FilesystemWrite,
                EffectKind::Randomness,
            ]),
            filesystem: Some(filesystem),
            directory: Some(current_folder),
            temporary_directory: Some(std::env::temp_dir()),
            computation_only: false,
            outside_code: false,
            python_modules: None,
        })
    }

    /// The files, folder and random numbers of a computation-only session. Its identity never
    /// matches a native product.
    pub(super) fn for_computation_only(
        filesystem: InvocationFilesystem,
        directory: PathBuf,
        outside_code: bool,
    ) -> Self {
        let identity = Digest::sha256_parts([b"runmat-computation-only-v1\0".as_slice()]);
        Self {
            product: identity,
            invocation: identity,
            issuers: BTreeMap::new(),
            effects: BTreeSet::from([
                EffectKind::WorkspaceRead,
                EffectKind::WorkspaceWrite,
                EffectKind::EnvironmentRead,
                EffectKind::FilesystemRead,
                EffectKind::Randomness,
                EffectKind::Clock,
            ]),
            filesystem: Some(filesystem),
            directory: Some(directory),
            temporary_directory: None,
            computation_only: true,
            outside_code,
            python_modules: None,
        }
    }

    pub(super) fn is_computation_only(&self) -> bool {
        self.computation_only
    }

    pub(super) fn set_python_modules(&mut self, folder: Option<PathBuf>) {
        self.python_modules = folder;
    }

    pub(super) fn python_modules(&self) -> Option<&Path> {
        self.python_modules
            .as_deref()
            .filter(|_| self.allows_outside_code())
    }

    pub(super) fn allows_outside_code(&self) -> bool {
        self.computation_only && self.outside_code
    }

    pub(crate) fn matches_product_invocation(&self, product: Digest, invocation: Digest) -> bool {
        self.product == product && self.invocation == invocation
    }

    pub(crate) fn temporary_directory(&self) -> Option<&Path> {
        self.temporary_directory.as_deref()
    }
}

impl RuntimeServicePorts {
    /// A captured shared-root hook is admitted to run code, not to use
    /// local files, process state, or other caller-selected local effects.
    #[doc(hidden)]
    pub fn without_local_effects(mut self) -> Self {
        let ports = Rc::make_mut(&mut self.shared);
        ports.selected_local = None;
        ports.deny_ambient_local = true;
        self
    }

    /// Retain compute/resource owners and exact selected local permission
    /// witnesses, never caller workspace, presenter, source or preference
    /// services. The worker installs its own Base and lifecycle afterward.
    pub(crate) fn for_isolated_script_worker(mut self) -> Self {
        self.workspace = None;
        self.foreign = None;
        let ports = Rc::make_mut(&mut self.shared);
        ports.deny_ambient_local = true;
        ports.call = None;
        ports.builtin = None;
        ports.base_workspace = None;
        ports.object = None;
        ports.host = None;
        ports.graphics_presentation = None;
        ports.graphics_callbacks = None;
        ports.http = None;
        ports.preferences = None;
        ports.user_path = None;
        ports.installation_settings = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            ports.process = None;
        }
        ports.tcp = None;
        ports.error = None;
        ports.native = None;
        ports.spmd = None;
        ports.distributed = None;
        ports.collective = None;
        ports.local_tasks = None;
        ports.source_evaluation = None;
        ports.source_analyzer = None;
        ports.selected_source_evaluation = None;
        ports.selected_local = ports
            .selected_local
            .as_ref()
            .map(|selected| Rc::new(selected.fork_invocation()));
        ports.selected_network = None;
        ports.selected_ui = None;
        ports.selected_callback = None;
        ports.selected_dynamic = None;
        ports.callable_artifacts = None;
        ports.program = None;
        ports.analysis = None;
        ports.fea_run_admission = None;
        ports.sync_fea_run_admission = None;
        self
    }
    pub(crate) fn has_selected_local_services(&self) -> bool {
        self.shared.selected_local.is_some()
    }

    pub(crate) fn selected_local_matches(&self, product: Digest, invocation: Digest) -> bool {
        self.shared
            .selected_local
            .as_ref()
            .is_some_and(|selected| selected.matches_product_invocation(product, invocation))
    }

    pub(crate) fn selected_temporary_directory(&self) -> Option<PathBuf> {
        self.shared
            .selected_local
            .as_ref()
            .and_then(|selected| selected.temporary_directory())
            .map(Path::to_path_buf)
    }

    pub fn with_selected_local_services(mut self, selected: RuntimeSelectedLocalServices) -> Self {
        Rc::make_mut(&mut self.shared).selected_local = Some(Rc::new(selected));
        self
    }

    pub fn require_selected_local_service(
        &self,
        issuer: &VerifiedNativeServiceIssuer,
        invocation: Digest,
    ) -> Result<(), crate::RuntimeError> {
        self.shared
            .selected_local
            .as_ref()
            .ok_or_else(|| mismatch("selected local services were not installed"))?
            .require(issuer, invocation)
    }

    /// Effect admission for ordinary Runtime helpers reached from an already
    /// selected native invocation. Absence is meaningful only in that scope;
    /// ordinary host sessions retain their existing compatibility behavior.
    /// Isolated Script workers also deny a missing local-effect witness.
    pub fn require_selected_local_effect(
        &self,
        effect: EffectKind,
    ) -> Result<(), crate::RuntimeError> {
        self.check_selected_local_effect(effect).map_err(|source| {
            let mut error = mismatch("selected native invocation lacks this local effect");
            error.source = Some(Box::new(source));
            error
        })
    }

    pub(crate) fn check_selected_local_effect(
        &self,
        effect: EffectKind,
    ) -> Result<(), SelectedLocalEffectDenied> {
        if let Some(selected) = &self.shared.selected_local {
            if !selected.has(effect) {
                return Err(SelectedLocalEffectDenied { effect });
            }
        } else if self.shared.deny_ambient_local {
            return Err(SelectedLocalEffectDenied { effect });
        }
        Ok(())
    }

    pub(crate) fn selected_filesystem_for_active_context(
        &self,
    ) -> Option<InvocationFilesystemSelection> {
        self.shared
            .selected_local
            .as_ref()
            .map(|selected| selected.filesystem_selection())
            .or_else(|| {
                self.shared
                    .deny_ambient_local
                    .then_some(InvocationFilesystemSelection::Denied {
                        directory: None,
                        environment_read: false,
                    })
            })
    }

    pub(crate) fn accepts_script_attachment_filesystem(&self) -> bool {
        self.shared.deny_ambient_local && self.shared.selected_local.is_none()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn invalid_folder(message: &str) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:batch:InvalidCurrentFolder")
        .build()
}

fn mismatch(message: &str) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Native:SelectedLocalServiceMismatch")
        .build()
}

//! The service ports of a session that only computes
//! ([`RuntimeStartupMode::ComputationOnly`](crate::context::RuntimeStartupMode)).
//!
//! The context applies [`RuntimeServicePorts::for_computation_only`] whenever ports are
//! installed, so a port added later reaches nothing unless it is listed here.

use super::{RuntimeSelectedLocalServices, RuntimeServicePorts};
use runmat_filesystem::{FsProvider, InvocationFilesystem, ProjectReadProvider};
use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

/// The files a computation-only session reads: one project's, or none. They also say whether the
/// session may run outside code.
#[derive(Clone)]
pub struct ComputationFiles {
    services: RuntimeSelectedLocalServices,
    /// The folder functions are also looked up in.
    functions: Option<PathBuf>,
}

/// What a computation-only session gets of one project.
#[derive(Clone, Copy, Debug)]
pub struct ProjectAccess<'a> {
    /// The project's folder.
    pub root: &'a Path,
    /// The folder functions are also looked up in, when it is in the project: the one the called
    /// function is in. MEX functions and Python modules beside it are found there.
    pub functions: Option<&'a Path>,
    /// Whether the session may run Python, Java, MEX functions, native libraries and other
    /// programs ([`crate::context::computation_only`]).
    pub outside_code: bool,
    /// Where `root` is on this computer, for outside code. Without it no program can be started.
    pub on_disk: Option<&'a Path>,
}

impl ComputationFiles {
    /// No files at all.
    pub fn none() -> Self {
        Self::over(
            Arc::new(runmat_filesystem::UnavailableFsProvider),
            PathBuf::from("/"),
            false,
        )
        .expect("the root folder is absolute")
    }

    /// The files under `root`, read through `provider`. Relative paths start at `root`, in every
    /// app. Functions are looked up there and then in `functions`, when it is in the project.
    pub async fn project(
        provider: Arc<dyn FsProvider>,
        root: &Path,
        functions: Option<&Path>,
    ) -> std::io::Result<Self> {
        let access = ProjectAccess {
            root,
            functions,
            outside_code: false,
            on_disk: None,
        };
        Self::open(provider, access).await
    }

    /// The project `access` names, read through `provider`.
    pub async fn open(
        provider: Arc<dyn FsProvider>,
        access: ProjectAccess<'_>,
    ) -> std::io::Result<Self> {
        let files = ProjectReadProvider::open_project(provider, access.root).await?;
        let on_disk = access.on_disk.filter(|_| access.outside_code);
        #[cfg(not(target_arch = "wasm32"))]
        let files = match on_disk {
            Some(on_disk) => files.starting_programs_in(on_disk.to_path_buf()),
            None => files,
        };
        let functions = match access.functions {
            Some(folder) => files.canonicalize(folder).await.ok(),
            None => None,
        };
        let files = match &functions {
            Some(folder) => files.read_by_functions_in(folder.clone()),
            None => files,
        };
        let root = files.root().to_path_buf();
        let python_modules = on_disk.and_then(|on_disk| {
            let inside = functions.as_ref()?.strip_prefix(&root).ok()?;
            Some(on_disk.join(inside))
        });
        let mut services = Self::over(Arc::new(files), root, access.outside_code)?.services;
        services.set_python_modules(python_modules);
        Ok(Self {
            services,
            functions,
        })
    }

    /// The search path of a session that reads these files.
    pub fn search_path(&self) -> crate::builtins::common::path_state::SearchPath {
        crate::builtins::common::path_state::SearchPath::of_folder(self.functions.as_deref())
    }

    pub fn allows_outside_code(&self) -> bool {
        self.services.allows_outside_code()
    }

    fn over(
        provider: Arc<dyn FsProvider>,
        folder: PathBuf,
        outside_code: bool,
    ) -> std::io::Result<Self> {
        // The session's environment is empty and its folder belongs to this invocation, so
        // reading them shows nothing of the machine.
        let filesystem = InvocationFilesystem::new(provider, folder.clone(), true, false)?;
        Ok(Self {
            services: RuntimeSelectedLocalServices::for_computation_only(
                filesystem,
                folder,
                outside_code,
            ),
            functions: None,
        })
    }
}

impl RuntimeServicePorts {
    pub(in crate::context) fn with_computation_files(self, files: ComputationFiles) -> Self {
        self.with_selected_local_services(files.services)
    }

    /// Whether this is a computation-only session's ports, and its host allows outside code.
    pub(crate) fn allows_outside_code(&self) -> bool {
        self.shared
            .selected_local
            .as_ref()
            .is_some_and(|files| files.allows_outside_code())
    }

    /// The folder on this computer that Python imports modules from first, in a computation-only
    /// session that may run outside code.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn python_modules(&self) -> Option<&Path> {
        self.shared.selected_local.as_ref()?.python_modules()
    }

    /// Drops every port that reaches outside the session. The files installed first stay:
    /// `installed` is what the context already holds, and only [`ComputationFiles`] are accepted.
    /// They also say whether the session may run outside code, which needs two ports: the one for
    /// Python, Java and native libraries, and the one that starts programs.
    pub(in crate::context) fn for_computation_only(mut self, installed: Option<&Self>) -> Self {
        let files = installed
            .and_then(|ports| ports.shared.selected_local.clone())
            .or_else(|| self.shared.selected_local.clone())
            .filter(|files| files.is_computation_only())
            .unwrap_or_else(|| Rc::new(ComputationFiles::none().services));
        let outside_code = files.allows_outside_code();
        if !outside_code {
            self.foreign = None;
        }
        let ports = &self.shared;
        // Every field is named: a new port does not compile until it is decided here.
        let kept = super::ServicePortSnapshot {
            deny_ambient_local: true,
            selected_local: Some(files),

            // The session's own language state and calls.
            call: ports.call.clone(),
            base_workspace: ports.base_workspace.clone(),
            object: ports.object.clone(),
            error: ports.error.clone(),
            local_tasks: ports.local_tasks.clone(),
            source_evaluation: ports.source_evaluation.clone(),
            source_analyzer: ports.source_analyzer.clone(),
            callable_artifacts: ports.callable_artifacts.clone(),
            timing: ports.timing.clone(),
            // Where numbers are computed and how much memory they may take.
            acceleration: ports.acceleration.clone(),
            placement: ports.placement.clone(),
            host_effect_resources: ports.host_effect_resources.clone(),
            blocking_cpu: ports.blocking_cpu.clone(),
            // The host gives this session settings held in memory
            // (`IsolatedMemoryPreferenceService`), never the person's.
            preferences: ports.preferences.clone(),
            user_path: ports.user_path.clone(),

            builtin: None,
            host: None,
            external_web: None,
            clipboard: None,
            web_viewer: None,
            graphics_presentation: None,
            graphics_callbacks: None,
            http: None,
            secret_vault: None,
            installation_settings: None,
            #[cfg(not(target_arch = "wasm32"))]
            process: ports.process.clone().filter(|_| outside_code),
            tcp: None,
            native: None,
            parallel: None,
            spmd: None,
            distributed: None,
            collective: None,
            selected_source_evaluation: None,
            selected_network: None,
            selected_ui: None,
            selected_callback: None,
            selected_dynamic: None,
            owned_builtin_work: None,
            program: None,
            analysis: None,
            fea_run_admission: None,
            sync_fea_run_admission: None,
        };
        self.shared = Rc::new(kept);
        self
    }
}

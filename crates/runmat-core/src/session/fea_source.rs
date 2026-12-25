use runmat_runtime::geometry::design_source;
use std::path::{Path, PathBuf};

use runmat_runtime::analysis::{
    FeaSourceCheckResult, FeaSourceSnapshotBuilder, FunctionFacts, FunctionRequest,
    LogicalSourcePath,
};

use super::RunMatSession;

/// Checked `.fea` source and the immutable project context used to check it.
///
/// Native execution consumes this product so it cannot rediscover a different project graph,
/// execution-profile catalog, or entry path after source checking succeeds.
#[derive(Debug)]
pub struct CheckedFeaSessionSource {
    pub(super) checked: runmat_runtime::analysis::CheckedFeaSource,
    pub(super) physical_path: PathBuf,
    pub(super) frozen_project: Option<runmat_package::FrozenProject>,
    pub(super) project_manifest: Option<runmat_config::project::ProjectManifest>,
    pub(super) program_environment: runmat_execution::ProgramEnvironment,
    pub(super) compatibility_mode: crate::CompatMode,
    pub(super) captured: Option<std::sync::Arc<std::collections::BTreeMap<PathBuf, Vec<u8>>>>,
}

impl CheckedFeaSessionSource {
    /// Canonical source/program identity shared by every execution host.
    pub fn program_revision(&self) -> Result<runmat_execution::ProgramRevision, String> {
        let (graph, source_digest) = match self.frozen_project() {
            Some(project) => (
                runmat_execution::Digest::from_bytes(*project.graph_digest().bytes()),
                runmat_execution::Digest::from_bytes(*project.source_revision().bytes()),
            ),
            None => {
                let mut graph = Vec::new();
                for (path, digest) in self.program.bound.graph.source_digests() {
                    graph.extend_from_slice(path.as_str().as_bytes());
                    graph.push(0);
                    graph.extend_from_slice(&digest.0);
                }
                graph.extend_from_slice(&self.check_result().revision.0);
                let root = self
                    .program
                    .bound
                    .graph
                    .modules
                    .get(&self.root_module)
                    .ok_or_else(|| "checked root module is absent".to_string())?;
                (
                    runmat_execution::Digest::sha256(graph),
                    runmat_execution::Digest::from_bytes(root.source.source_digest.0),
                )
            }
        };
        runmat_execution::ProgramRevision::new(
            graph,
            source_digest,
            self.program_environment().clone(),
        )
        .map_err(|error| error.to_string())
    }

    /// The complete immutable view used for candidate checking, when present.
    /// Materialization must not fall back to live files if a capture lacks a path.
    pub fn captured_sources(&self) -> Option<&std::collections::BTreeMap<PathBuf, Vec<u8>>> {
        self.captured.as_deref()
    }

    pub async fn read_source(&self, path: &Path) -> Result<Vec<u8>, String> {
        // A RunMat MCAD part or assembly reads as the exact geometry its regeneration writes,
        // from the same view as every other source.
        if design_source::is_design_geometry(&path.to_string_lossy()) {
            return match self.captured_sources() {
                Some(files) => design_source::captured_design_geometry(path, files).await,
                None => design_source::read_design_geometry_async(path).await,
            };
        }
        match self.captured_sources() {
            Some(files) => files.get(path).cloned().ok_or_else(|| {
                format!(
                    "source is absent from the checked capture: {}",
                    path.display()
                )
            }),
            None => runmat_filesystem::read_async(path)
                .await
                .map_err(|error| error.to_string()),
        }
    }

    pub const fn checked(&self) -> &runmat_runtime::analysis::CheckedFeaSource {
        &self.checked
    }

    pub fn physical_path(&self) -> &Path {
        &self.physical_path
    }

    pub const fn frozen_project(&self) -> Option<&runmat_package::FrozenProject> {
        self.frozen_project.as_ref()
    }

    pub const fn project_manifest(&self) -> Option<&runmat_config::project::ProjectManifest> {
        self.project_manifest.as_ref()
    }

    pub const fn program_environment(&self) -> &runmat_execution::ProgramEnvironment {
        &self.program_environment
    }

    pub const fn compatibility_mode(&self) -> crate::CompatMode {
        self.compatibility_mode
    }
}

impl std::ops::Deref for CheckedFeaSessionSource {
    type Target = runmat_runtime::analysis::CheckedFeaSource;

    fn deref(&self) -> &Self::Target {
        &self.checked
    }
}

impl RunMatSession {
    /// Check a `.fea` source against this session's exact frozen project and executable compiler.
    ///
    /// Hosts call this boundary instead of rebuilding module, callable, execution-profile, and
    /// geometry discovery independently. All source bytes are frozen before the compiler runs.
    pub async fn check_fea_source_path(
        &mut self,
        requested_path: &Path,
    ) -> Result<FeaSourceCheckResult, String> {
        let source =
            std::sync::Arc::new(self.load_and_check_fea_source_path(requested_path).await?);
        let result = source.check_result();
        self.retain_checked_fea_source(&result, source);
        Ok(result)
    }

    /// Load and check a `.fea` source while retaining its exact native execution context.
    pub async fn load_and_check_fea_source_path(
        &mut self,
        requested_path: &Path,
    ) -> Result<CheckedFeaSessionSource, String> {
        let project = self
            .project_handoff
            .as_ref()
            .map(|handoff| handoff.project.clone());
        let (source_root, physical_path, logical_path) =
            source_identity(requested_path, project.as_ref()).await?;
        let source = read_source(&physical_path, "FEA source").await?;
        let root = FeaSourceSnapshotBuilder::source_module(logical_path, source);
        let mut snapshot = FeaSourceSnapshotBuilder::new(&source_root, root)?;

        let mut attempted_modules = std::collections::BTreeSet::new();
        loop {
            let missing = snapshot
                .missing_module_paths()?
                .into_iter()
                .filter(|path| attempted_modules.insert(path.clone()))
                .collect::<Vec<_>>();
            if missing.is_empty() {
                break;
            }
            for logical_path in missing {
                let physical_path =
                    runmat_runtime::analysis::physical_source_path(&source_root, &logical_path)
                        .map_err(|error| error.to_string())?;
                // A read error is reported by the check at the module's import.
                match runmat_filesystem::read_async(&physical_path).await {
                    Ok(source) => snapshot.add_module(FeaSourceSnapshotBuilder::source_module(
                        logical_path,
                        source,
                    ))?,
                    Err(error) => snapshot.add_module_read_error(logical_path, error),
                }
            }
        }

        let project_manifest = project_manifest(project.as_ref()).await?;
        let profiles = execution_profiles(project_manifest.as_ref())?;
        let mut prepared = snapshot.prepare()?;
        let functions = match project.as_ref() {
            Some(project) => {
                self.compile_fea_function_facts(
                    project,
                    &physical_path,
                    prepared.function_requests()?,
                )
                .await?
            }
            None => {
                self.compile_fea_folder_function_facts(
                    &source_root,
                    prepared.function_requests()?,
                    None,
                )
                .await?
            }
        };
        let requests = prepared.requests(functions.clone(), profiles.clone())?;
        for request in requests.geometry {
            let physical_path =
                runmat_runtime::analysis::physical_source_path(&source_root, &request.logical_path)
                    .map_err(|error| error.to_string())?;
            if design_source::is_design_geometry(request.logical_path.as_str()) {
                // An evaluation failure is reported at the geometry's `design =` by the check.
                match design_source::read_design_geometry_async(&physical_path).await {
                    Ok(bytes) => prepared.add_geometry(request.logical_path, bytes)?,
                    Err(error) => prepared.add_geometry_failure(request.logical_path, error),
                }
            } else {
                match runmat_filesystem::read_async(&physical_path).await {
                    Ok(bytes) => prepared.add_geometry(request.logical_path, bytes)?,
                    Err(error) => prepared.add_geometry_read_error(request.logical_path, error),
                }
            }
        }
        // The study and its functions run as one project, so a study with functions carries the
        // project around it when the host named none. Like a script's project, it is found in the
        // files the host selected. One that can't be read is reported when the study runs.
        let frozen_project = match project {
            None if !functions.is_empty() => runmat_package::discover_frozen_project_from_async(
                &physical_path,
                Default::default(),
            )
            .await
            .unwrap_or_default(),
            project => project,
        };
        Ok(CheckedFeaSessionSource {
            checked: prepared.check(functions, profiles)?,
            captured: None,
            physical_path,
            frozen_project,
            project_manifest,
            program_environment: crate::program_environment(self.compat_mode()),
            compatibility_mode: self.compat_mode(),
        })
    }

    pub(super) async fn compile_fea_function_facts(
        &mut self,
        project: &runmat_package::FrozenProject,
        requester_path: &Path,
        requests: Vec<FunctionRequest>,
    ) -> Result<Vec<FunctionFacts>, String> {
        self.compile_fea_function_facts_from_view(project, requester_path, requests, None)
            .await
    }

    /// Facts for functions imported by a `.fea` file outside a `runmat.toml` project. As with
    /// MATLAB's current folder, the imported file is read from beside the study (below its
    /// source root) and compiled as a loose source; `captured` holds the bytes a workspace
    /// snapshot froze, when there is one.
    pub(super) async fn compile_fea_folder_function_facts(
        &mut self,
        source_root: &Path,
        requests: Vec<FunctionRequest>,
        captured: Option<&std::collections::BTreeMap<PathBuf, Vec<u8>>>,
    ) -> Result<Vec<FunctionFacts>, String> {
        let mut facts = Vec::with_capacity(requests.len());
        for request in requests {
            let source_path =
                runmat_runtime::analysis::physical_source_path(source_root, &request.module_path)
                    .map_err(|error| error.to_string())?;
            let source = match captured.and_then(|captured| captured.get(&source_path)) {
                Some(bytes) => bytes.clone(),
                None => read_source(&source_path, "imported function").await?,
            };
            let source_digest = runmat_execution::Digest::sha256(&source);
            let source_text = String::from_utf8(source).map_err(|_| {
                format!(
                    "imported function {} is not UTF-8 MATLAB text",
                    source_path.display()
                )
            })?;
            let interop = interop_digest(&source_path, &source_text, captured).await;
            let executable_source =
                crate::ExecutableSource::new("root", source_path.to_string_lossy(), source_text);
            let interface = self
                .compile_executable_unit(executable_source, None)
                .await
                .map_err(|error| {
                    format!(
                        "cannot compile imported function `{}`: {error}",
                        request.symbol
                    )
                })?
                .primary_function_interface(request.symbol.as_str())?;
            facts.push(function_facts(request, &source_digest, interop, interface));
        }
        Ok(facts)
    }

    pub(super) async fn compile_fea_function_facts_from_view(
        &mut self,
        project: &runmat_package::FrozenProject,
        requester_path: &Path,
        requests: Vec<FunctionRequest>,
        captured: Option<&std::collections::BTreeMap<PathBuf, Vec<u8>>>,
    ) -> Result<Vec<FunctionFacts>, String> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let project_revision = project.revision();
        let revision = runmat_execution::ProgramRevision::new(
            runmat_execution::Digest::from_bytes(*project_revision.graph_digest.bytes()),
            runmat_execution::Digest::from_bytes(*project_revision.source_revision.bytes()),
            crate::program_environment(self.compat_mode()),
        )
        .map_err(|error| error.to_string())?;
        let mut facts = Vec::with_capacity(requests.len());
        for request in requests {
            let source_path = runmat_runtime::analysis::physical_source_path(
                &project.workspace_root,
                &request.module_path,
            )
            .map_err(|error| error.to_string())?;
            let definition = runmat_package::resolve_visible_function_definition(
                project,
                requester_path,
                &source_path,
                request.symbol.as_str(),
            )?;
            let source_id = definition.source_id.as_ref().ok_or_else(|| {
                format!(
                    "imported function `{}` has no frozen source identity",
                    definition.qualified_name
                )
            })?;
            let source = match captured {
                Some(captured) => captured.get(&source_path).cloned().ok_or_else(|| {
                    format!(
                        "imported function is absent from the captured candidate: {}",
                        source_path.display()
                    )
                })?,
                None => read_source(&source_path, "imported function").await?,
            };
            let source_digest = runmat_execution::Digest::sha256(&source);
            if source_digest.bytes() != source_id.content_digest.bytes() {
                return Err(format!(
                    "imported function `{}` changed after the project source graph was frozen",
                    definition.qualified_name
                ));
            }
            let source_text = String::from_utf8(source).map_err(|_| {
                format!(
                    "imported function {} is not UTF-8 MATLAB text",
                    source_path.display()
                )
            })?;
            let interop = interop_digest(&source_path, &source_text, captured).await;
            let executable_source = crate::ExecutableSource::frozen(
                source_id.package_instance.to_string(),
                source_id.relative_path.as_str(),
                source_path.to_string_lossy(),
                source_text,
            );
            let compiled = match captured {
                Some(captured) => {
                    self.compile_executable_unit_from_snapshot(
                        executable_source,
                        revision.clone(),
                        &runmat_package::FrozenProjectHandoff::new(project.clone()),
                        captured,
                    )
                    .await
                }
                None => {
                    self.compile_executable_unit(executable_source, Some(revision.clone()))
                        .await
                }
            };
            let interface = compiled
                .map_err(|error| {
                    format!(
                        "cannot compile imported function `{}`: {error}",
                        definition.qualified_name
                    )
                })?
                .primary_function_interface(request.symbol.as_str())?;
            facts.push(function_facts(request, &source_digest, interop, interface));
        }
        Ok(facts)
    }
}

/// The analysis facts of one compiled imported function.
fn function_facts(
    request: FunctionRequest,
    source_digest: &runmat_execution::Digest,
    interop_digest: Option<[u8; 32]>,
    interface: crate::ExecutableFunctionInterface,
) -> FunctionFacts {
    FunctionFacts {
        module_path: request.module_path,
        symbol: request.symbol,
        source_digest: runmat_runtime::analysis::SourceDigest(*source_digest.bytes()),
        declaration_span: interface.declaration_span,
        inputs: interface
            .inputs
            .into_iter()
            .map(|parameter| runmat_types::OperationParameter {
                name: parameter.name,
                value: runmat_runtime::analysis::operation_pattern_from_value_fact(
                    &parameter.value,
                ),
                arity: parameter.arity,
                default: None,
            })
            .collect(),
        outputs: interface
            .outputs
            .iter()
            .map(runmat_runtime::analysis::operation_pattern_from_value_fact)
            .collect(),
        effects: interface.effects,
        cooperative_suspension: interface.cooperative_suspension,
        capabilities: interface.capabilities,
        interop_digest: interop_digest.map(runmat_runtime::analysis::SourceDigest),
    }
}

/// The digest of the interop files (MEX binaries, shared libraries, Python modules) the
/// imported function's file reaches from its folder, read from the capture when it holds them.
/// A generator's identity includes it, so rebuilding a library realizes the signal again.
async fn interop_digest(
    source_path: &Path,
    source_text: &str,
    captured: Option<&std::collections::BTreeMap<PathBuf, Vec<u8>>>,
) -> Option<[u8; 32]> {
    let folder = source_path.parent()?;
    let mut files = Vec::new();
    for relative in runmat_language::m_calls::interop_candidates(source_text) {
        let path = folder.join(&relative);
        let bytes = match captured.and_then(|captured| captured.get(&path)) {
            Some(bytes) => Some(bytes.clone()),
            None => runmat_filesystem::read_async(&path).await.ok(),
        };
        if let Some(bytes) = bytes {
            files.push((relative, bytes));
        }
    }
    runmat_language::m_calls::interop_files_digest(
        files
            .iter()
            .map(|(relative, bytes)| (relative.as_str(), bytes.as_slice())),
    )
}

async fn source_identity(
    requested_path: &Path,
    project: Option<&runmat_package::FrozenProject>,
) -> Result<(PathBuf, PathBuf, LogicalSourcePath), String> {
    if let Some(project) = project {
        let source_root = project.workspace_root.clone();
        let physical_path = if crate::diagnostic_path::source_path_is_absolute(requested_path)
            || requested_path.starts_with(&source_root)
        {
            requested_path.to_path_buf()
        } else {
            source_root.join(requested_path)
        };
        let logical_path =
            runmat_runtime::analysis::logical_source_path(&source_root, &physical_path)?;
        return Ok((source_root, physical_path, logical_path));
    }
    // Every path the check derives from the source root inherits its form: imported modules,
    // geometry files, and the files a referenced part or assembly reads. A design's `../`
    // imports can climb above the study's folder only from a rooted path, so a relative request
    // is rooted at the filesystem's current folder, the folder its reads resolve against.
    let requested_path = &rooted_request(requested_path)?;
    let study_folder = requested_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    // A study inside a project reads from the project's folder, the folder that holds the
    // nearest enclosing runmat.toml, as it does when the host hands the resolved project over
    // and as the editor checks it. So a study in a subfolder may import `../materials.module`
    // from the project root; an import that climbs above the project folder is still refused.
    // Without a manifest, a provider with a virtual rooted namespace (Desktop's project sandbox,
    // the browser's project) is itself the authorized project: its `/` is the project folder,
    // so a study in `analysis/V03/` may import `../../mechanical/parts/M7001.part`, and nothing
    // above the project can be named. On the native filesystem a study outside any project
    // reads from its own folder.
    let source_root =
        match runmat_config::project::discover_project_manifest_from_async(&study_folder).await {
            Some(manifest) => manifest
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| study_folder.clone()),
            None => authorized_namespace_root(requested_path).unwrap_or(study_folder),
        };
    let logical_path = runmat_runtime::analysis::logical_source_path(&source_root, requested_path)?;
    // The runtime rebuilds this file's path from its root and logical path. Use
    // that one spelling here too, so `study.fea` and `./study.fea` name the same
    // checked source when a preview revision is compared with the run.
    let physical_path = runmat_runtime::analysis::physical_source_path(&source_root, &logical_path)
        .map_err(|diagnostic| diagnostic.message)?;
    Ok((source_root, physical_path, logical_path))
}

/// The root of the selected provider's namespace when that namespace is the authorized project
/// (a virtual rooted provider), as the rooted `path` spells it; `None` on the native filesystem.
fn authorized_namespace_root(path: &Path) -> Option<PathBuf> {
    if runmat_filesystem::current_provider().path_namespace()
        != runmat_filesystem::FsPathNamespace::VirtualRooted
    {
        return None;
    }
    path.ancestors()
        .last()
        .filter(|root| !root.as_os_str().is_empty())
        .map(Path::to_path_buf)
}

/// `path` as a rooted path in the selected filesystem's namespace, joined to the current folder
/// when relative, with its `.` and `..` components resolved, so the project folder found above it,
/// and every path derived from that root, is lexically normalized.
fn rooted_request(path: &Path) -> Result<PathBuf, String> {
    if crate::diagnostic_path::source_path_is_absolute(path) {
        return Ok(runmat_runtime::analysis::lexically_normalized(path));
    }
    let current = runmat_filesystem::current_dir().map_err(|error| {
        format!(
            "cannot resolve FEA source path `{}` against the current folder: {error}",
            path.display()
        )
    })?;
    Ok(runmat_runtime::analysis::lexically_normalized(
        &current.join(path),
    ))
}

async fn project_manifest(
    project: Option<&runmat_package::FrozenProject>,
) -> Result<Option<runmat_config::project::ProjectManifest>, String> {
    let Some(project) = project else {
        return Ok(None);
    };
    runmat_config::project::load_project_manifest_async(&project.manifest_path)
        .await
        .map(Some)
        .map_err(|error| format!("cannot load FEA project manifest: {error}"))
}

pub(super) fn execution_profiles(
    manifest: Option<&runmat_config::project::ProjectManifest>,
) -> Result<Vec<runmat_runtime::analysis::ExecutionProfileFacts>, String> {
    let Some(manifest) = manifest else {
        return Ok(Vec::new());
    };
    runmat_runtime::analysis::remote_execution_profile_facts(
        manifest
            .execution_profiles
            .iter()
            .map(|(name, profile)| (name.clone(), profile.accelerator.is_some())),
    )
    .map_err(|error| error.to_string())
}

async fn read_source(path: &Path, label: &str) -> Result<Vec<u8>, String> {
    runmat_filesystem::read_async(path)
        .await
        .map_err(|error| format!("cannot read {label} {}: {error}", path.display()))
}

#[cfg(test)]
#[path = "fea_source_tests.rs"]
mod tests;

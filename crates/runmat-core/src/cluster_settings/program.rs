//! Project-only compiler for the portable, compiled-closure cluster Program.
use crate::{project_entrypoints::CapturedProjectEntrypoints, CompatMode, RunMatSession};
use runmat_config::{
    document::RunmatConfigFormat,
    project::ResolvedProjectEntrypoint,
    runtime::{ClusterRuntimePolicy, ForeignConfig, LanguageCompatMode},
};
use runmat_execution::{
    Digest, ExecutableEntrypointKind, ExecutableUnitEnvelope, OutputContract, ProgramRevision,
};
use runmat_execution_artifact::{
    ExecutableForm, ExecutionBundleBuilder, ProgramBuildRecipe, ProgramExecutionDescriptor,
};
use runmat_filesystem::{CapturedPinnedScope, CapturedReadScope};
use runmat_package::{FrozenProject, FrozenProjectHandoff};
use std::path::Path;

/// An exact compile together with the project revision and policy that produced
/// it. Hosts may inspect interop requirements before materializing the archive.
pub struct CompiledClusterProgram {
    handoff: FrozenProjectHandoff,
    policy: ClusterRuntimePolicy,
    envelope: ExecutableUnitEnvelope,
    revision: ProgramRevision,
}

pub struct ClusterProgramArtifacts {
    pub bundle_archive: Vec<u8>,
    pub descriptor: Vec<u8>,
}

/// Compile a shared source using the host's admitted immutable inputs. The
/// path is the resolved path from the original capture. All manifest and source
/// reads run through the attenuated pin; there is no unpinned fallback.
pub async fn prepare_captured_program(
    filesystem: &CapturedPinnedScope,
    source_path: &Path,
    function: Option<&str>,
) -> Result<CompiledClusterProgram, String> {
    let read = filesystem.immutable_input_read_scope().map_err(display)?;
    prepare_program_in_read_scope(&read, source_path, function).await
}

/// Compile a direct path under an explicitly retained read view. Local
/// Browser callers without immutable inputs use their captured local store.
/// Shared hosts requiring pins use [prepare_captured_program].
pub async fn prepare_program_in_read_scope(
    read: &CapturedReadScope,
    source_path: &Path,
    function: Option<&str>,
) -> Result<CompiledClusterProgram, String> {
    read.run(async {
        if !runmat_filesystem::current_provider()
            .path_namespace()
            .is_absolute(source_path)
        {
            return Err("cluster source path must be resolved by its captured filesystem".into());
        }
        let project =
            runmat_package::discover_frozen_project_from_async(source_path, Default::default())
                .await
                .map_err(display)?
                .ok_or("cluster program preparation requires a frozen RunMat project")?;
        let handoff = FrozenProjectHandoff::new(project);
        handoff.validate().map_err(display)?;
        let policy = read_project_policy(&handoff.project).await?;
        compile_project(handoff, source_path, function, policy).await
    })
    .await
    .map_err(display)?
}

/// Compile a named source using the same view that captured and resolved the
/// manifest. The named manifest remains the policy authority for listing and
/// preparation; compilation does not re-discover the project or the name.
pub async fn prepare_named_program(
    read: &CapturedReadScope,
    project: &CapturedProjectEntrypoints,
    target: &ResolvedProjectEntrypoint,
) -> Result<CompiledClusterProgram, String> {
    read.run(async {
        project
            .handoff
            .project
            .validate_root_manifest(&project.manifest)?;
        let policy = ClusterRuntimePolicy::from_project_document(
            &project.project_document.source,
            project.project_document.format,
        )
        .map_err(display)?;
        compile_project(
            project.handoff.clone(),
            &target.source_file,
            target.function.as_deref(),
            policy,
        )
        .await
    })
    .await
    .map_err(display)?
}

/// Read project-only policy using the current filesystem selection.
pub async fn read_project_policy(project: &FrozenProject) -> Result<ClusterRuntimePolicy, String> {
    let bytes = runmat_filesystem::read_async(&project.manifest_path)
        .await
        .map_err(display)?;
    let source = String::from_utf8(bytes).map_err(display)?;
    let format = RunmatConfigFormat::from_path(&project.manifest_path).map_err(display)?;
    ClusterRuntimePolicy::from_project_document(&source, format).map_err(display)
}

async fn compile_project(
    handoff: FrozenProjectHandoff,
    source_path: &Path,
    function: Option<&str>,
    policy: ClusterRuntimePolicy,
) -> Result<CompiledClusterProgram, String> {
    handoff.validate().map_err(display)?;
    let config = policy.runtime_config().map_err(display)?;
    // This producer has no provisioned external/native artifact closure.
    // Leave these settings to the existing CLI producer that owns that closure.
    if config.foreign != ForeignConfig::default() {
        return Err("native Python, Java and MEX settings require a native execution host".into());
    }
    let compatibility = match config.language.compat {
        LanguageCompatMode::RunMat => CompatMode::RunMat,
        LanguageCompatMode::Matlab => CompatMode::Matlab,
        LanguageCompatMode::Strict => CompatMode::Strict,
    };
    let project_revision = handoff.revision();
    let revision = ProgramRevision::new(
        Digest::from_bytes(*project_revision.graph_digest.bytes()),
        Digest::from_bytes(*project_revision.source_revision.bytes()),
        crate::program_environment(compatibility),
    )
    .map_err(display)?;
    let mut session = RunMatSession::with_options(false, false).map_err(display)?;
    session
        .apply_cluster_runtime_config(&config)
        .map_err(display)?;
    // Installing a native execution handoff can materialize foreign payloads
    // from host paths. This fresh, compile-only session needs just the catalog.
    session
        .publish_project_source_handoff(handoff.clone())
        .map_err(display)?;
    let source = crate::ExecutableSource::capture_project_primary(&handoff.project, source_path)
        .await
        .map_err(display)?;
    let unit = session
        .compile_executable_unit(source, Some(revision.clone()))
        .await
        .map_err(display)?;
    let envelope = unit.portable_envelope_for(function).map_err(display)?;
    if envelope.manifest.identity.entrypoint_function.is_none() {
        return Err("cluster programs require an executable script or function".into());
    }
    session.close_gracefully().await.map_err(display)?;
    Ok(CompiledClusterProgram {
        handoff,
        policy,
        envelope,
        revision,
    })
}

impl CompiledClusterProgram {
    pub fn envelope(&self) -> &ExecutableUnitEnvelope {
        &self.envelope
    }

    /// Produce transport bytes from the bound executable and policy, with no
    /// source filesystem access. Host interop admission precedes this call.
    pub fn into_artifacts(self) -> Result<ClusterProgramArtifacts, String> {
        let Self {
            handoff,
            policy,
            envelope,
            revision,
        } = self;
        let identity = &envelope.manifest.identity;
        let outputs = match identity.entrypoint_kind {
            ExecutableEntrypointKind::Script => 0,
            ExecutableEntrypointKind::Function => 1,
            ExecutableEntrypointKind::DeclarationOnly => {
                return Err("cluster programs require an executable script or function".into())
            }
        };
        let entrypoint = identity
            .entrypoint_function
            .ok_or("cluster program has no semantic entrypoint")?;
        let recipe = ProgramBuildRecipe {
            schema_version: runmat_execution_artifact::PROGRAM_BUILD_RECIPE_SCHEMA_VERSION,
            program_revision: revision.clone(),
            entrypoint: identity.entrypoint.clone(),
            outputs: OutputContract {
                requested_outputs: outputs,
                owned_work: None,
            },
            execution_mode: "interpreter".into(),
            target: runmat_execution_artifact::ProgramTarget::portable(
                "portable-executable-unit-v3",
            ),
            interop: envelope.manifest.interop.clone(),
            foreign_policy: None,
            accelerators: runmat_execution::resource::accelerator_requirements_for_capabilities(
                &envelope.manifest.capabilities,
            )
            .map_err(display)?,
            features: Default::default(),
            compile_options: Default::default(),
            source_objects: Vec::new(),
            expected_artifact_id: None,
        };
        let runtime_policy = super::capture_project_policy(&policy)?;
        let reader = |_: &Path| {
            Err(runmat_execution_artifact::ArtifactError::Invalid(
                "compiled cluster bundle must not reread source".into(),
            ))
        };
        let bundle = ExecutionBundleBuilder::new(&handoff.project, revision, reader)
            .map_err(display)?
            .with_compiled_package_closure()
            .with_materialized_program(
                recipe,
                ExecutableForm::ExecutableUnitV4,
                envelope.canonical_bytes().map_err(display)?,
            )
            .with_project_runtime_policy_object(runtime_policy)
            .map_err(display)?
            .build()
            .map_err(display)?;
        let descriptor = ProgramExecutionDescriptor {
            session: runmat_execution::InvocationSession::Full,
            console: Some(runmat_execution::console::ConsoleLimits::CLUSTER_RUN),
            environment: Default::default(),
            schema_version: runmat_execution_artifact::PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
            recipe: bundle.manifest.recipes[0].clone(),
            artifact: bundle.manifest.artifacts[0].clone(),
            callable: runmat_execution::ProgramCallable::semantic(
                runmat_execution::ProgramFunctionId(entrypoint.0),
                None,
            ),
            requested_outputs: outputs,
        };
        let descriptor = serde_json::to_vec(&descriptor).map_err(display)?;
        let mut bundle_archive = Vec::new();
        runmat_execution_artifact::archive::write_bundle(
            &bundle,
            &mut bundle_archive,
            Default::default(),
        )
        .map_err(display)?;
        Ok(ClusterProgramArtifacts {
            bundle_archive,
            descriptor,
        })
    }
}

fn display(error: impl std::fmt::Display) -> String {
    error.to_string()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use runmat_filesystem::{
        pinned::{InputManifest, PinnedContent, PinnedEntry},
        workspace::WorkspaceCaptureRequest,
        FsProvider, MemoryFsProvider,
    };
    use std::sync::Arc;

    #[test]
    fn cluster_program_uses_only_the_exact_pinned_project_inputs() {
        let _lock = runmat_filesystem::provider_override_lock();
        let original = Arc::new(MemoryFsProvider::with_current_dir("/workspace"));
        original
            .write_project_path(
                "/workspace/runmat.toml",
                b"[package]\nname = 'captured'\n[sources]\nroots = ['src']\n",
            )
            .unwrap();
        original
            .write_project_path("/workspace/src/main.m", b"answer = 42;")
            .unwrap();
        let _provider = runmat_filesystem::replace_provider(original.clone());
        futures::executor::block_on(async {
            let (capture, paths) =
                CapturedReadScope::capture(&[Path::new("src/main.m"), Path::new(".")], None)
                    .unwrap();
            let tree = original
                .capture_workspace(WorkspaceCaptureRequest {
                    root: "/workspace".into(),
                    excluded_subtrees: vec![],
                    max_files: 2,
                    max_bytes: 1024,
                })
                .await
                .unwrap();
            let inputs = InputManifest {
                snapshot_id: "cluster-producer-test".into(),
                entries: tree
                    .files
                    .into_iter()
                    .map(|file| PinnedEntry {
                        path: tree.root.join(file.path).to_str().unwrap().to_owned(),
                        content: PinnedContent::File {
                            version_id: file.version,
                            size: file.bytes.len() as u64,
                        },
                    })
                    .collect(),
            };
            let pin = capture.pin_inputs(inputs).unwrap();
            let scope = capture.pinned(pin).unwrap();
            let generated = Path::new("/workspace/src/generated.m");
            scope
                .run(async {
                    runmat_filesystem::write_async(generated, b"generated = 1;")
                        .await
                        .unwrap();
                    assert_eq!(
                        runmat_filesystem::read_async(generated).await.unwrap(),
                        b"generated = 1;"
                    );
                })
                .await
                .unwrap();

            let replacement = Arc::new(MemoryFsProvider::with_current_dir("/workspace"));
            replacement
                .write_project_path("/workspace/runmat.toml", b"invalid live replacement")
                .unwrap();
            replacement
                .write_project_path("/workspace/src/main.m", b"invalid live replacement")
                .unwrap();
            let _replacement = runmat_filesystem::replace_provider(replacement);
            assert!(prepare_captured_program(&scope, generated, None)
                .await
                .is_err());
            let compiled = prepare_captured_program(&scope, &paths[0], None)
                .await
                .unwrap();
            assert_eq!(
                compiled.envelope().manifest.identity.entrypoint_kind,
                ExecutableEntrypointKind::Script
            );
            let artifacts = compiled.into_artifacts().unwrap();
            let descriptor: ProgramExecutionDescriptor =
                serde_json::from_slice(&artifacts.descriptor).unwrap();
            descriptor.validate().unwrap();
            assert_eq!(descriptor.requested_outputs, 0);
            assert_eq!(
                descriptor.console,
                Some(runmat_execution::console::ConsoleLimits::CLUSTER_RUN)
            );
            let bundle = runmat_execution_artifact::archive::read_bundle(
                artifacts.bundle_archive.as_slice(),
                Default::default(),
            )
            .unwrap();
            assert_eq!(descriptor.recipe, bundle.manifest.recipes[0]);
            assert_eq!(descriptor.artifact, bundle.manifest.artifacts[0]);
            assert!(super::super::decode_project_policy(&bundle)
                .unwrap()
                .is_some());
        });
    }
}

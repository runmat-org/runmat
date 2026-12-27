//! What a simulation sent to a cluster consists of: the root, the bundle and what its result is
//! checked against. The submission sends exactly this.
use anyhow::{bail, Context, Result};
use runmat_analysis_core::AuthoredStudyInputBinding;
use runmat_analysis_execution::assessment_program::FrozenAssessmentCallable;
use runmat_analysis_execution::checked_fea_artifact_access;
use runmat_analysis_language::{ResolvedAnalysisStudy, ResolvedAnalysisSweep};
use runmat_config::runtime::{ClusterRuntimePolicy, RunMatRuntimeConfig};
use runmat_execution::ProgramRevision;
use runmat_execution_artifact::archive::{write_bundle, ArchiveLimits};
use runmat_execution_artifact::{ExecutionBundleBuilder, ProgramArtifact, ProgramBuildRecipe};
use runmat_execution_runner_native::{
    prepare_structural_sweep_root, PreparedStructuralStudyRoot, PreparedStructuralSweepRoot,
    StructuralStudyResultExpectation, StructuralSweepResultExpectation,
    StructuralSweepRootPreparation,
};

use super::super::preparation::{portable_root, prepare_study, FeaComputeAllocation};
use super::super::remote::{prepare_typed_remote_execution, prepare_typed_remote_sweep_execution};
use super::super::source::NativeCheckedFeaSource;
use crate::commands::job::submit::PreparedRemoteExecution;

pub(in crate::commands::fea) struct PackedSimulation<Root, Expectation, Functions> {
    pub root: Root,
    pub revision: ProgramRevision,
    pub bundle_archive: Vec<u8>,
    /// Saved with the run and compared with the result that comes back.
    pub expectation: Expectation,
    pub assessment_functions: Functions,
}

pub(in crate::commands::fea) type PackedStudy = PackedSimulation<
    PreparedStructuralStudyRoot,
    StructuralStudyResultExpectation,
    Vec<FrozenAssessmentCallable>,
>;

pub(in crate::commands::fea) type PackedSweep = PackedSimulation<
    PreparedStructuralSweepRoot,
    StructuralSweepResultExpectation,
    Vec<Vec<FrozenAssessmentCallable>>,
>;

impl PackedStudy {
    pub fn worker_cpu_millicores(&self) -> Result<u32> {
        worker_cpu_millicores(std::slice::from_ref(&self.expectation))
    }
}

impl PackedSweep {
    pub fn worker_cpu_millicores(&self) -> Result<u32> {
        worker_cpu_millicores(&self.expectation.studies)
    }
}

/// A packed root, bound to the run that the server created for it.
pub(in crate::commands::fea) trait PackedRoot {
    fn for_run(
        self,
        run_id: &str,
        revision: ProgramRevision,
        bundle_archive: Vec<u8>,
    ) -> Result<PreparedRemoteExecution>;
}

impl PackedRoot for PreparedStructuralStudyRoot {
    fn for_run(
        self,
        run_id: &str,
        revision: ProgramRevision,
        bundle_archive: Vec<u8>,
    ) -> Result<PreparedRemoteExecution> {
        let root = self.rebind_artifact_access(checked_fea_artifact_access(run_id))?;
        prepare_typed_remote_execution(root, revision, bundle_archive)
    }
}

impl PackedRoot for PreparedStructuralSweepRoot {
    fn for_run(
        self,
        run_id: &str,
        revision: ProgramRevision,
        bundle_archive: Vec<u8>,
    ) -> Result<PreparedRemoteExecution> {
        let root = self.rebind_artifact_access(checked_fea_artifact_access(run_id))?;
        prepare_typed_remote_sweep_execution(root, revision, bundle_archive)
    }
}

pub(in crate::commands::fea) async fn pack_study(
    source: &NativeCheckedFeaSource,
    study: ResolvedAnalysisStudy,
    inputs: &[AuthoredStudyInputBinding],
    authority: &str,
    compute: &FeaComputeAllocation,
    project_policy: &ClusterRuntimePolicy,
    config: &RunMatRuntimeConfig,
) -> Result<PackedStudy> {
    let prepared = prepare_study(source, study, inputs, authority, compute, config).await?;
    let root = portable_root(prepared.root)?;
    let mut expectation = root.result_expectation();
    expectation.accelerator_placement = compute.placement.clone();
    let assessment_functions = assessment_functions(source, &expectation).await?;
    let bundle_archive = bundle_archive(
        source,
        &prepared.revision,
        project_policy,
        root.required_programs()
            .iter()
            .map(|program| (program.recipe.clone(), program.artifact.clone())),
    )?;
    Ok(PackedSimulation {
        root,
        revision: prepared.revision,
        bundle_archive,
        expectation,
        assessment_functions,
    })
}

pub(in crate::commands::fea) async fn pack_sweep(
    source: &NativeCheckedFeaSource,
    sweep: &ResolvedAnalysisSweep,
    cases: &[runmat_analysis_core::AuthoredSweepCase],
    authority: &str,
    compute: &FeaComputeAllocation,
    project_policy: &ClusterRuntimePolicy,
    config: &RunMatRuntimeConfig,
) -> Result<PackedSweep> {
    let PreparedTypedSweep { root, revision } =
        prepare_sweep_root(source, sweep, cases, authority, compute, config).await?;
    let mut expectation = root.result_expectation();
    let mut functions = Vec::with_capacity(expectation.studies.len());
    for study in &mut expectation.studies {
        study.accelerator_placement = compute.placement.clone();
        functions.push(assessment_functions(source, study).await?);
    }
    let bundle_archive = bundle_archive(
        source,
        &revision,
        project_policy,
        root.required_programs()
            .into_iter()
            .map(|program| (program.recipe, program.artifact)),
    )?;
    Ok(PackedSimulation {
        root,
        revision,
        bundle_archive,
        expectation,
        assessment_functions: functions,
    })
}

async fn assessment_functions(
    source: &NativeCheckedFeaSource,
    study: &StructuralStudyResultExpectation,
) -> Result<Vec<FrozenAssessmentCallable>> {
    runmat_execution_runner_native::freeze_fea_assessment_functions(
        &source.session_source,
        &study.study.assessments,
    )
    .await
    .map_err(anyhow::Error::msg)
}

fn bundle_archive(
    source: &NativeCheckedFeaSource,
    revision: &ProgramRevision,
    project_policy: &ClusterRuntimePolicy,
    programs: impl IntoIterator<Item = (ProgramBuildRecipe, ProgramArtifact)>,
) -> Result<Vec<u8>> {
    let frozen = source
        .frozen_project
        .as_ref()
        .context("remote typed FEA requires an enclosing frozen RunMat project")?;
    runmat_core::cluster_settings::validate_program_environment(project_policy, revision)
        .map_err(anyhow::Error::msg)?;
    let runtime_policy = runmat_core::cluster_settings::capture_project_policy(project_policy)
        .map_err(anyhow::Error::msg)?;
    let mut builder = ExecutionBundleBuilder::native(frozen, revision.clone())?
        .with_compiled_package_closure()
        .with_project_runtime_policy_object(runtime_policy)?;
    for (recipe, artifact) in programs {
        builder =
            builder.with_materialized_program(recipe, artifact.form, artifact.executable_bytes);
    }
    let mut archive = Vec::new();
    write_bundle(&builder.build()?, &mut archive, ArchiveLimits::default())?;
    Ok(archive)
}

/// The CPU each worker is requested with: what the prepared studies plan with. The main program
/// compares its workers with the same plan, and the result is checked against it.
pub(super) fn worker_cpu_millicores(studies: &[StructuralStudyResultExpectation]) -> Result<u32> {
    let mut plans = studies.iter().map(|study| study.local_execution);
    let plan = plans.next().context("the submission contains no study")?;
    if plans.any(|other| other != plan) {
        bail!("the cases of a sweep must plan with the same cpu_threads_per_worker");
    }
    Ok(plan.checked_cpu_millicores()?)
}

pub(super) struct PreparedTypedSweep {
    pub root: PreparedStructuralSweepRoot,
    pub revision: ProgramRevision,
}

pub(super) async fn prepare_sweep_root(
    source: &NativeCheckedFeaSource,
    sweep: &ResolvedAnalysisSweep,
    cases: &[runmat_analysis_core::AuthoredSweepCase],
    authority: &str,
    compute: &FeaComputeAllocation,
    config: &RunMatRuntimeConfig,
) -> Result<PreparedTypedSweep> {
    let mut studies = Vec::with_capacity(cases.len());
    for case in cases {
        let inputs = case
            .bindings
            .iter()
            .cloned()
            .map(|binding| AuthoredStudyInputBinding {
                input_id: binding.input_id,
                value: binding.value,
            })
            .collect::<Vec<_>>();
        let prepared = prepare_study(
            source,
            sweep.study.clone(),
            &inputs,
            authority,
            compute,
            config,
        )
        .await?;
        studies.push(portable_root(prepared.root)?);
    }
    let revision = studies
        .first()
        .map(|study| study.request().recipe.program_revision.clone())
        .context("typed FEA sweep contains no prepared studies")?;
    let identities = studies
        .iter()
        .map(|study| {
            runmat_analysis_fea::execution::StudyIdentity::from_authored_digest(
                study.authored_study_digest(),
                None,
            )
        })
        .collect::<runmat_analysis_fea::execution::AnalysisExecutionResult<Vec<_>>>()?;
    let authored = serde_json::to_vec(&sweep.sweep)?;
    let definition = runmat_analysis_fea::execution::SweepDefinition::new(
        runmat_execution::Digest::sha256(
            [
                b"runmat-typed-fea-sweep/v1\0".as_slice(),
                authored.as_slice(),
            ]
            .concat(),
        ),
        identities,
        runmat_analysis_fea::execution::SweepCompositionPolicy::CollectAll,
    )?;
    let root = prepare_structural_sweep_root(StructuralSweepRootPreparation {
        program_revision: revision.clone(),
        artifact_access: checked_fea_artifact_access(authority),
        definition,
        studies,
    })?;
    Ok(PreparedTypedSweep { root, revision })
}

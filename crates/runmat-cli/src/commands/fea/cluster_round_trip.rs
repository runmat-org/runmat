//! The sender's two ends of a cluster simulation, for the test that joins them without a server:
//! what a submission sends, and the reading of the result that comes back.
use std::path::Path;

use anyhow::{bail, Context, Result};
use runmat_config::runtime::{ClusterRuntimePolicy, RunMatRuntimeConfig};
use runmat_execution_artifact::{
    ProgramExecutionDescriptor, ProgramExecutionObject, ProgramExecutionObjectLocation,
    ProgramExecutionRequest, ProgramExecutionResponse,
};
use runmat_execution_runner_native::CompletedFeaStudyResult;
use runmat_runtime::analysis::{
    AnalysisStudyRunData, FeaRootSelector, ResolvedFeaRoot, SourceDigest,
};

use super::preparation::FeaComputeAllocation;
use super::remote::{materialize_fea_study, materialize_fea_sweep, MaterializedFeaSweepTerminal};
use super::run::packing::{pack_study, pack_sweep, PackedRoot};
use crate::cli::Cli;
use crate::commands::job::secret::SavedOutputIntent;
use crate::commands::job::submit::PreparedRemoteExecution;

/// A simulation as the cluster receives it.
pub struct SentSimulation {
    pub bundle_archive: Vec<u8>,
    pub request: ProgramExecutionRequest,
    pub objects: Vec<ProgramExecutionObject>,
    /// CPU requested for each worker.
    pub worker_cpu_millicores: u32,
    /// The revision of the source that was checked for the run.
    pub checked_revision: SourceDigest,
}

/// One study as the sender saved it: the numerical result and its publication.
pub type SavedStudy = (CompletedFeaStudyResult, AnalysisStudyRunData);

/// What the sender keeps to read the result.
pub struct SavedRun {
    run_id: String,
    /// `SavedOutputIntent`, encoded as it is saved with the run.
    output_intent: Vec<u8>,
}

/// Check and pack one root of a project's `.fea` file for the run `run_id`.
pub async fn send(
    path: &Path,
    selector: &FeaRootSelector,
    cli: &Cli,
    run_id: &str,
) -> Result<(SentSimulation, SavedRun)> {
    let config = RunMatRuntimeConfig::default();
    let source = super::source::check_source_for_cluster(path, cli, &config).await?;
    if !source.check_result().status.is_valid() {
        bail!("invalid source: {:#?}", source.check_result().diagnostics);
    }
    let frozen = source
        .frozen_project
        .as_ref()
        .context("the source has no project")?;
    let policy = ClusterRuntimePolicy::from_project_file(&frozen.manifest_path)?;
    let compute = FeaComputeAllocation {
        backend: runmat_analysis_fea::ComputeBackend::Cpu,
        accelerators: Vec::new(),
        placement: Default::default(),
    };
    // A submission packs before the server has named the run.
    let authority = "bundle-sizing-authority";
    let (prepared, worker_cpu_millicores, intent) = match source
        .resolve_root(Some(selector))
        .map_err(anyhow::Error::new)?
    {
        ResolvedFeaRoot::Study(study) => {
            let packed =
                pack_study(&source, study, &[], authority, &compute, &policy, &config).await?;
            let cpu = packed.worker_cpu_millicores()?;
            let prepared = packed
                .root
                .for_run(run_id, packed.revision, packed.bundle_archive)?;
            let intent = SavedOutputIntent::FeaStudy {
                study_id: packed.expectation.study.study_id.clone(),
                expectation: Box::new(packed.expectation),
                assessment_functions: packed.assessment_functions,
            };
            (prepared, cpu, intent)
        }
        ResolvedFeaRoot::Sweep(sweep) => {
            let cases = sweep
                .sweep
                .expand_cases(&sweep.study.study)
                .map_err(anyhow::Error::new)?;
            let packed = pack_sweep(
                &source, &sweep, &cases, authority, &compute, &policy, &config,
            )
            .await?;
            let cpu = packed.worker_cpu_millicores()?;
            let prepared = packed
                .root
                .for_run(run_id, packed.revision, packed.bundle_archive)?;
            let intent = SavedOutputIntent::FeaSweep {
                sweep_id: sweep.sweep.sweep_id.clone(),
                case_ids: cases.into_iter().map(|case| case.case_id).collect(),
                expectation: Box::new(packed.expectation),
                assessment_functions: packed.assessment_functions,
            };
            (prepared, cpu, intent)
        }
    };
    let PreparedRemoteExecution {
        bundle_archive,
        descriptor,
        mut inputs,
        objects,
        ..
    } = prepared;
    // A submission names each input by the identity its upload was given.
    inputs.objects = objects
        .iter()
        .enumerate()
        .map(|(index, object)| ProgramExecutionObjectLocation {
            reference: object.reference.clone(),
            artifact_id: format!("input-{index}"),
        })
        .collect();
    let descriptor: ProgramExecutionDescriptor = serde_json::from_slice(&descriptor)?;
    Ok((
        SentSimulation {
            bundle_archive,
            request: ProgramExecutionRequest::from_parts(descriptor, inputs)?,
            objects,
            worker_cpu_millicores,
            checked_revision: source.check_result().revision,
        },
        SavedRun {
            run_id: run_id.into(),
            output_intent: serde_json::to_vec(&intent)?,
        },
    ))
}

impl SavedRun {
    /// Read and publish the downloaded result: one entry for a study, one for each case of a
    /// sweep. A case without a result has the text that the sender shows for it.
    pub async fn read(
        self,
        response: ProgramExecutionResponse,
        objects: Vec<ProgramExecutionObject>,
    ) -> Result<Vec<Result<SavedStudy, String>>> {
        match serde_json::from_slice(&self.output_intent)? {
            SavedOutputIntent::FeaStudy {
                expectation,
                assessment_functions,
                ..
            } => {
                let study = materialize_fea_study(
                    &self.run_id,
                    response,
                    objects,
                    *expectation,
                    &assessment_functions,
                )
                .await?;
                Ok(vec![Ok((study.result, study.publication))])
            }
            SavedOutputIntent::FeaSweep {
                expectation,
                assessment_functions,
                ..
            } => {
                let sweep = materialize_fea_sweep(
                    &self.run_id,
                    response,
                    objects,
                    *expectation,
                    &assessment_functions,
                )
                .await?;
                Ok(sweep
                    .entries
                    .into_iter()
                    .map(|entry| match entry.terminal {
                        MaterializedFeaSweepTerminal::Succeeded(study) => {
                            Ok((study.result, study.publication))
                        }
                        MaterializedFeaSweepTerminal::Failed(message)
                        | MaterializedFeaSweepTerminal::Indeterminate(message) => Err(message),
                        MaterializedFeaSweepTerminal::Cancelled => Err("cancelled".into()),
                    })
                    .collect())
            }
            _ => bail!("the saved run is not a simulation"),
        }
    }
}

//! Remote authored study submission through the portable root shared by every family.
use super::*;

#[expect(
    clippy::too_many_arguments,
    reason = "FEA alpha execution-context structure is deferred under the approved 1.0 hardening scope"
)]
pub(super) async fn execute_study_remotely(
    source: &NativeCheckedFeaSource,
    study: ResolvedAnalysisStudy,
    inputs: Vec<AuthoredStudyInputBinding>,
    target: RemoteExecutionTarget,
    compute: FeaComputeAllocation,
    project_policy: runmat_config::runtime::ClusterRuntimePolicy,
    config: &RunMatRuntimeConfig,
    cluster_time: Option<std::time::Duration>,
    json: bool,
) -> Result<()> {
    let packed = pack_study(
        source,
        study,
        &inputs,
        "bundle-sizing-authority",
        &compute,
        &project_policy,
        config,
    )
    .await?;
    let worker_cpu_millicores = packed.worker_cpu_millicores()?;
    let PackedSimulation {
        root,
        revision,
        bundle_archive,
        expectation,
        assessment_functions,
    } = packed;
    let study_id = expectation.study.study_id.clone();
    let bundle_size = bundle_archive.len();
    let revision_for_root = revision.clone();
    let committed = crate::commands::job::submit::submit_scoped(
        revision.clone(),
        bundle_size,
        |run_id| root.for_run(run_id, revision_for_root, bundle_archive),
        RemoteSubmissionOptions {
            console: None,
            project: target.project,
            cluster: target.cluster,
            queue: target.queue,
            trust_identity: target.trust_identity,
            idempotency_key: target.idempotency_key,
            workers: target.workers.max(1),
            worker_cpu_millicores,
            cluster_time,
            accelerator: compute.accelerators.first().cloned(),
            on_run_created: None,
            output_intent: SavedOutputIntent::FeaStudy {
                study_id,
                expectation: Box::new(expectation),
                assessment_functions,
            },
        },
    )
    .await?;
    if target.detach {
        if json {
            println!("{}", serde_json::to_string(&committed)?);
        } else {
            println!(
                "{} {} ({})",
                presentation::stdout().success("FEA job"),
                committed.id,
                committed.state
            );
        }
        return Ok(());
    }
    crate::commands::job::attach::attach(&committed.id, false, json).await
}

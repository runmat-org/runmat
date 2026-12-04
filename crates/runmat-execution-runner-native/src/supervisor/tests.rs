use std::os::unix::fs::PermissionsExt as _;
use std::time::Duration;

use runmat_execution::{
    value::PayloadGraph, Digest, OutputContract, ProgramInvocationContext, ProgramRuntimeFailure,
};
use runmat_execution_artifact::{
    ExecutableForm, GraphExecutionRequest, GraphInvocationRoots, ProgramArtifact,
    ProgramBuildRecipe, ProgramExecutionResponse,
};
use runmat_execution_runner::AttemptResourceAccounting;

use super::auth::{constant_time_eq, read_token};
use super::driver_files::write_completion;
use super::model::{
    BatchSubmission, DriverCompletion, GraphBatchSubmission, LocalJobState, LocalJobWorkloadKind,
    ProgramBatchSubmission, MIN_RETENTION_MILLIS,
};
use super::store::{JobStore, SupervisorPaths};
pub(super) use super::test_support::original_program_submission;
use super::{LocalSupervisor, LocalSupervisorConfig};

mod borrowing;
mod submission_wire;
mod script_worker;

pub(super) fn test_config(temp: &tempfile::TempDir) -> LocalSupervisorConfig {
    let executable = temp.path().join("driver.sh");
    std::fs::write(
        &executable,
        r#"#!/bin/sh
set -eu
job="$RUNMAT_EXECUTION_JOB_DIR"
tmp="$job/driver.helper.tmp"
printf '{"schema_version":2,"process_id":%s,"attempt_id":null}' "$$" > "$tmp"
mv "$tmp" "$job/driver.json"
if grep -q LONG "$job"/*.m; then
  sleep 60
else
  : > "$job/helper.ready"
  while [ ! -f "$job/helper.release" ]; do sleep 0.01; done
fi
tmp="$job/completion.helper.tmp"
printf '{"schema_version":4,"success":true,"exit_code":0,"message":null}' > "$tmp"
mv "$tmp" "$job/completion.json"
: > "$job/helper.completed"
"#,
    )
    .unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut execution = crate::NativeExecutionConfig::for_current_executable().unwrap();
    execution.executable = executable;
    execution.max_workers = 1;
    execution.max_stderr_bytes = 1024;
    execution.max_object_bytes = 1024 * 1024;
    LocalSupervisorConfig::new(
        execution,
        SupervisorPaths::new(temp.path().join("state")).unwrap(),
    )
    .unwrap()
}

fn submission(source: &[u8], key: Option<&str>) -> BatchSubmission {
    BatchSubmission {
        source_name: "job.m".into(),
        source: source.to_vec(),
        arguments: Vec::new(),
        working_directory: std::env::current_dir()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        idempotency_key: key.map(str::to_owned),
        retention_millis: MIN_RETENTION_MILLIS,
    }
}

// witness: FEA-MESH-EXECUTION-001/worker_loss_and_transfer @
//   shared_infrastructure/canonical_mixed_topology/durable; coverage: partial;
//   boundary: A detached job survives supervisor reopen and idempotent resubmission; meshing stages
//   are not the workload here.
#[tokio::test]
async fn detached_job_survives_supervisor_reopen_and_submission_is_idempotent() {
    let temp = tempfile::tempdir().unwrap();
    let config = test_config(&temp);
    let first = LocalSupervisor::open(config.clone()).unwrap();
    let (record, duplicate) = first
        .submit(submission(b"pause(0.2)", Some("same-request")))
        .await
        .unwrap();
    assert!(!duplicate);
    let (same, duplicate) = first
        .submit(submission(b"pause(0.2)", Some("same-request")))
        .await
        .unwrap();
    assert!(duplicate);
    assert_eq!(same.handle.id, record.handle.id);
    assert!(first
        .submit(submission(b"different", Some("same-request")))
        .await
        .is_err());
    let job_dir = config.paths.jobs.join(record.handle.id.to_string());
    if !wait_for_helper(&job_dir.join("helper.ready")).await {
        let diagnostic = first.show(record.handle.id).await;
        let _ = first.cancel(record.handle.id).await;
        panic!("driver did not reach readiness handshake: {diagnostic:?}");
    }
    drop(first);

    let reopened = LocalSupervisor::open(config).unwrap();
    // The detached driver is demonstrably alive across reopen and cannot finish
    // until this supervisor releases it. Time passing is not completion evidence.
    let running = reopened.show(record.handle.id).await.unwrap();
    if running.state != LocalJobState::Running {
        let _ = reopened.cancel(record.handle.id).await;
        panic!("driver did not survive supervisor reopen: {running:?}");
    }
    std::fs::write(job_dir.join("helper.release"), b"release").unwrap();
    if !wait_for_helper(&job_dir.join("helper.completed")).await {
        let diagnostic = reopened.show(record.handle.id).await;
        let _ = reopened.cancel(record.handle.id).await;
        panic!("driver did not acknowledge durable completion: {diagnostic:?}");
    }
    let recovered = reopened.show(record.handle.id).await.unwrap();
    assert_eq!(recovered.state, LocalJobState::Succeeded);
    assert_eq!(recovered.exit_code, Some(0));
}

async fn wait_for_helper(marker: &std::path::Path) -> bool {
    // Bound deadlock diagnostics, not a presumed process-start/finish duration.
    // File markers avoid uncancellable blocking FIFO reads during test teardown.
    tokio::time::timeout(Duration::from_secs(30), async {
        while !marker.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .is_ok()
}

// witness: FEA-MESH-EXECUTION-001/worker_loss_and_transfer @
//   shared_infrastructure/canonical_mixed_topology/durable; coverage: partial;
//   boundary: Cancellation is durable and corrupt metadata recovers as indeterminate.
#[tokio::test]
async fn cancellation_is_durable_and_corrupt_metadata_recovers_indeterminate() {
    let temp = tempfile::tempdir().unwrap();
    let config = test_config(&temp);
    let supervisor = LocalSupervisor::open(config.clone()).unwrap();
    let (record, _) = supervisor.submit(submission(b"LONG", None)).await.unwrap();
    let cancelled = supervisor.cancel(record.handle.id).await.unwrap();
    assert_eq!(cancelled.state, LocalJobState::Cancelled);

    let record_path = config
        .paths
        .jobs
        .join(record.handle.id.to_string())
        .join("record.json");
    std::fs::write(&record_path, b"{not-json").unwrap();
    let recovered = supervisor.show(record.handle.id).await.unwrap();
    assert_eq!(recovered.state, LocalJobState::Indeterminate);
    assert!(recovered
        .message
        .as_deref()
        .unwrap()
        .contains("metadata was corrupt"));
    assert_eq!(
        std::fs::metadata(&record_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert_eq!(
        std::fs::metadata(&config.paths.root)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    let mut expired = recovered;
    expired.submitted_unix_millis = 1;
    expired.updated_unix_millis = 1;
    expired.retain_until_unix_millis = 1;
    {
        let store = supervisor.store.lock().await;
        store.write_record(&mut expired).unwrap();
        assert_eq!(
            store
                .gc(expired.retain_until_unix_millis, |_| Ok(true))
                .unwrap(),
            vec![record.handle.id]
        );
    }
    assert!(!config
        .paths
        .jobs
        .join(record.handle.id.to_string())
        .exists());
}

#[test]
fn authentication_comparison_checks_length_and_content() {
    assert!(constant_time_eq(b"same", b"same"));
    assert!(!constant_time_eq(b"same", b"samf"));
    assert!(!constant_time_eq(b"same", b"same-longer"));
}

#[test]
fn token_reader_rejects_broad_permissions() {
    let temp = tempfile::tempdir().unwrap();
    let token = temp.path().join("token");
    std::fs::write(&token, "a".repeat(64)).unwrap();
    std::fs::set_permissions(&token, std::fs::Permissions::from_mode(0o644)).unwrap();
    let error = read_token(&token).unwrap_err();
    assert!(error.to_string().contains("mode-0600"));
}

#[tokio::test]
async fn exact_program_submission_round_trips_through_durable_storage() {
    let temp = tempfile::tempdir().unwrap();
    let config = test_config(&temp);
    let supervisor = LocalSupervisor::open(config.clone()).unwrap();
    let context = supervisor
        .execution_context(Some("program-key"))
        .await
        .unwrap();
    let store = supervisor.store.lock().await;
    let submission = original_program_submission(context);
    let (record, created) = store
        .create_program(&submission, 1, Default::default())
        .unwrap();
    assert!(created);
    let mut scheduler = supervisor.scheduler.lock().await;
    let request = scheduler
        .admit(record.handle.id, &submission.task)
        .unwrap()
        .into_iter()
        .find_map(|action| match action {
            runmat_execution_runner::DriverAction::Launch(request) => Some(request),
            _ => None,
        })
        .unwrap();
    let assignment = super::DurableProgramAttempt {
        schema_version: 1,
        request: request.clone(),
        config: config.execution.clone(),
        job_directory: store.job_dir(record.handle.id),
    };
    store.assign_program(record.handle.id, &assignment).unwrap();
    assert_eq!(
        store.program_assignment(record.handle.id).unwrap(),
        Some(assignment)
    );
    let (duplicate, created) = store
        .create_program(&submission, 2, Default::default())
        .unwrap();
    assert!(!created);
    assert_eq!(duplicate.handle, record.handle);
    let mut report = runmat_execution_runner::port::BackendReport::for_request(
        &request,
        runmat_execution_runner::AttemptReport::Failed {
            kind: runmat_execution_runner::AttemptFailureKind::Execution,
            message: "typed worker failure".into(),
        },
    );
    report.unsuccessful_resources = Some(Box::new(
        AttemptResourceAccounting::for_attempt(&request, 10, 0, 0, 0).unwrap(),
    ));
    let completed = super::ProgramBatchExecution {
        response: ProgramExecutionResponse::Failure {
            message: "typed worker failure".into(),
        },
        report,
        latest_progress: None,
    };
    super::program_store::write_program_completion(
        &store.job_dir(record.handle.id),
        completed.clone(),
    )
    .unwrap();
    assert_eq!(
        store.program_report(record.handle.id, &request).unwrap(),
        Some(completed.clone())
    );
    let mut substituted = completed.clone();
    substituted
        .report
        .unsuccessful_resources
        .as_mut()
        .unwrap()
        .resources
        .usage
        .cpu_core_millis += 1;
    assert!(super::program_store::write_program_completion(
        &store.job_dir(record.handle.id),
        substituted
    )
    .is_err());
    assert_eq!(
        store.program_report(record.handle.id, &request).unwrap(),
        Some(completed.clone())
    );
    let mut settled_hint = record.clone();
    settled_hint.state = LocalJobState::Failed;
    assert!(
        !scheduler.matches_settled_record(&settled_hint).unwrap(),
        "a forged terminal record must not skip a live attempt"
    );
    scheduler
        .command(runmat_execution_runner::DriverCommand::BackendReport(
            completed.report,
        ))
        .unwrap();
    assert!(scheduler.matches_settled_record(&settled_hint).unwrap());
    settled_hint.state = LocalJobState::Succeeded;
    assert!(!scheduler.matches_settled_record(&settled_hint).unwrap());
    let original = scheduler.history(record.handle.id).unwrap().unwrap();
    original.validate().unwrap();
    assert!(scheduler
        .reached_state(
            record.handle.id,
            runmat_runtime::execution::HistoricalJobState::Queued
        )
        .unwrap());
    assert!(
        !scheduler
            .reached_state(
                record.handle.id,
                runmat_runtime::execution::HistoricalJobState::Running
            )
            .unwrap(),
        "a failed attempt without Started must not manufacture historical running"
    );
    let mut preflight = original.attempts[0].clone();
    assert!(!preflight.certifies_not_started());
    preflight.state = runmat_execution::state::AttemptState::Rejected;
    preflight.terminal.as_mut().unwrap().disposition =
        runmat_execution_runner::task::AttemptDisposition::Failed {
            kind: runmat_execution_runner::task::AttemptFailureKind::Rejected,
        };
    assert!(
        !preflight.certifies_not_started(),
        "rejection alone cannot skip original output"
    );
    preflight.terminal.as_mut().unwrap().execution = Some(Box::new(
        runmat_execution_runner::AttemptExecutionObservation {
            attempt_id: preflight.request.id,
            worker_id: preflight.request.worker_id,
            wall_millis: 1,
            termination: runmat_execution_runner::AttemptExecutionTermination::NotStarted,
            local_ipc_sent_bytes: Some(0),
            local_ipc_received_bytes: Some(0),
        },
    ));
    assert!(preflight.certifies_not_started());
    preflight
        .terminal
        .as_mut()
        .unwrap()
        .execution
        .as_mut()
        .unwrap()
        .local_ipc_received_bytes = Some(1);
    assert!(
        !preflight.certifies_not_started(),
        "contradictory process transport is not a no-start proof"
    );
    let journal_before = std::fs::read(config.paths.root.join("scheduler.json")).unwrap();
    assert!(scheduler.tick_if_active().unwrap().is_empty());
    assert_eq!(
        std::fs::read(config.paths.root.join("scheduler.json")).unwrap(),
        journal_before
    );
    drop(scheduler);
    drop(store);
    assert_eq!(
        supervisor
            .observe_job_state(
                &record.handle,
                runmat_runtime::execution::HistoricalJobState::Queued
            )
            .await
            .unwrap(),
        (true, true)
    );
    assert_eq!(
        supervisor
            .observe_job_state(
                &record.handle,
                runmat_runtime::execution::HistoricalJobState::Running
            )
            .await
            .unwrap(),
        (false, true)
    );
    let mut foreign_history = record.handle.clone();
    foreign_history.run_id = runmat_execution::RunId::derive(&[b"foreign-history-run"]);
    assert!(supervisor
        .observe_job_state(
            &foreign_history,
            runmat_runtime::execution::HistoricalJobState::Queued
        )
        .await
        .is_err());
    let lookup = supervisor
        .raw_output_attempt(record.handle.clone(), u32::from(request.ordinal))
        .await
        .unwrap();
    assert_eq!(lookup.handle, record.handle);
    let observed = lookup.attempt.unwrap();
    assert_eq!(observed.attempt_id, request.id);
    assert_eq!(observed.ordinal, request.ordinal);
    assert!(observed.terminal.is_some());
    assert!(supervisor
        .raw_output_attempt(record.handle.clone(), 0)
        .await
        .is_err());
    let mut substituted = record.handle.clone();
    substituted.generation += 1;
    assert!(supervisor
        .raw_output_attempt(substituted, u32::from(request.ordinal))
        .await
        .is_err());
    assert_eq!(
        std::fs::read(config.paths.root.join("scheduler.json")).unwrap(),
        journal_before
    );
    drop(supervisor);
    let reopened = LocalSupervisor::open(config).unwrap();
    let scheduler = reopened.scheduler.lock().await;
    assert!(scheduler
        .reached_state(
            record.handle.id,
            runmat_runtime::execution::HistoricalJobState::Queued
        )
        .unwrap());
    assert!(!scheduler
        .reached_state(
            record.handle.id,
            runmat_runtime::execution::HistoricalJobState::Running
        )
        .unwrap());
    assert_eq!(
        scheduler.history(record.handle.id).unwrap().unwrap(),
        original
    );
}

#[test]
fn supervisor_open_requires_kernel_ownership_and_retains_one_lock_inode() {
    let temp = tempfile::tempdir().unwrap();
    let config = test_config(&temp);
    let first = LocalSupervisor::open(config.clone()).unwrap();
    // Contents, including a stale or reused PID, cannot transfer live authority.
    std::fs::write(&config.paths.lock, b"0\n").unwrap();
    assert!(LocalSupervisor::open(config.clone()).is_err());
    drop(first);
    assert!(config.paths.lock.exists());
    let second = LocalSupervisor::open(config.clone()).unwrap();
    assert!(LocalSupervisor::open(config.clone()).is_err());
    drop(second);
    assert!(LocalSupervisor::open(config).is_ok());
}

#[tokio::test]
async fn failed_detached_launch_retains_original_unknown_attempt_accounting() {
    let temp = tempfile::tempdir().unwrap();
    let config = test_config(&temp);
    std::fs::remove_file(&config.execution.executable).unwrap();
    let supervisor = LocalSupervisor::open(config.clone()).unwrap();
    let context = supervisor
        .execution_context(Some("program-key"))
        .await
        .unwrap();
    let submission = original_program_submission(context);
    let original_task = submission.task.clone();
    let (record, duplicate) = supervisor.submit_program(submission).await.unwrap();
    assert!(!duplicate);
    let attachment = supervisor.attach(record.handle.id, 0, 0).await.unwrap();
    assert!(attachment.record.state.is_terminal());
    let history = attachment.execution.unwrap();
    history.validate().unwrap();
    assert_eq!(history.task.submission, original_task);
    assert_eq!(history.attempts.len(), 1);
    assert!(history.attempts[0].terminal.is_none());
    let unresolved = history.attempts[0].unverified_retirement.as_ref().unwrap();
    assert!(unresolved.resources.is_none());
    assert!(unresolved.retired_at_driver_millis.is_none());
    assert!(history.resource_aggregate(1).is_err());
    drop(supervisor);
    let reopened = LocalSupervisor::open(config).unwrap();
    let mut restored = reopened
        .attach(record.handle.id, 0, 0)
        .await
        .unwrap()
        .execution
        .expect("original attempt history survives reopen");
    restored.validate().unwrap();
    assert!(restored.resource_aggregate(1).is_err());
    // This is the time of the new driver's observation, not a persisted
    // attempt field. Compare every original task/attempt/fence fact exactly.
    restored.observed_at_driver_millis = history.observed_at_driver_millis;
    assert_eq!(restored, history);
}

#[test]
fn legacy_program_workload_kind_is_checked_against_original_stored_request() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobStore::open(SupervisorPaths::new(temp.path().join("state")).unwrap()).unwrap();
    let submission = original_program_submission(super::DurableExecutionContext {
        scope_id: runmat_execution::ExecutionScopeId::derive(&[b"round-trip-scope"]),
        pool_id: runmat_execution::PoolId::derive(&[b"round-trip-pool"]),
    });
    let (mut record, created) = store
        .create_program(&submission, 1, Default::default())
        .unwrap();
    assert!(created);
    assert_eq!(
        store.record(record.handle.id).unwrap().workload_kind,
        LocalJobWorkloadKind::Program
    );
    let record_path = store.job_dir(record.handle.id).join("record.json");
    let mut legacy = serde_json::to_value(&record).unwrap();
    legacy.as_object_mut().unwrap().remove("workload_kind");
    std::fs::write(&record_path, serde_json::to_vec(&legacy).unwrap()).unwrap();
    assert_eq!(
        store.record(record.handle.id).unwrap().workload_kind,
        LocalJobWorkloadKind::Program,
        "legacy record kind is resolved from the exact stored request",
    );
    let mut mismatched = record.clone();
    mismatched.workload_kind = LocalJobWorkloadKind::Graph;
    store.write_record(&mut mismatched).unwrap();
    assert!(
        store.record(record.handle.id).is_err(),
        "record cannot relabel a persisted Program as Graph"
    );
    store.write_record(&mut record).unwrap();
    let recovered = store
        .program_submission(record.handle.id)
        .unwrap()
        .expect("expected an exact program submission");
    assert_eq!(recovered.callable, submission.callable);
    assert_eq!(recovered.artifact, submission.artifact);
    let (duplicate, created) = store
        .create_program(&submission, 2, Default::default())
        .unwrap();
    assert!(!created);
    assert_eq!(duplicate.handle, record.handle);
    // Portable program results are provider reports, never driver completions.
    assert_eq!(store.completion(record.handle.id).unwrap(), None);
}

#[tokio::test]
async fn persisted_graph_failure_keeps_its_typed_workload_identity() {
    verify_persisted_graph_failure_and_admission(false).await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Linux openat2 and a nodev /dev/shm filesystem"]
async fn retained_graph_uses_confined_preopened_shared_roots() {
    verify_persisted_graph_failure_and_admission(true).await;
}

async fn verify_persisted_graph_failure_and_admission(check_shared_roots: bool) {
    let temp = tempfile::tempdir().unwrap();
    let store = JobStore::open(SupervisorPaths::new(temp.path().join("state")).unwrap()).unwrap();
    // Positive stored-Graph control: compile a current dependency-free product
    // instead of relabeling historical executable/source-map bytes as current.
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let unit = session
        .compile_executable_unit(
            runmat_core::ExecutableSource::frozen(
                "supervisor-graph",
                "stored_graph.m",
                "stored_graph.m",
                "function y = stored_graph(); y = 1; end",
            ),
            None,
        )
        .await
        .unwrap();
    let envelope = unit.portable_envelope().unwrap();
    let bytes = envelope.canonical_bytes().unwrap();
    let envelope = runmat_execution::ExecutableUnitEnvelope::from_canonical_bytes(&bytes)
        .expect("current compiler-produced executable remains canonical");
    assert_eq!(
        envelope.manifest.interop,
        runmat_types::InteropManifest::empty(),
    );
    let identity = &envelope.manifest.identity;
    let recipe = ProgramBuildRecipe {
        schema_version: runmat_execution_artifact::PROGRAM_BUILD_RECIPE_SCHEMA_VERSION,
        program_revision: identity.program.clone(),
        entrypoint: identity.entrypoint.clone(),
        outputs: OutputContract {
            requested_outputs: 1,
            owned_work: None,
        },
        execution_mode: "interpreter".into(),
        target: runmat_execution_artifact::ProgramTarget::portable("portable-graph-test"),
        interop: envelope.manifest.interop.clone(),
        foreign_policy: None,
        accelerators: Vec::new(),
        features: Default::default(),
        compile_options: Default::default(),
        source_objects: Vec::new(),
        expected_artifact_id: None,
    };
    let artifact =
        ProgramArtifact::materialize(&recipe, ExecutableForm::ExecutableUnitV4, bytes).unwrap();
    let request = GraphExecutionRequest {
        invocation_controls: None,
        project_runtime_policy: None,
        schema_version: runmat_execution_artifact::GRAPH_EXECUTION_REQUEST_SCHEMA_V10,
        recipe,
        artifact,
        retained_units: Vec::new(),
        class_dependencies: Vec::new(),
        class_method_dependencies: Vec::new(),
        static_dependencies: Vec::new(),
        selected_bundle_archives: vec![None],
        selected_foreign_policies: Vec::new(),
        graph: PayloadGraph {
            roots: Vec::new(),
            nodes: Vec::new(),
        },
        roots: GraphInvocationRoots::Builtin {
            name: runmat_types::BuiltinId("sum".into()),
            arguments: Vec::new(),
        },
        context: ProgramInvocationContext::Direct,
        assignment: None,
        job_id: None,
        requested_outputs: 1,
    };
    let mut stale_graph = request.clone();
    stale_graph.schema_version = 8;
    assert!(
        stale_graph.validate().is_err(),
        "V8 lacks class dependency facts"
    );
    let mut missing_declaration = request.clone();
    missing_declaration
        .class_dependencies
        .push(runmat_execution::value::GraphClassDependency {
            caller: runmat_execution::value::GraphBoundOwner {
                unit: runmat_execution::value::GraphProgramUnitId(0),
                origin: runmat_execution::FunctionBindingOrigin::from_revision(
                    &request.recipe.program_revision,
                    runmat_types::ProgramFunctionId(0),
                )
                .expect("fixture origin"),
            },
            declaration_unit: runmat_execution::value::GraphProgramUnitId(1),
            declaration_digest: Digest::sha256(b"absent class product"),
        });
    assert!(
        missing_declaration.validate().is_err(),
        "a class edge cannot select an absent admitted unit"
    );
    let submission = GraphBatchSubmission {
        request,
        task: None,
        attached_task_hooks: None,
        idempotency_key: Some("graph-key".into()),
        retention_millis: MIN_RETENTION_MILLIS,
    };
    let mut canonical_digest_submission = submission.clone();
    canonical_digest_submission.idempotency_key = None;
    let mut digest_bytes = b"runmat-local-graph-batch-request-v1\0".to_vec();
    digest_bytes.extend(serde_json::to_vec(&canonical_digest_submission).unwrap());
    let expected_digest = Digest::sha256(digest_bytes);
    assert_eq!(submission.request_digest().unwrap(), expected_digest);
    let mut retained = submission.clone();
    retained.idempotency_key = Some("retained-graph-key".into());
    let mut original = original_program_submission(super::DurableExecutionContext {
        scope_id: runmat_execution::ExecutionScopeId::derive(&[b"retained-graph-scope"]),
        pool_id: runmat_execution::PoolId::derive(&[b"retained-graph-pool"]),
    })
    .task;
    original.request.executable = runmat_execution::TaskExecutableIdentity::ProgramArtifact(
        crate::graph_submission::primary_artifact(&retained.request),
    );
    original.request.callable.program = retained.request.scheduler_callable().unwrap();
    original.request.host = retained
        .request
        .execution_host_requirement(original.request.host.permitted_trust_tiers.clone())
        .unwrap();
    original.request.invocation_context = retained.request.context.clone();
    original.request.outputs = retained.request.recipe.outputs.clone();
    original.request.inputs.clear();
    original.request.environment = runmat_execution::EnvironmentSnapshot::default();
    original.request.console = None;
    original.request.resources.memory_bytes = 512 * 1024 * 1024;
    original.request.resources.max_wall_millis = 15_000;
    // The caller's original grant must authorize the actual native Graph
    // worker and the decoder selected by this request's current wire schema.
    original
        .request
        .resources
        .required_capabilities
        .insert(runmat_execution::resource::Capability::ProcessIsolation);
    if let Some(capability) =
        runmat_execution::value::GraphRequiredSchema::from_version(retained.request.schema_version)
            .expect("current Graph schema")
            .required_capability()
    {
        original
            .request
            .resources
            .required_capabilities
            .insert(capability);
    }
    retained.task = Some(original.clone());
    retained.validate().unwrap();
    verify_empty_attached_hook_inventory(retained.clone(), check_shared_roots).await;
    for original_submission in [&submission, &retained] {
        let mut self_placed = original_submission.clone();
        self_placed.request.job_id = Some(runmat_execution::JobId::derive(&[b"caller-job-claim"]));
        assert!(
            self_placed.validate().is_err(),
            "caller job identity cannot reach either durable Graph ingress"
        );
    }
    let inferred =
        crate::graph_submission::required_capabilities(retained.request.schema_version).unwrap();
    assert!(inferred.is_subset(&original.request.resources.required_capabilities));
    // V10 has no extra decoder requirement. Use a valid V11 request to
    // exercise capability refusal without changing the original V10 grant.
    let mut decoder_request = retained.request.clone();
    let schema = runmat_execution::value::GraphRequiredSchema::SelectedValuesV11;
    decoder_request.schema_version = schema.version();
    decoder_request.validate().unwrap();
    let mut decoder_task = original.clone();
    decoder_task.request.resources.required_capabilities.extend(
        crate::graph_submission::required_capabilities(decoder_request.schema_version).unwrap(),
    );
    crate::graph_submission::validate_original(&decoder_request, &decoder_task).unwrap();
    decoder_task
        .request
        .resources
        .required_capabilities
        .remove(&schema.required_capability().unwrap());
    assert!(crate::graph_submission::validate_original(&decoder_request, &decoder_task).is_err());
    let admitted = retained.request.clone().into_validated().unwrap();
    crate::graph_submission::validate_floor(&retained.request, &original, 1024).unwrap();
    crate::graph_submission::validate_scratch(&admitted, &original).unwrap();
    let mut attachment_budget = original.clone();
    attachment_budget.request.resources.scratch_bytes =
        crate::attempt_scratch::materialized_bytes(admitted.selected_bundles()).unwrap() + 4;
    assert!(crate::graph_submission::materialization_with_attachments(
        admitted.selected_bundles(),
        &attachment_budget,
        4,
    )
    .is_ok());
    assert!(crate::graph_submission::materialization_with_attachments(
        admitted.selected_bundles(),
        &attachment_budget,
        5,
    )
    .is_err());
    let mut tighter_time = original.clone();
    tighter_time.request.resources.max_wall_millis = 1;
    crate::graph_submission::validate_floor(&retained.request, &tighter_time, 1024).unwrap();
    assert_eq!(tighter_time.request.resources.max_wall_millis, 1);
    let mut inadequate = original.clone();
    inadequate.request.resources.memory_bytes = 1;
    assert!(crate::graph_submission::validate_floor(&retained.request, &inadequate, 1024).is_err());
    // A real Script product can enter only the private selected-host path.
    // Keep both prior callable routes above as controls for unchanged labels
    // and persisted digest bytes; no worker process is launched here.
    let script_unit = session
        .compile_executable_unit(
            runmat_core::ExecutableSource::frozen(
                "supervisor-script-graph",
                "workspace_job.m",
                "workspace_job.m",
                "created = 8; assert(~isempty(getCurrentJob())); assert(~isempty(getCurrentTask()));",
            ),
            None,
        )
        .await
        .unwrap();
    let script_envelope = script_unit.portable_envelope().unwrap();
    assert_eq!(
        script_envelope.manifest.identity.entrypoint_kind,
        runmat_execution::ExecutableEntrypointKind::Script
    );
    let (script_recipe, script_artifact) = ProgramArtifact::materialize_executable_unit(
        &script_envelope,
        OutputContract {
            requested_outputs: 0,
            owned_work: None,
        },
        runmat_execution_artifact::ProgramTarget::portable("script-workspace-contract"),
    )
    .unwrap();
    let mut script = retained.clone();
    script.idempotency_key = Some("retained-script-key".into());
    script.request.schema_version = runmat_execution::value::GRAPH_REQUEST_SCHEMA_V15;
    script.request.recipe = script_recipe;
    script.request.artifact = script_artifact;
    script.request.requested_outputs = 0;
    script.request.graph = PayloadGraph {
        roots: vec![runmat_execution::value::GraphNodeRef(0)],
        nodes: vec![runmat_execution::value::GraphNode::Struct { fields: vec![] }],
    };
    script.request.roots = GraphInvocationRoots::ScriptWorkspace {
        workspace: runmat_execution::value::GraphNodeRef(0),
    };
    let script_target = script.request.validate_v15_script_target().unwrap();
    let script_task = script.task.as_mut().unwrap();
    script_task.request.executable = runmat_execution::TaskExecutableIdentity::ProgramArtifact(
        crate::graph_submission::primary_artifact(&script.request),
    );
    script_task.request.callable.program = script_target.scheduler_label();
    script_task.request.host = script
        .request
        .execution_host_requirement(script_task.request.host.permitted_trust_tiers.clone())
        .unwrap();
    script_task.request.outputs = script.request.recipe.outputs.clone();
    script_task
        .request
        .resources
        .required_capabilities
        .insert(runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
    assert!(script.validate().is_err());
    assert!(crate::graph_submission::validate_original(
        &script.request,
        script.task.as_ref().unwrap()
    )
    .is_err());
    script.validate_retained().unwrap();
    let mut no_task = script.clone();
    no_task.task = None;
    assert!(no_task.validate().is_err());
    assert!(no_task.validate_retained().is_err());
    // Ordinary profiles admit Script workers; this host explicitly lacks
    // the V15 Script capability and must refuse before publication.
    let mut denied_config = test_config(&temp);
    denied_config
        .execution
        .worker_capabilities
        .remove(&runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
    let mut host = denied_config.execution.clone();
    let denied_supervisor = LocalSupervisor::open(denied_config).unwrap();
    let jobs_before = store.job_ids().unwrap();
    assert!(denied_supervisor
        .submit_selected_script_graph(
            script.clone(),
            runmat_runtime::analysis::fea_run_admission::current_local_fea_organization_hint(),
        )
        .await
        .is_err());
    assert_eq!(
        store.job_ids().unwrap(),
        jobs_before,
        "missing host capability must refuse before durable publication"
    );
    drop(denied_supervisor);
    assert!(script
        .clone()
        .into_selected_script_validated(&host)
        .is_err());
    host.worker_capabilities
        .insert(runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
    let mut wrong_label = script.clone();
    wrong_label.task.as_mut().unwrap().request.callable.program =
        retained.request.scheduler_callable().unwrap();
    assert!(wrong_label.into_selected_script_validated(&host).is_err());
    let mut wrong_cap = script.clone();
    wrong_cap
        .task
        .as_mut()
        .unwrap()
        .request
        .resources
        .required_capabilities
        .remove(&runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
    assert!(wrong_cap.into_selected_script_validated(&host).is_err());
    assert!(retained
        .clone()
        .into_selected_script_validated(&host)
        .is_err());
    let script_digest = script.request_digest().unwrap();
    let validated_script = script
        .clone()
        .into_selected_script_validated(&host)
        .unwrap();
    let prepared_script =
        JobStore::prepare_graph_record(validated_script, Default::default()).unwrap();
    let (script_record, created, script_snapshot) = store
        .create_prepared_graph(prepared_script, None, 1)
        .unwrap();
    assert!(created);
    assert_eq!(
        script_record.request_digest,
        super::store::bind_organization(script_digest, Default::default())
    );
    drop(script_snapshot);
    let reopened_store =
        JobStore::open(SupervisorPaths::new(temp.path().join("state")).unwrap()).unwrap();
    let reopened_script = reopened_store
        .validated_request(script_record.handle.id)
        .unwrap();
    let super::store::PersistedWorkload::Graph {
        submission: reopened,
    } = &reopened_script.workload
    else {
        panic!("Script graph lost its workload");
    };
    assert_eq!(reopened.as_ref(), &script);
    assert!(
        reopened.validate().is_err(),
        "replay validation grants no public ingress"
    );
    reopened.validate_retained().unwrap();
    script_worker::retained_script_lease_and_child_roundtrip(script.clone()).await;
    let (retained_record, _) = store.create_graph(retained, 1).unwrap();
    let restored = store
        .retained_submission(retained_record.handle.id)
        .unwrap()
        .unwrap();
    assert_eq!(
        restored.task(),
        &original,
        "durable round trip preserves the entire caller submission"
    );
    {
        let staged_store =
            JobStore::open(SupervisorPaths::new(temp.path().join("prepared-state")).unwrap())
                .unwrap();
        let prepared = JobStore::prepare_graph_record(
            submission.clone().into_validated().unwrap(),
            Default::default(),
        )
        .unwrap();
        assert!(
            staged_store.job_ids().unwrap().is_empty(),
            "encoding created a durable job"
        );
        let (staged, created, owner) = staged_store
            .create_prepared_graph(prepared, None, 1)
            .unwrap();
        assert!(created);
        assert_eq!(staged.request_digest, expected_digest);
        let wire =
            std::fs::read(staged_store.job_dir(staged.handle.id).join("request.json")).unwrap();
        let decoded: super::store::PersistedRequest = serde_json::from_slice(&wire).unwrap();
        assert_eq!(
            wire,
            serde_json::to_vec(&decoded).unwrap(),
            "staged encoding changed the original durable JSON shape"
        );
        drop(owner);
        assert!(staged_store.prepared_request(staged.handle.id).is_none());
        assert_eq!(staged_store.record(staged.handle.id).unwrap(), staged);
        let duplicate = JobStore::prepare_graph_record(
            submission.clone().into_validated().unwrap(),
            Default::default(),
        )
        .unwrap();
        let (same, created, _) = staged_store
            .create_prepared_graph(duplicate, Some(staged.clone()), 2)
            .unwrap();
        assert!(!created);
        assert_eq!(same.handle, staged.handle);
        let mut changed = submission.clone();
        changed.retention_millis += 1;
        let changed =
            JobStore::prepare_graph_record(changed.into_validated().unwrap(), Default::default())
                .unwrap();
        assert!(staged_store
            .create_prepared_graph(changed, Some(staged), 2)
            .is_err());
        assert_eq!(staged_store.job_ids().unwrap().len(), 1);
    }
    let (record, created) = store.create_graph(submission, 1).unwrap();
    assert!(created);
    assert_eq!(
        store.record(record.handle.id).unwrap().workload_kind,
        LocalJobWorkloadKind::Graph
    );
    let request_path = store.job_dir(record.handle.id).join("request.json");
    let original_request = std::fs::read(&request_path).unwrap();
    {
        let snapshot = JobStore::read_request_snapshot(
            store.job_dir(record.handle.id),
            record.handle.id,
            None,
        )
        .unwrap();
        let _request = store.install_request(snapshot);
        let first = store.validated_request(record.handle.id).unwrap();
        let second = store.validated_request(record.handle.id).unwrap();
        assert!(
            std::sync::Arc::ptr_eq(&first, &second),
            "one locked operation must reuse its validated request owner"
        );
        assert_eq!(
            store.record(record.handle.id).unwrap().workload_kind,
            LocalJobWorkloadKind::Graph
        );
    }
    assert!(
        store.prepared_request(record.handle.id).is_none(),
        "request ownership must not leak across operations"
    );
    let first = store.validated_request(record.handle.id).unwrap();
    let second = store.validated_request(record.handle.id).unwrap();
    assert!(
        std::sync::Arc::ptr_eq(&first, &second),
        "identical persisted bytes can reuse the checked Graph value"
    );
    let mut changed_request: serde_json::Value = serde_json::from_slice(&original_request).unwrap();
    let retention = &mut changed_request["workload"]["submission"]["retention_millis"];
    *retention = serde_json::Value::from(retention.as_u64().unwrap() + 1);
    let changed_bytes = serde_json::to_vec(&changed_request).unwrap();
    assert_eq!(
        changed_bytes.len(),
        original_request.len(),
        "test a same-size rewrite"
    );
    std::fs::write(&request_path, changed_bytes).unwrap();
    assert!(
        store.record(record.handle.id).is_err(),
        "the stored digest field cannot authenticate changed Graph request content",
    );
    std::fs::write(&request_path, &original_request).unwrap();

    let failure = ProgramRuntimeFailure {
        message: "selected graph failed".into(),
        identifier: Some("RunMat:GraphTest".into()),
        span: None,
        builtin: None,
        task_id: None,
        call_frames: Vec::new(),
        call_frames_elided: 0,
        call_stack: Vec::new(),
        phase: None,
    };
    let completion = DriverCompletion {
        schema_version: 4,
        success: false,
        exit_code: None,
        message: Some(failure.message.clone()),
        response: Some(ProgramExecutionResponse::RuntimeFailure { failure }),
    };
    write_completion(&store.job_dir(record.handle.id), &completion).unwrap();
    assert_eq!(
        store.completion(record.handle.id).unwrap(),
        Some(completion)
    );

    // Exercise the post-completion wait/attach phase, not only submission.
    // A saturated bulk preparation slot must suspend this exact request read
    // without blocking the event loop's independently admitted Ping path.
    {
        let config = test_config(&temp);
        let config = LocalSupervisorConfig::new(
            config.execution,
            SupervisorPaths::new(temp.path().join("completed-graph-state")).unwrap(),
        )
        .unwrap();
        let supervisor = LocalSupervisor::open(config).unwrap();
        let persisted: super::store::PersistedRequest =
            serde_json::from_slice(&original_request).unwrap();
        let super::store::PersistedWorkload::Graph { submission } = persisted.workload else {
            unreachable!();
        };
        let (completed, _) = supervisor
            .store
            .lock()
            .await
            .create_graph(*submission, 1)
            .unwrap();
        write_completion(
            &supervisor.store.lock().await.job_dir(completed.handle.id),
            &store.completion(record.handle.id).unwrap().unwrap(),
        )
        .unwrap();
        let preparation = supervisor.preparation.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let blocking = tokio::spawn(async move {
            preparation
                .run(move || {
                    let _ = started_tx.send(());
                    release_rx.recv().unwrap();
                    Ok(())
                })
                .await
        });
        started_rx.await.unwrap();
        let attachment = supervisor.attach(completed.handle.id, 0, 0);
        futures::pin_mut!(attachment);
        assert!(futures::poll!(&mut attachment).is_pending());
        let ping = tokio::time::timeout(
            Duration::from_secs(5),
            supervisor.command(super::protocol::SupervisorCommand::Ping, Default::default()),
        )
        .await;
        release_tx.send(()).unwrap();
        blocking.await.unwrap().unwrap();
        assert!(
            ping.unwrap().is_ok(),
            "reconciliation preparation blocked Ping"
        );
        let attachment = attachment.await.unwrap();
        assert_eq!(attachment.record.state, LocalJobState::Failed);
        assert!(matches!(
            attachment.response,
            Some(ProgramExecutionResponse::RuntimeFailure { .. })
        ));
    }

    let record_path = store.job_dir(record.handle.id).join("record.json");
    let mut legacy = serde_json::to_value(&record).unwrap();
    legacy.as_object_mut().unwrap().remove("workload_kind");
    std::fs::write(&record_path, serde_json::to_vec(&legacy).unwrap()).unwrap();
    assert_eq!(
        store.record(record.handle.id).unwrap().workload_kind,
        LocalJobWorkloadKind::Graph,
        "legacy metadata resolves from the persisted Graph request, not the failure response",
    );
    let mut mislabeled = record.clone();
    mislabeled.workload_kind = LocalJobWorkloadKind::Program;
    store.write_record(&mut mislabeled).unwrap();
    assert!(
        store.record(record.handle.id).is_err(),
        "Graph failure cannot be relabeled as a Direct program response",
    );
}

/// Use the scheduler, retained parent stager, and verified worker open from
/// the existing compiled Graph fixture. No extra worker process is required.
async fn verify_empty_attached_hook_inventory(
    mut submission: GraphBatchSubmission,
    check_shared_roots: bool,
) {
    use runmat_execution_runner::DriverAction;
    use runmat_runtime::context::{RuntimeContext, WorkerTaskHook};
    use std::rc::Rc;

    let temp = tempfile::tempdir().unwrap();
    let mut config = test_config(&temp);
    config.execution.local_memory_capacity_bytes = Some(config.execution.worker_memory_bytes);
    config.execution.local_cpu_capacity_millicores = Some(config.execution.worker_cpu_millicores);
    let supervisor = LocalSupervisor::open(config.clone()).unwrap();
    let context = supervisor
        .execution_context(Some("retained-graph-key"))
        .await
        .unwrap();
    let task = submission.task.as_mut().unwrap();
    task.request.scope_id = context.scope_id;
    task.request.pool_id = context.pool_id;
    #[cfg(target_os = "linux")]
    let shared = check_shared_roots.then(ConfinedRootsFixture::new);
    #[cfg(target_os = "linux")]
    let profile = shared.as_ref().map(|fixture| {
        supervisor
            .capture_shared_root_profile(fixture.configured())
            .unwrap()
    });
    let store = supervisor.store.lock().await;
    #[cfg(target_os = "linux")]
    let (record, _) = if let Some(profile) = &profile {
        let fixture = shared.as_ref().unwrap();
        assert!(profile
            .select(&[runmat_execution::Digest::sha256(b"unapproved")])
            .is_err());
        let original = profile.select(&fixture.identifiers).unwrap();
        let prepared = JobStore::prepare_graph_record_with_shared_roots(
            submission.clone().into_validated().unwrap(),
            Default::default(),
            Some(original),
        )
        .unwrap();
        let (record, created, snapshot) = store.create_prepared_graph(prepared, None, 1).unwrap();
        drop(snapshot);
        (record, created)
    } else {
        store.create_graph(submission.clone(), 1).unwrap()
    };
    #[cfg(not(target_os = "linux"))]
    let (record, _) = store.create_graph(submission.clone(), 1).unwrap();
    let job = record.handle.id;
    let persisted = store.validated_request(job).unwrap();
    let super::store::PersistedWorkload::Graph { submission } = &persisted.workload else {
        panic!("the persisted job must name the retained Graph");
    };
    let task = submission.task.as_ref().unwrap();
    let mut scheduler = supervisor.scheduler.lock().await;
    scheduler.tick().unwrap();
    let assigned = scheduler
        .admit(job, task)
        .unwrap()
        .into_iter()
        .find_map(|action| match action {
            DriverAction::Launch(assignment) => Some(assignment),
            _ => None,
        })
        .expect("the retained Graph was assigned a local attempt");
    let directory = store.job_dir(job);
    #[cfg(target_os = "linux")]
    if check_shared_roots {
        let refusal = super::driver_files::load_driver_invocation(&directory, None)
            .err()
            .unwrap();
        assert!(refusal
            .to_string()
            .contains("selected shared directories require the original detached bootstrap",));
    }
    store
        .assign_program(
            job,
            &super::DurableProgramAttempt {
                schema_version: 1,
                request: assigned.clone(),
                config: config.execution.clone(),
                job_directory: directory.clone(),
            },
        )
        .unwrap();
    let lease = super::DurableAttemptLease::acquire_for_job(&directory, &assigned, job)
        .unwrap()
        .with_original_graph_hook_capture(submission.attached_task_hooks.as_ref())
        .unwrap();
    lease.validate_graph_hook_capture(None).unwrap();
    drop(scheduler);
    drop(store);

    let artifacts =
        crate::local_store::ArtifactStore::new(config.paths.root.join("artifacts")).unwrap();
    let objects = crate::FilesystemObjectStore::open(
        config.paths.root.join("objects"),
        config.execution.max_object_bytes,
    )
    .unwrap();
    let provider = crate::process_provider::NativeProcessProvider {
        config: &config.execution,
        artifacts: &artifacts,
        objects: &objects,
    };
    #[cfg(target_os = "linux")]
    if let Some(profile) = &profile {
        let transfer = profile.authorize_worker_transfer(&lease).await.unwrap();
        assert!(profile.authorize_worker_transfer(&lease).await.is_err());
        let (selected, _) = crate::driver::process::graph::prepare_graph(
            &provider,
            &assigned,
            task,
            submission.request.clone(),
            job,
            crate::driver::process::graph::GraphAttemptGrants {
                shared_roots: Some(&transfer),
                ..Default::default()
            },
        )
        .unwrap();
        let crate::protocol::WorkerLaunchRequest::StagedGraph(selected_graph) = &selected else {
            panic!("expected selected staged Graph");
        };
        let mut omitted = selected_graph.staged_graph_v10.clone();
        omitted.shared_root_ticket = None;
        assert!(crate::worker::open_staged_graph_in_store(omitted, &artifacts).is_err());
        verify_selected_shared_roots_child(&artifacts, &selected, transfer).await;
    }
    let (launch, _) = crate::driver::process::graph::prepare(
        &provider,
        &assigned,
        task,
        submission.request.clone(),
        job,
        None,
        None,
    )
    .unwrap();
    let crate::protocol::WorkerLaunchRequest::StagedGraph(launch) = launch else {
        panic!("the retained job must use a verified staged worker launch");
    };
    let reference = launch.staged_graph_v10;
    let opened = crate::worker::open_staged_graph_in_store(reference.clone(), &artifacts).unwrap();
    let inventory = opened
        .empty_attachment_inventory
        .expect("verified durable empty inventory");
    let assigned = opened
        .program
        .request
        .assignment
        .expect("worker placement is installed");
    let runtime = RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ));
    let _assignment = runtime.enter_execution_assignment(Some(assigned.clone()));
    let _job = runtime.enter_execution_job(Some(job));
    #[cfg(target_os = "linux")]
    if let Some((fixture, profile)) = shared.as_ref().zip(profile.as_ref()) {
        verify_confined_shared_reads(
            fixture,
            &supervisor,
            profile,
            ConfinedReadAttempt {
                directory: &directory,
                lease: &lease,
                runtime: &runtime,
                job: &_job,
                assignment: &assigned,
            },
        )
        .await;
    }
    #[cfg(not(target_os = "linux"))]
    let _ = check_shared_roots;
    assert!(runtime
        .resolve_certified_attached_task_hook(WorkerTaskHook::Startup)
        .is_err());
    {
        let _inventory = runtime.enter_worker_attachments(Some(inventory));
        for hook in [WorkerTaskHook::Startup, WorkerTaskHook::Finish] {
            assert!(runtime
                .resolve_certified_attached_task_hook(hook)
                .unwrap()
                .is_none());
        }
        assert!(
            runmat_runtime::parallel::current::attached_files(&runtime, None).is_err(),
            "a root-free decision must never grant data access"
        );
        {
            let _foreign = runtime
                .enter_execution_job(Some(runmat_execution::JobId::derive(&[b"foreign-job"])));
            assert!(runtime
                .resolve_certified_attached_task_hook(WorkerTaskHook::Finish)
                .is_err());
        }
        let mut successor = assigned;
        successor.attempt_id = runmat_execution::identity::AttemptId::derive(&[b"other-attempt"]);
        let _foreign = runtime.enter_execution_assignment(Some(successor));
        assert!(runtime
            .resolve_certified_attached_task_hook(WorkerTaskHook::Finish)
            .is_err());
    }
    assert!(runtime
        .resolve_certified_attached_task_hook(WorkerTaskHook::Finish)
        .is_err());

    // Older or ordinary staged Graph bytes also omit attached_task_hooks, but
    // the authenticated payload has no durable job and cannot prove absence.
    let ordinary = artifacts
        .put_streamed_graph(
            &crate::protocol::BorrowedStoredGraph {
                request: &submission.request,
                attached_task_hooks: None,
                #[cfg(target_os = "linux")]
                shared_root_transfer: None,
            },
            runmat_execution::resource::MAX_GRAPH_PROGRAM_WIRE_BYTES,
        )
        .unwrap();
    let mut ordinary_ref = reference;
    ordinary_ref.artifact_id = ordinary.id;
    ordinary_ref.stored_digest = ordinary.digest;
    ordinary_ref.stored_length = ordinary.length;
    let ordinary = crate::worker::open_staged_graph_in_store(ordinary_ref, &artifacts).unwrap();
    assert!(ordinary.empty_attachment_inventory.is_none());
}

#[cfg(target_os = "linux")]
struct ConfinedRootsFixture {
    scratch: tempfile::TempDir,
    first: std::path::PathBuf,
    second: std::path::PathBuf,
    identifiers: [runmat_execution::Digest; 2],
}

#[cfg(target_os = "linux")]
const SHARED_ROOT_FIXTURE_CHILD_ENV: &str = "RUNMAT_TEST_SELECTED_SHARED_ROOT_CHILD";

#[cfg(target_os = "linux")]
#[tokio::test]
async fn selected_shared_roots_graph_child() {
    if std::env::var_os(SHARED_ROOT_FIXTURE_CHILD_ENV).is_none() {
        return;
    }
    crate::worker::run_worker_stdio().await.unwrap();
}

#[cfg(target_os = "linux")]
async fn verify_selected_shared_roots_child(
    artifacts: &crate::local_store::ArtifactStore,
    launch: &crate::protocol::WorkerLaunchRequest,
    transfer: super::AuthorizedSharedRootTransfer<'_>,
) {
    use runmat_process_host::{
        ipc::{
            private_control::PrivateControlListener, read_payload, write_payload, FrameLimits,
            IpcByteCounter, MeteredIo,
        },
        HostCommand, StdioPolicy,
    };
    use std::time::Duration;

    let listener = PrivateControlListener::bind().unwrap();
    let mut command = HostCommand::new(std::env::current_exe().unwrap());
    command.arguments = vec![
        "--exact".into(),
        "supervisor::tests::selected_shared_roots_graph_child".into(),
        "--nocapture".into(),
    ];
    command
        .environment
        .insert(SHARED_ROOT_FIXTURE_CHILD_ENV.into(), "1".into());
    command.environment.insert(
        crate::driver::NATIVE_ARTIFACT_STORE_ROOT_ENV.into(),
        artifacts.root().to_str().unwrap().into(),
    );
    command.stdio = StdioPolicy::PrivateControl(listener.endpoint().clone());
    let mut child = command.spawn().await.unwrap();
    let pid = child.id().unwrap();
    let limits = FrameLimits {
        max_message_bytes: crate::worker::WORKER_MAX_MESSAGE_BYTES,
    };
    let completion = tokio::time::timeout(Duration::from_secs(15), async {
        let control = listener.accept().await.unwrap();
        control.check_exact_linux_child(pid).unwrap();
        let mut reader = control.reader;
        let mut writer = MeteredIo::new(control.writer, IpcByteCounter::default());
        write_payload(&mut writer, &serde_json::to_vec(launch).unwrap(), limits)
            .await
            .unwrap();
        transfer.send(&mut writer, pid).await.unwrap();
        let payload = read_payload(&mut reader, limits).await.unwrap();
        let message: crate::protocol::WorkerProcessMessage =
            serde_json::from_slice(&payload).unwrap();
        let crate::protocol::WorkerProcessMessage::InfrastructureFailure { message } = message
        else {
            panic!("descriptor delivery alone must not admit a Graph without attempt scratch");
        };
        assert!(
            message.contains("selected Graph attempt scratch is absent"),
            "{message}"
        );
        child.wait_and_retire_tree().await.unwrap()
    })
    .await;
    let exit = match completion {
        Ok(exit) => exit,
        Err(error) => {
            child.terminate_tree().await.unwrap();
            panic!("selected Graph bootstrap did not settle: {error}");
        }
    };
    assert!(exit.success);
}

#[cfg(target_os = "linux")]
impl ConfinedRootsFixture {
    fn new() -> Self {
        use std::{fs, os::unix::fs::symlink};
        let scratch = tempfile::tempdir_in("/dev/shm").unwrap();
        let first = scratch.path().join("first");
        let second = scratch.path().join("second");
        fs::create_dir(&first).unwrap();
        fs::create_dir_all(second.join("data")).unwrap();
        fs::write(first.join("taskStartup.m"), b"x = 1;").unwrap();
        fs::write(second.join("taskStartup.m"), b"x = 2;").unwrap();
        fs::write(second.join("data/payload"), b"payload").unwrap();
        symlink(second.join("data"), first.join("data")).unwrap();
        symlink(second.join("missing"), first.join("dangling")).unwrap();
        let identifiers = [
            runmat_execution::Digest::sha256(b"profile:root-a:1"),
            runmat_execution::Digest::sha256(b"profile:root-b:1"),
        ];
        Self {
            scratch,
            first,
            second,
            identifiers,
        }
    }

    fn configured(&self) -> Vec<(runmat_execution::Digest, std::fs::File)> {
        vec![
            (
                self.identifiers[0],
                std::fs::File::open(&self.first).unwrap(),
            ),
            (
                self.identifiers[1],
                std::fs::File::open(&self.second).unwrap(),
            ),
        ]
    }
}

/// The durable attempt a confined shared-root profile is adopted for: its directory, lease,
/// runtime, job and worker assignment.
#[cfg(target_os = "linux")]
struct ConfinedReadAttempt<'a> {
    directory: &'a std::path::Path,
    lease: &'a super::DurableAttemptLease,
    runtime: &'a runmat_runtime::context::RuntimeContext,
    job: &'a runmat_runtime::context::ProgramExecutionJobGuard,
    assignment: &'a runmat_execution::ProgramExecutionAssignment,
}

/// Exercise profile issuance, exact durable readback and actual Linux opens.
#[cfg(target_os = "linux")]
async fn verify_confined_shared_reads(
    fixture: &ConfinedRootsFixture,
    supervisor: &LocalSupervisor,
    profile: &super::SelectedSharedRootProfile<'_>,
    attempt: ConfinedReadAttempt<'_>,
) {
    let ConfinedReadAttempt {
        directory,
        lease,
        runtime,
        job,
        assignment,
    } = attempt;
    use std::{fs, io::Read};
    let different_issuer = supervisor
        .capture_shared_root_profile(fixture.configured())
        .unwrap();
    assert!(different_issuer.adopt(lease, runtime, job).await.is_err());
    let request = directory.join("request.json");
    let original = fs::read(&request).unwrap();
    assert!(!String::from_utf8_lossy(&original).contains(fixture.first.to_str().unwrap()));
    let mut altered: serde_json::Value = serde_json::from_slice(&original).unwrap();
    altered["graph_shared_roots"]["ordered_grants"]
        .as_array_mut()
        .unwrap()
        .reverse();
    fs::write(&request, serde_json::to_vec(&altered).unwrap()).unwrap();
    assert!(profile.adopt(lease, runtime, job).await.is_err());

    // A new self-consistent digest cannot amend the independently retained
    // job record, even when the configured issuer and both grants are real.
    let mut altered: super::store::PersistedRequest = serde_json::from_value(altered).unwrap();
    let super::store::PersistedWorkload::Graph { submission } = &altered.workload else {
        panic!("expected the original retained Graph");
    };
    altered.request_digest = altered
        .bind_content_digest(submission.request_digest().unwrap())
        .unwrap();
    fs::write(&request, serde_json::to_vec(&altered).unwrap()).unwrap();
    assert!(profile.adopt(lease, runtime, job).await.is_err());
    fs::write(&request, original).unwrap();
    {
        let foreign = runmat_execution::ProgramExecutionAssignment {
            worker_id: runmat_execution::identity::WorkerId::derive(&[
                b"foreign-shared-root-worker",
            ]),
            ..assignment.clone()
        };
        let _foreign = runtime.enter_execution_assignment(Some(foreign));
        assert!(profile.adopt(lease, runtime, job).await.is_err());
    }
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let _active = runtime.scoped_cancellation_token(cancellation.token());
    let selected = profile.adopt(lease, runtime, job).await.unwrap();
    let roots = selected.roots();
    assert!(roots.open("missing").unwrap().is_none());
    assert!(roots.open("dangling").is_err());
    assert!(
        roots.open("data/payload").is_err(),
        "a symlink denial must not reach the next root",
    );
    assert!(roots.open("../second/taskStartup.m").is_err());
    let mut code = [0; 6];
    roots
        .open("taskStartup.m")
        .unwrap()
        .unwrap()
        .read_exact(&mut code)
        .unwrap();
    assert_eq!(&code, b"x = 1;");

    // Replacing the original directory name must neither retarget its grant
    // nor let the first tier search the replacement. Reads stay descriptor
    // relative while the original live directory is renamed.
    fs::remove_file(fixture.first.join("data")).unwrap();
    fs::rename(&fixture.first, fixture.scratch.path().join("moved")).unwrap();
    fs::create_dir(&fixture.first).unwrap();
    fs::write(fixture.first.join("taskStartup.m"), b"x = 3;").unwrap();
    roots
        .open("taskStartup.m")
        .unwrap()
        .unwrap()
        .read_exact(&mut code)
        .unwrap();
    assert_eq!(&code, b"x = 1;");
    let mut data = roots.open("data/payload").unwrap().unwrap();
    assert_eq!(data.root_identity(), fixture.identifiers[1]);
    let mut buffer = [0; 16];
    assert_eq!(data.read(&mut buffer).unwrap(), 7);
    assert_eq!(&buffer[..7], b"payload");
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(data.read_exact(&mut buffer).is_err());
    assert!(roots.open("missing").is_err());
}

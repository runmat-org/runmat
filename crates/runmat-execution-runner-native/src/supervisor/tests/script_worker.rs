//! Extend the compiler-produced retained Graph fixture through real owners.
//! This runs the worker executor in-process; it does not prove process launch.
use super::*;
use runmat_execution::value::{GraphField, GraphNode, GraphNodeRef, InlineValue, ValuePayload};
use runmat_execution_runner::DriverAction;

fn changed_inputs(request: &mut GraphExecutionRequest) {
    request.graph.nodes = vec![
        GraphNode::Struct {
            fields: vec![GraphField {
                name: "snapshot".into(),
                value: GraphNodeRef(1),
            }],
        },
        GraphNode::Leaf {
            value: ValuePayload::Inline(Box::new(InlineValue::F64Bits(7f64.to_bits()))),
        },
    ];
}

pub(super) async fn retained_script_lease_and_child_roundtrip(
    mut submission: GraphBatchSubmission,
) {
    let temp = tempfile::tempdir().unwrap();
    let mut config = test_config(&temp);
    config
        .execution
        .worker_capabilities
        .insert(runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
    config.execution.worker_memory_bytes = 128 * 1024 * 1024;
    config.execution.local_memory_capacity_bytes = Some(128 * 1024 * 1024);
    config.execution.worker_cpu_millicores = 1000;
    config.execution.local_cpu_capacity_millicores = Some(1000);
    let supervisor = LocalSupervisor::open(config.clone()).unwrap();
    let context = supervisor
        .execution_context(Some("script-worker-authority"))
        .await
        .unwrap();
    let task = submission.task.as_mut().unwrap();
    task.request.scope_id = context.scope_id;
    task.request.pool_id = context.pool_id;
    task.request.resources.memory_bytes = 32 * 1024 * 1024;
    let original = submission.task.as_ref().unwrap();
    let store = supervisor.store.lock().await;
    let prepared = JobStore::prepare_graph_record(
        submission
            .clone()
            .into_selected_script_validated(&config.execution)
            .unwrap(),
        Default::default(),
    )
    .unwrap();
    let (record, created, snapshot) = store.create_prepared_graph(prepared, None, 1).unwrap();
    assert!(created);
    let mut scheduler = supervisor.scheduler.lock().await;
    scheduler.tick().unwrap();
    let assigned = scheduler
        .admit(record.handle.id, original)
        .unwrap()
        .into_iter()
        .find_map(|action| {
            if let DriverAction::Launch(request) = action {
                Some(request)
            } else {
                None
            }
        })
        .expect("real scheduler must assign the selected Script task");
    let attempt = super::super::DurableProgramAttempt {
        schema_version: 1,
        request: assigned.clone(),
        config: config.execution.clone(),
        job_directory: store.job_dir(record.handle.id),
    };
    store.assign_program(record.handle.id, &attempt).unwrap();
    drop(scheduler);
    drop(snapshot);
    drop(store);
    let lease = super::super::DurableAttemptLease::acquire_for_job(
        &attempt.job_directory,
        &assigned,
        record.handle.id,
    )
    .unwrap();
    super::super::driver_files::write_driver_marker(
        &attempt.job_directory,
        std::process::id(),
        Some(assigned.id),
    )
    .unwrap();
    let grant = lease.script_worker_grant(&attempt, &submission).unwrap();
    let mut changed_batch = submission.clone();
    changed_inputs(&mut changed_batch.request);
    changed_batch.validate_retained().unwrap();
    assert!(
        lease.script_worker_grant(&attempt, &changed_batch).is_err(),
        "changed named inputs cannot reuse the persisted batch seal"
    );
    assert!(grant
        .validate(&attempt.config, &assigned, &changed_batch.request)
        .is_err());
    // Even a replacement file with its own internally valid content digest
    // cannot change the full batch admitted by this already-issued seal.
    let request_path = attempt.job_directory.join("request.json");
    let original_bytes = std::fs::read(&request_path).unwrap();
    let mut replaced: super::super::store::PersistedRequest =
        serde_json::from_slice(&original_bytes).unwrap();
    replaced.workload = super::super::store::PersistedWorkload::Graph {
        submission: Box::new(changed_batch.clone()),
    };
    replaced.request_digest = super::super::store::bind_organization(
        changed_batch.request_digest().unwrap(),
        replaced.local_fea_organization,
    );
    super::super::filesystem::atomic_json(&request_path, &replaced).unwrap();
    assert!(grant
        .validate(&attempt.config, &assigned, &submission.request)
        .is_err());
    super::super::filesystem::atomic_write(&request_path, &original_bytes).unwrap();
    let mut stale = attempt.clone();
    stale.request.driver_fence += 1;
    assert!(
        lease.script_worker_grant(&stale, &submission).is_err(),
        "stale full assignment must refuse before staging"
    );
    let mut wrong_host = config.execution.clone();
    wrong_host
        .worker_capabilities
        .remove(&runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
    assert!(grant
        .validate(&wrong_host, &assigned, &submission.request)
        .is_err());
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
    assert!(crate::driver::process::graph::prepare(
        &provider,
        &assigned,
        original,
        submission.request.clone(),
        record.handle.id,
        None
    )
    .is_err());
    let (launch, _authority) = crate::driver::process::graph::prepare(
        &provider,
        &assigned,
        original,
        submission.request.clone(),
        record.handle.id,
        Some(&grant),
    )
    .unwrap();
    assert!(crate::driver::process::graph::prepare(
        &provider,
        &assigned,
        original,
        submission.request.clone(),
        runmat_execution::JobId::derive(&[b"foreign-script-job"]),
        Some(&grant)
    )
    .is_err());
    let crate::protocol::WorkerLaunchRequest::StagedGraph(launch) = launch else {
        panic!("Script must use the existing staged process envelope");
    };
    let reference = launch.staged_graph_v10;
    let mut wrong_projection = reference.clone();
    wrong_projection.requested_outputs = 1;
    assert!(crate::worker::open_staged_graph_in_store(wrong_projection, &artifacts).is_err());
    let mut wrong_digest = reference.clone();
    wrong_digest.stored_digest = Digest::sha256(b"foreign graph");
    assert!(crate::worker::open_staged_graph_in_store(wrong_digest, &artifacts).is_err());
    let mut wrong_resources = reference.clone();
    wrong_resources.resources.memory_bytes = 1;
    assert!(crate::worker::open_staged_graph_in_store(wrong_resources, &artifacts).is_err());
    let scratch = tempfile::tempdir().unwrap();
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let (mut changed_request, changed_receipt) =
        crate::worker::open_staged_graph_in_store(reference.clone(), &artifacts).unwrap();
    changed_inputs(&mut changed_request);
    changed_request.validate().unwrap();
    let rejected = crate::test_workload::execute_host_graph_request_in_parent_scratch(
        changed_request,
        cancellation.token(),
        scratch.path(),
        None,
        changed_receipt,
    )
    .await;
    assert!(
        matches!(rejected, crate::test_workload::GraphHostExecution::Completed(ProgramExecutionResponse::Failure { message })
        if message.contains("complete staged graph")),
        "changed projection must refuse before worker effects"
    );
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    let (request, receipt) =
        crate::worker::open_staged_graph_in_store(reference, &artifacts).unwrap();
    assert!(receipt.is_some());
    let executed = crate::test_workload::execute_host_graph_request_in_parent_scratch(
        request,
        cancellation.token(),
        scratch.path(),
        None,
        receipt,
    )
    .await;
    let crate::test_workload::GraphHostExecution::Completed(response) = executed else {
        panic!("Script worker cleanup was not verified");
    };
    submission.request.validate_response(&response).unwrap();
    let ProgramExecutionResponse::GraphSuccess { graph } = response else {
        panic!("actual Script worker did not return named results: {response:?}");
    };
    assert!(
        matches!(&graph.nodes[graph.roots[0].0 as usize], GraphNode::Struct { fields }
        if fields.iter().any(|field| field.name == "created"))
    );
    // Revocation uses the original full fenced cancellation record, not a
    // process-global stop or an inferred user cancellation.
    super::super::filesystem::atomic_json(
        &super::super::program_store::cancel_path(&attempt.job_directory, assigned.id),
        &crate::process_provider::cancellation::CancellationCommand {
            request: assigned.clone(),
            cause: runmat_execution_runner::TaskCancellationCause::Task {
                task_id: assigned.task_id,
                reason: runmat_execution::CancellationReason::User,
            },
        },
    )
    .unwrap();
    assert!(grant
        .validate(&config.execution, &assigned, &submission.request)
        .is_err());
    assert!(lease.script_worker_grant(&attempt, &submission).is_err());
    drop(grant);
    let cancelled =
        super::super::execute_and_complete_graph_batch(attempt.clone(), submission.clone(), lease)
            .await
            .unwrap();
    assert!(
        matches!(
            cancelled.report.report,
            runmat_execution_runner::AttemptReport::Cancelled
        ),
        "pre-staging revocation must publish canonical cancellation rather than a protocol failure"
    );
    assert!(
        super::super::DurableAttemptLease::acquire_for_job(
            &attempt.job_directory,
            &assigned,
            record.handle.id
        )
        .is_err(),
        "released physical attempt cannot replay"
    );
}

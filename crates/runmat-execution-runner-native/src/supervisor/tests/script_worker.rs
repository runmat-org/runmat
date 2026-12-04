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
    drop(snapshot);
    drop(store);
    selected_profile_ipc(&supervisor, &config, &submission, record.handle.id).await;
    let store = supervisor.store.lock().await;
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
    drop(store);
    let lease = super::super::DurableAttemptLease::acquire_for_job(
        &attempt.job_directory,
        &assigned,
        record.handle.id,
    )
    .unwrap()
    .with_original_graph_hook_capture(submission.attached_task_hooks.as_ref())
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
        None,
        None
    )
    .is_err());
    let (launch, _authority) = crate::driver::process::graph::prepare(
        &provider,
        &assigned,
        original,
        submission.request.clone(),
        record.handle.id,
        None,
        Some(&grant),
    )
    .unwrap();
    assert!(crate::driver::process::graph::prepare(
        &provider,
        &assigned,
        original,
        submission.request.clone(),
        runmat_execution::JobId::derive(&[b"foreign-script-job"]),
        None,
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
    let changed = crate::worker::open_staged_graph_in_store(reference.clone(), &artifacts).unwrap();
    // Script staging certifies the empty attached-hook inventory, as a Graph launch does, so the
    // worker installs it and taskStartup/taskFinish run around the Script.
    assert!(changed.empty_attachment_inventory.is_some());
    let mut changed_request = changed.program.request;
    changed_inputs(&mut changed_request);
    changed_request.validate().unwrap();
    let rejected = crate::test_workload::execute_host_graph_request_in_parent_scratch(
        changed_request,
        cancellation.token(),
        scratch.path(),
        crate::test_workload::GraphAttemptHost {
            script_grant: changed.script_grant,
            empty_attachment_inventory: changed.empty_attachment_inventory,
            ..Default::default()
        },
    )
    .await;
    assert!(
        matches!(rejected, crate::test_workload::GraphHostExecution::Completed(ProgramExecutionResponse::Failure { message })
        if message.contains("complete staged graph")),
        "changed projection must refuse before worker effects"
    );
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    let opened = crate::worker::open_staged_graph_in_store(reference, &artifacts).unwrap();
    assert!(opened.program.attached_task_hooks.is_none());
    assert!(opened.script_grant.is_some());
    assert!(opened.empty_attachment_inventory.is_some());
    let executed = crate::test_workload::execute_host_graph_request_in_parent_scratch(
        opened.program.request,
        cancellation.token(),
        scratch.path(),
        crate::test_workload::GraphAttemptHost {
            script_grant: opened.script_grant,
            empty_attachment_inventory: opened.empty_attachment_inventory,
            ..Default::default()
        },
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
    let cancelled =
        super::super::execute_and_complete_graph_batch(attempt.clone(), submission.clone(), lease)
            .await
            .unwrap();
    assert!(
        matches!(
            cancelled.report.report,
            runmat_execution_runner::AttemptReport::Retired
        ),
        "the provider must certify retirement for the existing fenced cause: {:?}",
        cancelled.report.report
    );
    assert_eq!(
        cancelled.report.execution.as_ref().unwrap().termination,
        runmat_execution_runner::AttemptExecutionTermination::NotStarted,
        "pre-staging revocation must not start a process"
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

async fn selected_profile_ipc(
    supervisor: &std::sync::Arc<LocalSupervisor>,
    config: &LocalSupervisorConfig,
    submission: &GraphBatchSubmission,
    job: runmat_execution::JobId,
) {
    use super::super::{JobSubmissionDisposition, LocalSupervisorClient};
    let ordinary = LocalSupervisorClient::new(config.clone());
    assert!(
        ordinary.check_script_profile().is_err(),
        "actual V15 config alone cannot opt an ordinary client in"
    );
    assert!(ordinary
        .submit_selected_script_graph(submission.clone(), None)
        .await
        .is_err());
    let mut unconfigured = config.clone();
    unconfigured
        .execution
        .worker_capabilities
        .remove(&runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
    assert!(LocalSupervisorClient::for_selected_script_profile(unconfigured).is_err());
    let selected = LocalSupervisorClient::for_selected_script_profile(config.clone()).unwrap();
    assert!(
        selected.submit_graph(submission.clone()).await.is_err(),
        "generic entry stays Script-refusing even on a selected client"
    );
    let admission = super::super::config::SelectedScriptHostAdmission::issue(config).unwrap();
    let mut different = config.clone();
    different.execution.max_stderr_bytes += 1;
    assert!(admission.check(&different).is_err());
    let mismatched = LocalSupervisorClient::for_selected_script_profile(different).unwrap();
    let token = super::super::auth::load_or_create_token(&config.paths).unwrap();
    let listener =
        super::super::server::run_listener(config.paths.clone(), supervisor.clone(), token);
    tokio::pin!(listener);
    let exchange = async {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if ordinary.ping().await.is_ok() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert!(
            mismatched
                .submit_selected_script_graph(submission.clone(), None)
                .await
                .is_err(),
            "mismatched profile cannot rebootstrap or publish"
        );
        assert!(
            !config.paths.root.join("supervisor-profile.json").exists(),
            "profile mismatch must not bootstrap a replacement authority"
        );
        let (returned, disposition) = selected
            .submit_selected_script_graph(submission.clone(), None)
            .await
            .unwrap();
        assert_eq!(returned.handle.id, job);
        assert_eq!(disposition, JobSubmissionDisposition::Duplicate);
        let mut foreign_acceptance = returned.clone();
        foreign_acceptance.request_digest = Digest::sha256(b"foreign accepted batch");
        assert!(super::super::client::validate_script_acceptance(
            &foreign_acceptance,
            returned.request_digest,
            &returned.handle.outputs,
            returned.local_fea_organization
        )
        .is_err());
        assert!(
            returned.driver_process_id.is_none(),
            "duplicate acceptance cannot launch a new worker"
        );
    };
    tokio::select! {
        result = &mut listener => panic!("selected profile listener stopped: {result:?}"),
        () = exchange => {},
    }
}

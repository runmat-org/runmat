//! Real supervisor → detached driver → native worker using the existing
//! selected profile and two production process entrypoints.

use super::{call_source, materialized_request};
use runmat_execution::{
    resource::{Capability, ResourceRequest},
    security::ExecutionTrustTier,
    task::{Callable, RetryPolicy, TaskRequest, TASK_REQUEST_SCHEMA_VERSION},
    Digest, OutputContract, TaskId,
};
use runmat_execution_runner::TaskSubmission;
use runmat_execution_runner_native::{
    supervisor::{
        GraphBatchSubmission, LocalJobState, LocalSupervisor, LocalSupervisorConfig,
        SupervisorPaths, MIN_RETENTION_MILLIS,
    },
    NativeExecutionConfig,
};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    time::Duration,
};

pub(super) async fn witness() {
    let state = tempfile::tempdir().unwrap();
    let files = tempfile::tempdir_in("/dev/shm").unwrap();
    let first = files.path().join("first");
    let second = files.path().join("second");
    fs::create_dir(&first).unwrap();
    fs::create_dir(&second).unwrap();
    fs::write(
        first.join("taskStartup.m"),
        b"function taskStartup(task); current = getCurrentTask(); assert(strcmp(task.ID, current.ID)); fid = fopen('original.bin','rb'); assert(fid == -1); fprintf(1,'shared-startup=%s',task.ID); end",
    )
    .unwrap();
    fs::write(first.join("original.bin"), b"original data").unwrap();
    fs::write(second.join("taskStartup.m"), b"function taskStartup(task); error('Fixture:WrongRootOrder','the first confined grant must win'); end").unwrap();
    fs::write(
        second.join("taskFinish.m"),
        b"function taskFinish(task); current = getCurrentTask(); assert(strcmp(task.ID, current.ID)); fprintf(1,'shared-finish=%s',task.ID); end",
    )
    .unwrap();
    fs::write(second.join("original.bin"), b"original data").unwrap();
    let roots = [
        Digest::sha256(b"first configured"),
        Digest::sha256(b"second configured"),
    ];

    let mut execution = NativeExecutionConfig::for_current_executable().unwrap();
    execution.max_workers = 1;
    execution.worker_cpu_millicores = 1_000;
    execution.local_cpu_capacity_millicores = Some(1_000);
    execution.worker_memory_bytes = 512 * 1024 * 1024;
    execution.local_memory_capacity_bytes = Some(execution.worker_memory_bytes);
    let paths = SupervisorPaths::new(state.path().join("selected")).unwrap();
    let root = paths.root.clone();
    let supervisor =
        LocalSupervisor::open(LocalSupervisorConfig::new(execution.clone(), paths).unwrap())
            .unwrap();
    let profile = supervisor
        .capture_shared_root_profile(vec![
            (roots[0], File::open(&first).unwrap()),
            (roots[1], File::open(&second).unwrap()),
        ])
        .unwrap();
    fs::rename(&first, files.path().join("original-directory")).unwrap();
    fs::create_dir(&first).unwrap();
    fs::write(
        first.join("taskStartup.m"),
        b"function taskStartup(task); error('Fixture:WrongRoot','the replacement directory must not be selected'); end",
    )
    .unwrap();

    let key = "selected-detached-shared-roots";
    let context = supervisor.execution_context(Some(key)).await.unwrap();
    let mut source = call_source(
        1,
        "function y = original_output_values(); fprintf(1,'shared-body'); y = 19; end",
    )
    .await;
    source.console = Some(runmat_execution::console::ConsoleLimits {
        max_records: 8,
        max_text_bytes: 512,
    });
    let request = materialized_request(
        &source.call,
        OutputContract {
            requested_outputs: 1,
            owned_work: None,
        },
        runmat_execution_artifact::ProgramTarget::portable(format!(
            "{}-{}-interpreter-bytecode-v2",
            std::env::consts::ARCH,
            std::env::consts::OS,
        )),
    );
    let controls = request.invocation_controls.clone().unwrap_or_default();
    let mut capabilities = BTreeSet::from([Capability::ProcessIsolation]);
    if let Some(capability) =
        runmat_execution::value::GraphRequiredSchema::from_version(request.schema_version)
            .unwrap()
            .required_capability()
    {
        capabilities.insert(capability);
    }
    let task = TaskSubmission {
        request: TaskRequest {
            controls: runmat_execution::ProgramInvocationControls::full(),
            schema_version: TASK_REQUEST_SCHEMA_VERSION,
            console: controls.console,
            environment: controls.environment,
            id: TaskId::derive(&[context.scope_id.bytes(), key.as_bytes()]),
            scope_id: context.scope_id,
            pool_id: context.pool_id,
            executable: runmat_execution::TaskExecutableIdentity::ProgramArtifact(
                runmat_execution::identity::ArtifactId::derive(&[request.artifact.id.0.bytes()]),
            ),
            callable: Callable::for_program(
                "original_output_values",
                &request.scheduler_callable().unwrap(),
            ),
            host: request
                .execution_host_requirement(BTreeSet::from([ExecutionTrustTier::CustomerTrusted]))
                .unwrap(),
            invocation_context: request.context.clone(),
            inputs: Vec::new(),
            outputs: request.recipe.outputs.clone(),
            resources: ResourceRequest {
                cpu_millicores: execution.worker_cpu_millicores,
                memory_bytes: execution.worker_memory_bytes,
                scratch_bytes: execution.worker_scratch_bytes,
                max_wall_millis: 30_000,
                max_artifact_bytes: u64::from(execution.max_message_bytes),
                max_egress_bytes: 0,
                max_relay_bytes: 0,
                accelerators: Vec::new(),
                required_capabilities: capabilities,
            },
            retry: RetryPolicy::Never,
            deadline_unix_millis: None,
        },
        dependencies: Default::default(),
        priority: 0,
    };
    let submission = GraphBatchSubmission {
        request,
        task: Some(task),
        attached_task_hooks: None,
        idempotency_key: Some(key.into()),
        retention_millis: MIN_RETENTION_MILLIS,
    };
    assert!(profile
        .submit_graph(submission.clone(), &[Digest::sha256(b"foreign root")])
        .await
        .is_err());
    let (job, duplicate) = profile
        .submit_graph(submission.clone(), &roots)
        .await
        .unwrap();
    assert!(!duplicate);
    assert!(profile
        .submit_graph(submission, &[roots[1], roots[0]])
        .await
        .is_err());
    let terminal = tokio::time::timeout(Duration::from_secs(40), async {
        loop {
            let result = supervisor.attach(job.handle.id, 0, 0).await.unwrap();
            if result.record.state.is_terminal() {
                break result;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        terminal.record.state,
        LocalJobState::Succeeded,
        "{:?}: {:?}",
        terminal.record.message,
        terminal.response
    );
    assert!(matches!(
        terminal.response,
        Some(runmat_execution_artifact::ProgramExecutionResponse::GraphSuccess { .. })
    ));
    let history = terminal.execution.expect("original assigned Graph report");
    assert_eq!(history.attempts.len(), 1);
    let task = history.task.submission.request.id;
    let transcript = history.attempts[0]
        .terminal
        .as_ref()
        .expect("the original attempt completed")
        .console
        .as_ref()
        .expect("the original Graph retained a transcript across the hook phases");
    let actual: Vec<_> = transcript
        .records()
        .iter()
        .map(|record| record.text.to_string())
        .collect();
    assert_eq!(
        actual,
        [
            format!("shared-startup={task}"),
            "shared-body".into(),
            format!("shared-finish={task}")
        ]
    );
    let job_dir = root.join("jobs").join(job.handle.id.to_string());
    assert!(job_dir
        .join(format!(
            "{}.shared-root-delivery.json",
            history.attempts[0].request.id
        ))
        .is_file());
    let saved = fs::read(job_dir.join("request.json")).unwrap();
    assert!(!String::from_utf8_lossy(&saved).contains(files.path().to_str().unwrap()));
    println!("original preopened roots supplied the detached worker's startup and finish hooks without granting data access");
}

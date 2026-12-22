//! Actual original portable outputs across process attempts and cold durable attachment.
use runmat_core::{ExecutableSource, RunMatSession};
use runmat_execution::resource::{Capability, ResourceRequest};
use runmat_execution::{
    CancellationReason, ExecutionHandleSnapshot, ExecutionScopeId, FutureHandle, PoolHandle,
    PoolRequest, PoolSnapshot, TaskHandle, TaskResultClaim,
};
use runmat_execution_runner_native::supervisor::{
    run_local_supervisor, LocalSupervisorClient, LocalSupervisorConfig, SupervisorPaths,
};
use runmat_execution_runner_native::{NativeExecutionConfig, NativeExecutionService};
use runmat_process_host::HiddenMode;
use runmat_runtime::execution::{
    AwaitAction, DeferredCall, DurableJobOptions, RuntimeExecutionServices,
};
use runmat_runtime::execution::{ExecutionServiceError, RuntimeExecutionService};
use runmat_value::Value;
use std::collections::BTreeSet;
use std::time::Duration;
use std::{cell::RefCell, rc::Rc};
#[path = "output_process_conformance/cancellation.rs"]
mod cancellation;
#[path = "output_process_conformance/durable_poll.rs"]
mod durable_poll;
#[path = "output_process_conformance/environment.rs"]
mod environment;
#[path = "supervisor_process_conformance/fixture.rs"]
mod fixture;
#[path = "output_process_conformance/handles.rs"]
mod handles;
#[path = "output_process_conformance/live_prefix.rs"]
mod live_prefix;
#[path = "output_process_conformance/nested_console.rs"]
mod nested_console;
#[path = "output_process_conformance/parent_loss.rs"]
mod parent_loss;
#[path = "output_process_conformance/parquet.rs"]
mod parquet;
#[path = "output_process_conformance/portable_units.rs"]
mod portable_units;
#[path = "output_process_conformance/publisher_exit.rs"]
mod publisher_exit;
#[cfg(target_os = "linux")]
#[path = "output_process_conformance/shared_roots.rs"]
mod shared_roots;

#[path = "support/native_host.rs"]
mod native_host;

fn main() {
    native_host::run(run);
}

fn run() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        if std::env::args().any(|arg| arg == environment::PRODUCER_MARKER) {
            environment::produce().await;
        } else if std::env::args().any(|arg| arg == HiddenMode::ParquetWorker.marker()) {
            runmat_execution_runner_native::run_parquet_worker_stdio().await.unwrap();
        } else if std::env::args().any(|arg| arg == "--parquet-only") {
            parquet::witness().await;
        } else if std::env::args().any(|arg| arg == HiddenMode::ExecutionWorker.marker()) {
            runmat_execution_runner_native::run_worker_stdio().await.unwrap();
        } else if std::env::args().any(|arg| arg == HiddenMode::ExecutionDriver.marker()) {
            use runmat_execution_runner_native::supervisor::{
                BatchDriverInvocation, ProgramBatchExecution,
                execute_and_complete_graph_batch, execute_and_complete_program_batch,
            };
            type DriverFuture = std::pin::Pin<Box<dyn std::future::Future<Output =
                runmat_execution_runner_native::NativeExecutionResult<ProgramBatchExecution>>>>;
            let (exit_marker, execution): (_, DriverFuture) = match
                runmat_execution_runner_native::supervisor::prepare_batch_driver().unwrap()
            {
                BatchDriverInvocation::Program { attempt, submission, lease, .. } => (
                    attempt.job_directory.join("test-provider-exit"),
                    Box::pin(execute_and_complete_program_batch(*attempt, *submission, *lease)),
                ),
                BatchDriverInvocation::GraphTask { attempt, submission, lease, .. } => (
                    attempt.job_directory.join("test-provider-exit"),
                    Box::pin(execute_and_complete_graph_batch(*attempt, *submission, *lease)),
                ),
                BatchDriverInvocation::Script { .. } | BatchDriverInvocation::Graph { .. } =>
                    panic!("original output witness requires an admitted task authority"),
            };
            // Abrupt publisher loss is independent of whether its numerical
            // execution yields to the async executor.
            let _publisher_exit = publisher_exit::Observer::start(exit_marker);
            execution.await.unwrap();
        } else if std::env::args().any(|arg| arg == HiddenMode::LocalSupervisor.marker()) {
            let config = LocalSupervisorConfig::for_current_executable().unwrap();
            let root = config.paths.root.clone();
            tokio::select! {
                result = run_local_supervisor(config) => result.unwrap(),
                _ = async { while !root.join("test-stop").exists() { tokio::time::sleep(Duration::from_millis(10)).await; } } => {}
            }
            std::fs::write(root.join("test-stopped"), b"stopped").unwrap();
        } else {
            witness().await;
        }
    });
}

#[derive(Default)]
struct CapturingService {
    serial: RuntimeExecutionService,
    original: RefCell<Option<(FutureHandle, DeferredCall)>>,
}
impl RuntimeExecutionServices for CapturingService {
    fn scope_id(&self) -> ExecutionScopeId {
        self.serial.scope_id()
    }
    fn requires_program_capture(&self) -> bool {
        true
    }
    fn create_future(&self, call: DeferredCall) -> Result<FutureHandle, ExecutionServiceError> {
        let original = call.clone();
        let future = self.serial.create_future(call)?;
        *self.original.borrow_mut() = Some((future.clone(), original));
        Ok(future)
    }
    fn spawn(&self, future: &FutureHandle) -> Result<TaskHandle, ExecutionServiceError> {
        self.serial.spawn(future)
    }
    fn begin_await(&self, value: Value) -> Result<AwaitAction, ExecutionServiceError> {
        self.serial.begin_await(value)
    }
    fn complete_future(
        &self,
        future: runmat_runtime::execution::FutureCompletionRef<'_>,
        result: Result<runmat_runtime::execution::RootedValueSequence, ExecutionServiceError>,
    ) -> Result<(), ExecutionServiceError> {
        self.serial.complete_future(future, result)
    }
    fn cancel(
        &self,
        value: &Value,
        reason: CancellationReason,
    ) -> Result<(), ExecutionServiceError> {
        self.serial.cancel(value, reason)
    }
    fn drain_scope(&self, reason: CancellationReason) {
        self.serial.drain_scope(reason)
    }
    fn current_pool(&self) -> Result<Option<PoolSnapshot>, ExecutionServiceError> {
        self.serial.current_pool()
    }
    fn ensure_pool(&self, request: PoolRequest) -> Result<PoolSnapshot, ExecutionServiceError> {
        self.serial.ensure_pool(request)
    }
    fn close_pool(&self, pool: &PoolHandle) -> Result<(), ExecutionServiceError> {
        self.serial.close_pool(pool)
    }
    fn inspect_future(
        &self,
        future: &FutureHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        self.serial.inspect_future(future)
    }
    fn inspect_task(
        &self,
        task: &TaskHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        self.serial.inspect_task(task)
    }
    fn claim_next_task_result(
        &self,
        tasks: &[runmat_value::SharedTaskHandle],
    ) -> Result<TaskResultClaim, ExecutionServiceError> {
        self.serial.claim_next_task_result(tasks)
    }
    fn mark_task_result_read(&self, task: &TaskHandle) -> Result<(), ExecutionServiceError> {
        self.serial.mark_task_result_read(task)
    }
}

/// Keep the compiler's selected source issuer alive until the consumer accepts
/// the actual call; an envelope alone is not a deferred execution authority.
struct CapturedCall {
    call: DeferredCall,
    envelope: runmat_execution::ExecutableUnitEnvelope,
    _session: RunMatSession,
    _unit: runmat_core::ExecutableUnit,
    runtime: runmat_runtime::context::RuntimeContext,
}
impl std::ops::Deref for CapturedCall {
    type Target = DeferredCall;
    fn deref(&self) -> &DeferredCall {
        &self.call
    }
}
impl std::ops::DerefMut for CapturedCall {
    fn deref_mut(&mut self) -> &mut DeferredCall {
        &mut self.call
    }
}

async fn call(requested_outputs: usize) -> CapturedCall {
    let mut call = call_source(
        requested_outputs,
        r#"
function [first, second] = original_output_values()
    fprintf(1,'first');
    fprintf(2,'middle');
    clc;
    parentJob = getCurrentJob();
    if isempty(parentJob)
        fprintf(1,'last');
    else
        currentTask = getCurrentTask();
        fprintf(1,'last job=%s task=%s', parentJob.ID, currentTask.ID);
        try
            attached = getAttachedFilesFolder('taskStartup.m');
        catch failure
            assert(strcmp(failure.identifier,'RunMat:getAttachedFilesFolder:AttachmentRootUnavailable'));
            attached = '';
        end
        if ~isempty(attached)
            fprintf(1,'attached=%s', fileread(attached));
        end
    end
    first = 13;
    second = 29;
end
"#,
    )
    .await;
    call.console = Some(runmat_execution::console::ConsoleLimits {
        max_records: 8,
        max_text_bytes: 1000,
    });
    call
}

async fn call_source(requested_outputs: usize, source: &str) -> CapturedCall {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let service = Rc::new(CapturingService::default());
    session.install_execution_services(service.clone());
    let source = format!("{source}\nfunction f = fixture_capture(); f = parfeval(@original_output_values, {requested_outputs}); end");
    let unit = session
        .compile_executable_unit(
            ExecutableSource::new("original-output-owner", "original_output_values.m", source),
            None,
        )
        .await
        .unwrap();
    let envelope = unit
        .portable_envelope_for(Some("original_output_values"))
        .unwrap();
    let result = session
        .invoke_executable(
            &unit,
            runmat_core::ProcedureInvocation {
                target: runmat_core::ProcedureTarget::Function("fixture_capture".into()),
                arguments: vec![].into(),
                requested_outputs: 1,
            },
            &runmat_core::InvocationControl::default(),
        )
        .await
        .unwrap();
    assert_eq!(result.as_slice().len(), 1);
    let (_future, call) = service
        .original
        .borrow_mut()
        .take()
        .expect("compiler-selected deferred call");
    // parfeval has reserved its actual serial task before returning the
    // handle wrapper; the recorded call retains that selected compiler basis.
    let runtime = session.execution_runtime_context(unit.revision().program_revision.clone());
    CapturedCall {
        call,
        envelope,
        _session: session,
        _unit: unit,
        runtime,
    }
}

async fn await_in_context(
    service: &NativeExecutionService,
    value: Value,
    runtime: &runmat_runtime::context::RuntimeContext,
) -> Result<runmat_runtime::execution::RootedValueSequence, ExecutionServiceError> {
    tokio::time::timeout(Duration::from_secs(30), async {
        let mut value = value;
        loop {
            match service.begin_await_in_context(value, runtime)? {
                AwaitAction::Completed(result) => return Ok(result),
                AwaitAction::Pending(pending) => {
                    if let Some(wait) = service.wait_pending(&pending, runtime)? {
                        wait.await?;
                    } else {
                        tokio::task::yield_now().await;
                    }
                    value = pending;
                }
                other => panic!("original task await returned {other:?}"),
            }
        }
    })
    .await
    .expect("original task await did not finish")
}

async fn witness() {
    #[cfg(target_os = "linux")]
    if std::env::args().any(|argument| argument == "--selected-shared-roots-only") {
        shared_roots::witness().await;
        return;
    }
    if std::env::args().any(|argument| argument == "--pool-attached-files-only") {
        verify_pool_attachments().await;
        return;
    }
    if std::env::args().any(|argument| argument == "--attached-files-only") {
        let namespace = fixture::SupervisorFixture::new("retained-pinned-attachments");
        std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", namespace.root());
        let config = NativeExecutionConfig::for_current_executable().unwrap();
        let client = LocalSupervisorClient::for_current_executable().unwrap();
        verify_language_attachments(&client, &config).await;
        return;
    }
    if std::env::args().any(|argument| argument == "--durable-poll-only") {
        let namespace = fixture::SupervisorFixture::new("original-pending-authority");
        std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", namespace.root());
        let config = NativeExecutionConfig::for_current_executable().unwrap();
        let service = NativeExecutionService::new(config.clone()).unwrap();
        durable_poll::verify(&service, &config).await;
        return;
    }
    if std::env::args().any(|argument| argument == "--nested-console-only") {
        let directory = tempfile::tempdir().unwrap();
        std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", directory.path());
        let config = NativeExecutionConfig::for_current_executable().unwrap();
        nested_console::verify(&config).await;
        return;
    }
    fixture::verify_unwind().await;
    let namespace = fixture::SupervisorFixture::new("original-output-authority");
    std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", namespace.root());
    let config = NativeExecutionConfig::for_current_executable().unwrap();
    parent_loss::verify(&config).await;
    let service = NativeExecutionService::new(config.clone()).unwrap();
    handles::verify_caller(&service).await;
    portable_units::verify(&config).await;
    verify_pool_attachments().await;
    nested_console::verify(&config).await;
    environment::verify_producer_exit(&config).await;
    for requested in [0, 1, 2] {
        let original_call = call(requested).await;
        let future = service.create_future(original_call.call.clone()).unwrap();
        handles::reject_altered_future(&service, &future);
        let task = service.spawn(&future).unwrap();
        handles::reject_altered_task(&service, &task);
        let value = await_in_context(
            &service,
            Value::Task(task.clone().into()),
            &original_call.runtime,
        )
        .await
        .unwrap();
        assert_eq!(
            value.as_slice(),
            &vec![Value::Num(13.0), Value::Num(29.0)][..requested]
        );
        service
            .cancel(
                &Value::Future(future.clone().into()),
                runmat_execution::CancellationReason::User,
            )
            .unwrap();
        let AwaitAction::Completed(retained) = service
            .begin_await_in_context(Value::Future(future.clone().into()), &original_call.runtime)
            .unwrap()
        else {
            panic!("late cancellation changed accepted completion");
        };
        assert_eq!(retained, value);
        let durable_original = call(requested).await;
        let job = service
            .submit_job(
                durable_original.call.clone(),
                DurableJobOptions {
                    idempotency_key: Some(format!("original-outputs-{requested}")),
                    retention_millis:
                        runmat_execution_runner_native::supervisor::MIN_RETENTION_MILLIS,
                    resources: ResourceRequest {
                        cpu_millicores: config.worker_cpu_millicores,
                        memory_bytes: config.worker_memory_bytes,
                        scratch_bytes: config.worker_scratch_bytes,
                        max_wall_millis: 30_000,
                        // Include the bounded console-subtree frame, as the
                        // native driver's ordinary output reservation does.
                        max_artifact_bytes: u64::from(config.max_message_bytes),
                        max_egress_bytes: 0,
                        max_relay_bytes: 0,
                        accelerators: vec![],
                        required_capabilities: BTreeSet::from([Capability::ProcessIsolation]),
                    },
                    current_folder: None,
                    pool: None,
                    num_threads: None,
                    scheduler: None,
                    job_storage_location: None,
                    task_hooks: Vec::new(),
                },
            )
            .unwrap();
        for mutation in 0..3 {
            let mut altered = job.clone();
            match mutation {
                0 => altered.outputs.requested_outputs += 1,
                1 => altered.generation += 1,
                _ => altered.run_id = runmat_execution::RunId::derive(&[b"foreign-runtime-job"]),
            }
            assert!(service
                .cancel(
                    &Value::Job(altered.into()),
                    runmat_execution::CancellationReason::Quota
                )
                .is_err());
        }
        let result = await_in_context(
            &service,
            Value::Job(job.clone().into()),
            &durable_original.runtime,
        )
        .await
        .unwrap();
        assert_eq!(
            result.as_slice(),
            &vec![Value::Num(13.0), Value::Num(29.0)][..requested]
        );
        let client = LocalSupervisorClient::for_current_executable().unwrap();
        let cold = client.attach(job.id, 0, 0).await.unwrap();
        assert_eq!(cold.record.handle, job);
        let evidence = cold
            .execution
            .expect("durable original task evidence must survive cold attachment");
        assert!(!evidence.attempts.is_empty());
        for attempt in &evidence.attempts {
            let transcript = attempt
                .terminal
                .as_ref()
                .unwrap()
                .console
                .as_ref()
                .expect("original console retained in cold attempt");
            transcript.validate().unwrap();
            assert!(transcript.source_receipt().is_some());
            assert_eq!(
                transcript.completion(),
                runmat_execution::console::ConsoleCompletion::Complete
            );
            let last = format!(
                "last job={} task={}",
                job.id, evidence.task.submission.request.id
            );
            assert_eq!(
                transcript
                    .records()
                    .iter()
                    .map(|record| (record.stream, record.text.as_ref()))
                    .collect::<Vec<_>>(),
                vec![
                    (runmat_execution::console::ConsoleStream::Stdout, "first"),
                    (runmat_execution::console::ConsoleStream::Stderr, "middle"),
                    (runmat_execution::console::ConsoleStream::ClearScreen, ""),
                    (
                        runmat_execution::console::ConsoleStream::Stdout,
                        last.as_str()
                    ),
                ]
            );
        }
        let request = materialized_request(
            &durable_original,
            job.outputs.clone(),
            runmat_execution_artifact::ProgramTarget::portable(format!(
                "{}-{}-interpreter-bytecode-v2",
                std::env::consts::ARCH,
                std::env::consts::OS
            )),
        );
        request
            .validate_response(
                &cold
                    .response
                    .expect("original response must survive cold attachment"),
            )
            .unwrap();
        assert!(cold.resources.is_some());
        service
            .cancel(
                &Value::Job(job.clone().into()),
                runmat_execution::CancellationReason::Quota,
            )
            .unwrap();
        let AwaitAction::Completed(retained) = service
            .begin_await_in_context(Value::Job(job.clone().into()), &durable_original.runtime)
            .unwrap()
        else {
            panic!("late cancellation changed durable accepted completion");
        };
        assert_eq!(retained, result);
        // The hook checks run several worker jobs. Run them after the
        // original job's retained completion is read, because that job keeps
        // only the minimum retention window.
        if requested == 1 {
            verify_explicit_hook_attachment(
                &client,
                &config,
                &durable_original,
                &request,
                &evidence.task.submission,
            )
            .await;
        }
    }
    durable_poll::verify(&service, &config).await;
    live_prefix::verify(&service, &config, namespace.root()).await;
    drop(service);
    println!("original zero/one/multiple outputs passed isolated execution, durable await and cold task evidence");
}

async fn verify_pool_attachments() {
    use runmat_core::abi::{ExecutionRequest, HostExecutionPolicy, SourceInput};
    use runmat_filesystem::pinned::{PinnedContent, PinnedEntry};

    let (provider, mut inputs) = task_hook_inputs(["", ""], true, false).await;
    // One fixture backing allocation; the actual selected host/worker path
    // must capture and stage this file without a whole-file read buffer.
    let mut large = vec![41_u8; 5 * 1024 * 1024];
    *large.last_mut().unwrap() = 93;
    let version_id = provider
        .publish_output(std::path::Path::new("/large.bin"), &large, None)
        .await
        .unwrap();
    inputs.entries.push(PinnedEntry {
        path: "/large.bin".into(),
        content: PinnedContent::File {
            version_id,
            size: large.len() as u64,
        },
    });
    drop(large);
    let _provider = runmat_filesystem::replace_provider(provider);
    let mut config = NativeExecutionConfig::for_current_executable().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    config.store_root = scratch.path().join("owned-pool");
    config.max_workers = 2;
    config.worker_cpu_millicores = 1000;
    config.local_cpu_capacity_millicores = Some(2000);
    config.worker_memory_bytes = 128 * 1024 * 1024;
    config.local_memory_capacity_bytes = Some(256 * 1024 * 1024);
    config.worker_scratch_bytes = 128 * 1024 * 1024;
    let mut session = RunMatSession::with_options(false, false).unwrap();
    session.install_execution_services(Rc::new(NativeExecutionService::new(config).unwrap()));
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "pinned-pool-attachments.m".into(),
            text: r#"
first = parpool('Processes',1,'AttachedFiles',{'/loose.bin','/tree','/large.bin'});
f = parfeval(first,@read_pool_attachment,1);
assert(isequal(fetchOutputs(f),[0;255;128;10]));

% The additional rank is a real process selected only after pool resize.
larger = parpool(2);
assert(larger.NumWorkers == 2);
rejected = false;
try
    stale = parfeval(first,@read_pool_attachment,1);
catch
    rejected = true;
end
assert(rejected && ~exist('stale','var'));
spmd
    tree = getAttachedFilesFolder('tree');
    assert(isfolder(fullfile(tree,'empty')));
    fid = fopen(fullfile(tree,'inner','nested.bin'),'rb');
    assert(fid > 0);
    nested = fread(fid,3,'uint8');
    fclose(fid);
    assert(isequal(nested,[42;17;0]));
    assert(isempty(getCurrentJob()));
    fid = fopen(getAttachedFilesFolder('large.bin'),'rb');
    assert(fid > 0);
    assert(isequal(fread(fid,2,'uint8',5*1024*1024-2),[41;93]));
    fclose(fid);
    matches = getAttachedFilesFolder('nested.bin');
    assert(iscell(matches) && isempty(matches));
end
assert(isequal(nested{1},nested{2}));

delete(larger);
plain = parpool(1);
clean = parfeval(plain,@no_retired_pool_files,1);
assert(fetchOutputs(clean));
delete(plain);

function bytes = read_pool_attachment()
    root = getAttachedFilesFolder();
    loose = getAttachedFilesFolder('loose.bin');
    assert(strcmp(loose,fullfile(root,'loose.bin')));
    assert(isempty(getCurrentJob()));
    fid = fopen(loose,'rb');
    assert(fid > 0);
    bytes = fread(fid,4,'uint8');
    fclose(fid);
end

function missing = no_retired_pool_files()
    missing = false;
    try
        getAttachedFilesFolder('loose.bin');
    catch ME
        missing = strcmp(ME.identifier,'RunMat:getAttachedFilesFolder:AttachmentRootUnavailable');
    end
end
"#
            .into(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let response = session
        .execute_request_with_inputs(request, Some(inputs))
        .await
        .result
        .unwrap();
    assert!(
        response
            .diagnostics
            .iter()
            .all(|d| d.severity != runmat_core::abi::DiagnosticSeverity::Error),
        "{:?}",
        response.diagnostics
    );
    session.close_gracefully().await.unwrap();
    println!("native pool streamed pinned data above the inline limit through Graph and SPMD, verified resized slots and isolated the next pool");
}

async fn verify_explicit_hook_attachment(
    client: &LocalSupervisorClient,
    config: &NativeExecutionConfig,
    original: &CapturedCall,
    request: &runmat_execution_artifact::GraphExecutionRequest,
    template: &runmat_execution_runner::TaskSubmission,
) {
    use runmat_execution_runner_native::supervisor::{
        ExplicitGraphTaskHooks, ExplicitTaskHookFile, GraphBatchSubmission, MIN_RETENTION_MILLIS,
    };
    let key = "original-explicit-hook-attachment";
    let context = client.execution_context(Some(key)).await.unwrap();
    let mut task = template.clone();
    task.request.scope_id = context.scope_id;
    task.request.pool_id = context.pool_id;
    task.request.id = runmat_execution::TaskId::derive(&[
        context.scope_id.bytes(),
        request.artifact.id.0.bytes(),
    ]);
    let source = "function taskStartup(task), current = getCurrentTask(); assert(strcmp(task.ID,current.ID)); fprintf(1,'startup=%s',task.ID); end";
    let finish = "function taskFinish(task), current = getCurrentTask(); assert(strcmp(task.ID,current.ID)); fprintf(1,'finish=%s',task.ID); end";
    let file = ExplicitTaskHookFile {
        name: "taskStartup.m".into(),
        digest: runmat_execution::Digest::sha256(source.as_bytes()),
        source: source.into(),
    };
    let mut wrong = file.clone();
    wrong.source.push(' ');
    assert!(ExplicitGraphTaskHooks::new(vec![wrong]).is_err());
    let mut unsafe_name = file.clone();
    unsafe_name.name = "../taskStartup.m".into();
    assert!(ExplicitGraphTaskHooks::new(vec![unsafe_name]).is_err());
    let legacy_hooks = serde_json::to_vec(std::slice::from_ref(&file)).unwrap();
    let hooks: ExplicitGraphTaskHooks = serde_json::from_slice(&legacy_hooks).unwrap();
    assert_eq!(serde_json::to_vec(&hooks).unwrap(), legacy_hooks);
    let submission = GraphBatchSubmission {
        request: request.clone(),
        task: Some(task),
        attached_task_hooks: Some(hooks),
        idempotency_key: Some(key.into()),
        retention_millis: MIN_RETENTION_MILLIS,
    };
    let mut without_attachments = submission.clone();
    without_attachments.attached_task_hooks = None;
    assert_ne!(
        submission.request_digest().unwrap(),
        without_attachments.request_digest().unwrap()
    );
    let job = submit_explicit_hooks(config, original, template, key, [source, finish]).await;
    let attached = await_hook_job(client, &job).await;
    assert!(
        matches!(
            attached.response,
            Some(runmat_execution_artifact::ProgramExecutionResponse::GraphSuccess { .. })
        ),
        "{:?}",
        attached.record.message
    );
    let history = attached
        .execution
        .expect("retained attached invocation history");
    let attempt = &history.attempts[0];
    let task_id = history.task.submission.request.id;
    let transcript = attempt.terminal.as_ref().unwrap().console.as_ref().unwrap();
    let actual: Vec<_> = transcript
        .records()
        .iter()
        .map(|record| record.text.to_string())
        .collect();
    assert_eq!(
        actual,
        [
            format!("startup={task_id}"),
            "first".into(),
            "middle".into(),
            "".into(),
            format!("last job={} task={task_id}", job.id),
            format!("attached={source}"),
            format!("finish={task_id}"),
        ]
    );

    let failure = call_source(1, "function first = original_output_values(); fprintf(1,'failing body'); error('Fixture:OriginalBody','body failure'); end").await;
    let mut failure = failure;
    failure.console = original.console;
    let failed = submit_explicit_hooks(
        config,
        &failure,
        template,
        "original-hook-body-failure",
        [source, finish],
    )
    .await;
    let terminal = await_hook_job(client, &failed).await;
    let Some(runmat_execution_artifact::ProgramExecutionResponse::RuntimeFailure { failure }) =
        terminal.response
    else {
        panic!("expected original body failure");
    };
    assert_eq!(failure.identifier.as_deref(), Some("Fixture:OriginalBody"));
    let history = terminal.execution.unwrap();
    let task_id = history.task.submission.request.id;
    let transcript = history.attempts[0]
        .terminal
        .as_ref()
        .unwrap()
        .console
        .as_ref()
        .unwrap();
    let actual: Vec<_> = transcript
        .records()
        .iter()
        .map(|record| record.text.to_string())
        .collect();
    assert_eq!(
        actual,
        [format!("startup={task_id}"), "failing body".into()]
    );

    verify_language_attachments(client, config).await;
}

async fn verify_language_attachments(
    client: &LocalSupervisorClient,
    config: &NativeExecutionConfig,
) {
    let call = submit_language_attachments(config, AttachedHookCase::DataOnly).await;
    let terminal = await_hook_job(client, &call).await;
    assert!(
        matches!(
            terminal.response,
            Some(runmat_execution_artifact::ProgramExecutionResponse::GraphSuccess { .. })
        ),
        "same-named pinned files outside AttachedFiles must not execute: {:?} {:?}",
        terminal.record.message,
        terminal.response
    );

    // Each distinct failure proves that the explicit file wins over the
    // unselected, same-named pinned file. In the finish case, the main
    // function must also read and verify its attachment data successfully.
    for (case, expected) in [
        (AttachedHookCase::StartupFailure, "Fixture:AttachedStartup"),
        (AttachedHookCase::FinishFailure, "Fixture:AttachedFinish"),
        (
            AttachedHookCase::FolderStartupFailure,
            "Fixture:AttachedStartup",
        ),
        (
            AttachedHookCase::FolderFinishFailure,
            "Fixture:AttachedFinish",
        ),
    ] {
        let call = submit_language_attachments(config, case).await;
        let terminal = await_hook_job(client, &call).await;
        let Some(runmat_execution_artifact::ProgramExecutionResponse::RuntimeFailure { failure }) =
            terminal.response
        else {
            panic!("expected {expected} from the selected attached hook");
        };
        assert_eq!(failure.identifier.as_deref(), Some(expected));
    }
    println!("public batch selected exact hook files and direct attached-folder hooks without searching subfolders");
}

#[derive(Clone, Copy)]
enum AttachedHookCase {
    DataOnly,
    StartupFailure,
    FinishFailure,
    FolderStartupFailure,
    FolderFinishFailure,
}

async fn submit_language_attachments(
    config: &NativeExecutionConfig,
    case: AttachedHookCase,
) -> runmat_execution::JobHandle {
    let with_hooks = !matches!(case, AttachedHookCase::DataOnly);
    let from_folder = matches!(
        case,
        AttachedHookCase::FolderStartupFailure | AttachedHookCase::FolderFinishFailure
    );
    let startup = if matches!(
        case,
        AttachedHookCase::StartupFailure | AttachedHookCase::FolderStartupFailure
    ) {
        "function taskStartup(task), current = getCurrentTask(); assert(strcmp(task.ID,current.ID)); error('Fixture:AttachedStartup','startup reached'); end % languageRoute"
    } else {
        "function taskStartup(task), current = getCurrentTask(); assert(strcmp(task.ID,current.ID)); end % languageRoute"
    };
    let (provider, inputs) = task_hook_inputs([
        startup,
        "function taskFinish(task), current = getCurrentTask(); assert(strcmp(task.ID,current.ID)); error('Fixture:AttachedFinish','finish reached'); end",
    ], true, true)
    .await;
    let _restore = runmat_filesystem::replace_provider(provider);
    let (captured, _) =
        runmat_filesystem::CapturedReadScope::capture(&[std::path::Path::new(".")], None).unwrap();
    let mut session = RunMatSession::with_options(false, false).unwrap();
    session.install_execution_services(Rc::new(
        NativeExecutionService::new(config.clone()).unwrap(),
    ));
    let filesystem = session.capture_input_filesystem(&captured, inputs).unwrap();
    let unit = filesystem
        .run(session.compile_executable_unit(
            ExecutableSource::new(
                "language-hook-submit",
                "hook_submitter.m",
                r#"
function job = hook_submitter(withHooks, fromFolder)
    paths = {'/loose.bin','/tree'};
    if fromFolder
        paths = {'/loose.bin','/tree','/selected'};
    elseif withHooks
        paths = {'/loose.bin','/tree','/selected/taskStartup.m','/selected/taskFinish.m'};
    end
    job = batch(@hook_payload,1,{withHooks,fromFolder},'AttachedFiles',paths);
end
function result = hook_payload(withHooks, fromFolder)
    root = getAttachedFilesFolder();
    loose = getAttachedFilesFolder('loose.bin');
    assert(strcmp(loose,fullfile(root,'loose.bin')));
    fid = fopen(loose,'rb');
    assert(fid > 0);
    bytes = fread(fid,4,'uint8');
    fclose(fid);
    assert(isequal(bytes,[0;255;128;10]));
    tree = getAttachedFilesFolder('tree');
    assert(strcmp(tree,fullfile(root,'tree')));
    assert(isfolder(fullfile(tree,'empty')));
    fid = fopen(fullfile(tree,'inner','nested.bin'),'rb');
    assert(fid > 0);
    bytes = fread(fid,3,'uint8');
    fclose(fid);
    assert(isequal(bytes,[42;17;0]));
    assert(contains(fileread(fullfile(tree,'inner','taskFinish.m')),'Fixture:NestedFinish'));
    unmatched = getAttachedFilesFolder('nested.bin');
    assert(iscell(unmatched) && isempty(unmatched));
    if fromFolder
        folder = getAttachedFilesFolder('selected');
        assert(strcmp(folder,fullfile(root,'selected')));
        assert(contains(fileread(fullfile(folder,'taskStartup.m')),'languageRoute'));
    elseif withHooks
        path = getAttachedFilesFolder('taskStartup.m');
        assert(contains(fileread(path),'languageRoute'));
    else
        assert(isempty(getAttachedFilesFolder('taskStartup.m')));
    end
    result = 37;
end
"#,
            ),
            None,
        ))
        .await
        .unwrap()
        .unwrap();
    let result = session
        .invoke_executable_with_inputs(
            &unit,
            runmat_core::ProcedureInvocation {
                target: runmat_core::ProcedureTarget::Function("hook_submitter".into()),
                arguments: vec![Value::Bool(with_hooks), Value::Bool(from_folder)].into(),
                requested_outputs: 1,
            },
            &runmat_core::InvocationControl::default(),
            &filesystem,
        )
        .await
        .unwrap();
    let [Value::Job(job)] = result.as_slice() else {
        panic!("batch should return the retained native Job handle");
    };
    job.as_ref().clone()
}

async fn task_hook_inputs(
    sources: [&str; 2],
    include_data: bool,
    include_nested_hooks: bool,
) -> (
    std::sync::Arc<dyn runmat_filesystem::FsProvider>,
    runmat_filesystem::pinned::InputManifest,
) {
    use runmat_filesystem::pinned::{InputManifest, PinnedContent, PinnedEntry};
    use runmat_filesystem::{FsProvider, MemoryFsProvider};
    use std::{path::Path, sync::Arc};
    let provider: Arc<dyn FsProvider> = Arc::new(MemoryFsProvider::new());
    let mut entries = Vec::new();
    let hook_paths = if include_data {
        ["/selected/taskStartup.m", "/selected/taskFinish.m"]
    } else {
        ["/taskStartup.m", "/taskFinish.m"]
    };
    let mut files: Vec<(&str, &[u8])> = hook_paths
        .into_iter()
        .zip(sources.map(str::as_bytes))
        .collect();
    if include_data {
        files.extend([
            ("/loose.bin", [0, 255, 128, 10].as_slice()),
            ("/tree/inner/nested.bin", [42, 17, 0].as_slice()),
            ("/taskStartup.m", b"function taskStartup(task), error('Fixture:UnselectedStartup','unselected startup'); end".as_slice()),
            ("/taskFinish.m", b"function taskFinish(task), error('Fixture:UnselectedFinish','unselected finish'); end".as_slice()),
        ]);
        entries.push(PinnedEntry {
            path: "/tree/empty".into(),
            content: PinnedContent::Directory {},
        });
    }
    if include_nested_hooks {
        files.extend([
            ("/tree/inner/taskStartup.m", b"function taskStartup(task), error('Fixture:NestedStartup','nested data must not run'); end".as_slice()),
            ("/tree/inner/taskFinish.m", b"function taskFinish(task), error('Fixture:NestedFinish','nested data must not run'); end".as_slice()),
        ]);
        entries.push(PinnedEntry {
            path: "/selected".into(),
            content: PinnedContent::Directory {},
        });
    }
    for (name, bytes) in files {
        let version_id = provider
            .publish_output(Path::new(name), bytes, None)
            .await
            .unwrap();
        entries.push(PinnedEntry {
            path: name.into(),
            content: PinnedContent::File {
                version_id,
                size: bytes.len() as u64,
            },
        });
    }
    (
        provider,
        InputManifest {
            snapshot_id: "explicit-hook-input".into(),
            entries,
        },
    )
}

async fn submit_explicit_hooks(
    config: &NativeExecutionConfig,
    original: &CapturedCall,
    template: &runmat_execution_runner::TaskSubmission,
    key: &str,
    sources: [&str; 2],
) -> runmat_execution::JobHandle {
    use runmat_execution_runner_native::supervisor::MIN_RETENTION_MILLIS;
    {
        use runmat_filesystem::CapturedReadScope;
        use std::path::Path;
        let (provider, inputs) = task_hook_inputs(sources, false, false).await;
        let paths = inputs
            .entries
            .iter()
            .map(|entry| std::path::PathBuf::from(&entry.path))
            .collect();
        let _restore = runmat_filesystem::replace_provider(provider);
        let (selected, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
        let input = selected.pin_inputs(inputs).unwrap();
        let selected = selected.pinned(input).unwrap();
        let execution = Rc::new(NativeExecutionService::new(config.clone()).unwrap());
        let runtime = original.runtime.clone().with_execution(execution);
        let options = DurableJobOptions {
            idempotency_key: Some(key.into()),
            retention_millis: MIN_RETENTION_MILLIS,
            resources: template.request.resources.clone(),
            current_folder: None,
            pool: None,
            num_threads: None,
            scheduler: None,
            job_storage_location: None,
            task_hooks: Vec::new(),
        };
        selected
            .run(runtime.scope(async {
                runmat_runtime::execution::submit_job_with_attachment_inputs_in_context(
                    original.call.clone(),
                    options,
                    paths,
                    &runtime,
                )
                .unwrap()
                .await
            }))
            .await
            .unwrap()
            .unwrap()
    }
}

async fn await_hook_job(
    client: &LocalSupervisorClient,
    job: &runmat_execution::JobHandle,
) -> runmat_execution_runner_native::supervisor::JobAttachment {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let observed = client.attach(job.id, 0, 0).await.unwrap();
            if observed.record.state.is_terminal() {
                break observed;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("explicit hook attachment worker did not finish")
}

fn materialized_request(
    call: &DeferredCall,
    outputs: runmat_execution::OutputContract,
    target: runmat_execution_artifact::ProgramTarget,
) -> runmat_execution_artifact::GraphExecutionRequest {
    let (_, request, _) = runmat_vm::materialize_deferred_graph_call(
        call,
        outputs,
        target,
        runmat_execution::value::ValueLimits::default(),
    )
    .unwrap();
    request
}

use super::*;
use runmat_execution::console::{ConsoleCompletion, ConsoleLimits, ConsoleStream};
use runmat_runtime::context::PortableConsoleHost;
use std::rc::Rc;

fn control(native: bool) -> InvocationControl {
    #[cfg(not(target_arch = "wasm32"))]
    if native {
        return InvocationControl::default().force_generic_native();
    }
    let _ = native;
    InvocationControl::default()
}

fn session(native: bool, bytes: u64) -> (RunMatSession, Rc<PortableConsoleHost>) {
    let mut session = RunMatSession::with_options(native, false).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    if native {
        session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
            generic_hot_threshold: 1,
            specialized_hot_threshold: 3,
            deterministic: true,
            ..Default::default()
        });
    }
    let host = Rc::new(
        PortableConsoleHost::new(ConsoleLimits {
            max_records: 20,
            max_text_bytes: bytes,
        })
        .unwrap(),
    );
    session.install_host_service(host.clone());
    (session, host)
}

#[test]
fn original_portable_console_retains_nested_writes_and_original_output_ordinals() {
    let request = request(
        "function [a,b] = outer(); fprintf(1,'first'); inner(); clc; fprintf(1,'last'); a=3; b=7; end\nfunction inner(); fprintf(2,'middle'); end",
        None, 2);
    for native in [false, true] {
        let (mut session, host) = session(native, 100);
        let response = invoke_session(&mut session, &request, &control(native));
        response.validate_against(&request).unwrap();
        assert_eq!(values(response), vec![Value::Num(3.0), Value::Num(7.0)]);
        #[cfg(not(target_arch = "wasm32"))]
        if native {
            assert!(
                session.generic_native_cache_counts().0 > 0,
                "native path must actually compile"
            );
        }
        let transcript = host.finish(true).unwrap();
        transcript.validate().unwrap();
        assert_eq!(transcript.completion(), ConsoleCompletion::Complete);
        assert_eq!(
            transcript
                .records()
                .iter()
                .map(|r| (r.stream, r.text.as_ref()))
                .collect::<Vec<_>>(),
            vec![
                (ConsoleStream::Stdout, "first"),
                (ConsoleStream::Stderr, "middle"),
                (ConsoleStream::ClearScreen, ""),
                (ConsoleStream::Stdout, "last")
            ]
        );
        assert!(block_on(
            session
                .runtime_context()
                .scope(async { runmat_runtime::console::take_thread_buffer() })
        )
        .is_empty());
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn selected_retained_hook_invokes_its_exact_compiler_body_and_task() {
    use runmat_execution::identity::{AttemptId, WorkerId};
    use runmat_execution::{
        Digest, ExecutionScopeId, JobId, PoolBackend, PoolId, ProgramExecutionAssignment, TaskId,
    };
    use runmat_runtime::context::{
        CapturedTaskHookSource, CapturedWorkerAttachments, RuntimeWorkerAttachmentRoot,
        WorkerAttachedFile, WorkerAttachmentInvocation, WorkerTaskHook,
    };

    #[derive(Debug)]
    struct Root {
        dir: tempfile::TempDir,
        files: Vec<WorkerAttachedFile>,
    }
    impl RuntimeWorkerAttachmentRoot for Root {
        fn root(&self) -> &std::path::Path {
            self.dir.path()
        }
        fn top_level_entries(&self) -> &[WorkerAttachedFile] {
            &self.files
        }
    }

    let (mut session, host) = session(false, 1500);
    session.configure_runtime_context();
    let runtime = session.runtime_context().clone();
    let assignment = ProgramExecutionAssignment {
        scope_id: ExecutionScopeId::derive(&[b"scope"]),
        pool_id: PoolId::derive(&[b"pool"]),
        task_id: TaskId::derive(&[b"task"]),
        attempt_id: AttemptId::derive(&[b"attempt"]),
        worker_id: WorkerId::derive(&[b"worker"]),
        backend: PoolBackend::LocalProcesses,
        resources: Default::default(),
    };
    let job = JobId::derive(&[b"job"]);
    let mut sources = Vec::new();
    let mut files = Vec::new();
    let dir = tempfile::tempdir().unwrap();
    for (kind, text) in [
        (WorkerTaskHook::Startup, "function taskStartup(task); current = getCurrentTask(); assert(strcmp(task.ID, current.ID)); assert(strcmp(task.AttemptID, current.AttemptID)); verify_task(task.ID); end\nfunction verify_task(id); fprintf(1, 'startup %s', id); end"),
        (WorkerTaskHook::Finish, "function taskFinish(task); current = getCurrentJob(); fprintf(1, 'finish %s %s', task.ID, current.ID); end"),
    ] {
        let name = kind.file_name();
        let destination = dir.path().join(name);
        std::fs::write(&destination, text).unwrap();
        files.push(WorkerAttachedFile { logical_name: name.into(), destination: destination.clone() });
        sources.push(CapturedTaskHookSource {
            kind,
            logical_name: name.into(),
            content_digest: Digest::sha256(text.as_bytes()),
            text: text.into(),
        });
        std::fs::write(destination, "error('Fixture:NeverReopen', 'live replacement');").unwrap();
    }
    let invocation = WorkerAttachmentInvocation::new(Some(assignment.clone()), Some(job)).unwrap();
    let root = Rc::new(Root { dir, files });
    assert!(
        CapturedWorkerAttachments::from_certified_graph_hook_inventory(
            invocation.clone(),
            root.clone(),
            vec![sources[0].clone()]
        )
        .is_err(),
        "a listed finish hook cannot be left out of a complete manifest"
    );
    let attachments =
        CapturedWorkerAttachments::from_certified_graph_hook_inventory(invocation, root, sources)
            .unwrap();
    let _assignment = runtime.enter_execution_assignment(Some(assignment.clone()));
    let _job = runtime.enter_execution_job(Some(job));
    assert!(runtime
        .resolve_certified_attached_task_hook(WorkerTaskHook::Startup)
        .is_err());
    let receipt = runtime.enter_worker_attachments(Some(Rc::new(attachments)));
    let selected = runtime
        .resolve_certified_attached_task_hook(WorkerTaskHook::Startup)
        .unwrap()
        .expect("the current manifest contains the captured startup");
    let startup =
        block_on(session.prepare_selected_attached_worker_task_hook(&runtime, selected)).unwrap();
    let replacement = runtime.clone().with_cancellation_token(Default::default());
    assert!(block_on(startup.invoke(&replacement)).is_err());
    let startup =
        block_on(session.prepare_attached_worker_task_hook(&runtime, WorkerTaskHook::Startup))
            .unwrap();
    let finish =
        block_on(session.prepare_attached_worker_task_hook(&runtime, WorkerTaskHook::Finish))
            .unwrap();
    block_on(startup.invoke(&runtime)).unwrap();
    block_on(finish.invoke(&runtime)).unwrap();
    let unretired =
        block_on(session.prepare_attached_worker_task_hook(&runtime, WorkerTaskHook::Finish))
            .unwrap();
    drop(receipt);
    assert!(runtime
        .resolve_certified_attached_task_hook(WorkerTaskHook::Finish)
        .is_err());
    assert!(block_on(unretired.invoke(&runtime)).is_err());
    let transcript = host.finish(true).unwrap();
    assert_eq!(
        transcript
            .records()
            .iter()
            .map(|r| r.text.as_ref())
            .collect::<Vec<_>>(),
        [
            format!("startup {}", assignment.task_id),
            format!("finish {} {job}", assignment.task_id),
        ]
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires Linux openat2 and a nodev /dev/shm filesystem"]
fn selected_shared_hook_uses_captured_text_and_keeps_finite_compilation_gated() {
    use runmat_execution::{
        identity::{AttemptId, WorkerId},
        Digest, ExecutionScopeId, JobId, PoolBackend, PoolId, ProgramExecutionAssignment, TaskId,
    };
    use runmat_filesystem::{ConfinedNativeReadRoot, FsBoundedInput, FsResourceLease};
    use runmat_runtime::context::{
        host_effect::ManagedHostEffectLedger, CapturedWorkerAttachments, ParallelCapability,
        RuntimeParallelResources, RuntimeParallelService, SelectedWorkerSharedRoots,
        WorkerSharedReadGrant, WorkerSharedReadRoot, WorkerTaskHook,
    };
    use std::{fs, io, sync::Arc};

    struct Root(ConfinedNativeReadRoot);
    impl WorkerSharedReadRoot for Root {
        fn resource_lease(&self) -> Arc<dyn FsResourceLease> {
            self.0.resource_lease()
        }
        fn open_relative(&self, relative: &str) -> io::Result<Option<FsBoundedInput>> {
            self.0.open_relative(relative)
        }
    }
    struct Parallel(ManagedHostEffectLedger);
    impl RuntimeParallelService for Parallel {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    let (mut session, host) = session(false, 1500);
    session.configure_runtime_context();
    let runtime = session.runtime_context().clone();
    let assignment = ProgramExecutionAssignment {
        scope_id: ExecutionScopeId::derive(&[b"shared scope"]),
        pool_id: PoolId::derive(&[b"shared pool"]),
        task_id: TaskId::derive(&[b"shared task"]),
        attempt_id: AttemptId::derive(&[b"shared attempt"]),
        worker_id: WorkerId::derive(&[b"shared worker"]),
        backend: PoolBackend::LocalProcesses,
        resources: Default::default(),
    };
    let job = JobId::derive(&[b"shared job"]);
    let _assignment = runtime.enter_execution_assignment(Some(assignment.clone()));
    let job_guard = runtime.enter_execution_job(Some(job));
    let _inventory = runtime.enter_worker_attachments(Some(Rc::new(
        CapturedWorkerAttachments::from_certified_empty_graph_hook_inventory(
            assignment.clone(),
            job,
        )
        .unwrap(),
    )));
    let root_dir = tempfile::tempdir_in("/dev/shm").unwrap();
    let path = root_dir.path().join(WorkerTaskHook::Startup.file_name());
    let original = "function taskStartup(task); fprintf(1, 'shared %s', task.ID); end";
    fs::write(&path, original).unwrap();
    let lifetime = Arc::new(());
    let root = Rc::new(Root(
        ConfinedNativeReadRoot::from_preopened_managed(
            fs::File::open(root_dir.path()).unwrap(),
            Arc::downgrade(&lifetime),
        )
        .unwrap(),
    ));
    let grant_id = Digest::sha256(b"named shared root");
    let grants =
        || vec![WorkerSharedReadGrant::from_configured_host(grant_id, root.clone()).unwrap()];

    let ledger = ManagedHostEffectLedger::new(4096);
    let finite = runtime.clone().with_service_ports(
        runtime
            .service_ports()
            .clone()
            .with_parallel(Rc::new(Parallel(ledger.clone()))),
    );
    let finite_roots = SelectedWorkerSharedRoots::bind(
        &finite,
        &job_guard,
        assignment.clone(),
        job,
        &[grant_id],
        grants(),
    )
    .unwrap();
    let finite_source = finite_roots
        .capture_task_hook(WorkerTaskHook::Startup)
        .unwrap()
        .unwrap();
    assert_eq!(finite_source.source(&finite).unwrap(), original);
    let denied = block_on(session.prepare_selected_shared_worker_task_hook(&finite, finite_source))
        .err()
        .expect("bounded file capture does not grant compiler workspace");
    let crate::RunError::Runtime(denied) = denied else {
        panic!("expected typed resource denial")
    };
    assert_eq!(
        denied.identifier.as_deref(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let ordinary_roots = SelectedWorkerSharedRoots::bind(
        &runtime,
        &job_guard,
        assignment.clone(),
        job,
        &[grant_id],
        grants(),
    )
    .unwrap();
    let capture = ordinary_roots
        .capture_task_hook(WorkerTaskHook::Startup)
        .unwrap()
        .unwrap();
    assert_eq!(capture.source_digest(), Digest::sha256(original.as_bytes()));
    fs::rename(&path, root_dir.path().join("original.m")).unwrap();
    fs::write(&path, "error('Fixture:NeverReopen', 'live replacement');").unwrap();
    let compiled =
        block_on(session.prepare_selected_shared_worker_task_hook(&runtime, capture)).unwrap();
    block_on(compiled.invoke(&runtime)).unwrap();
    let transcript = host.finish(true).unwrap();
    assert_eq!(
        transcript
            .records()
            .iter()
            .map(|r| r.text.as_ref())
            .collect::<Vec<_>>(),
        [format!("shared {}", assignment.task_id)],
    );
}

#[test]
fn caught_capture_overflow_cannot_return_portable_success() {
    let request = request(
        "function y = outer(); try; fprintf(1,'too much'); catch; end; y=7; end",
        None,
        1,
    );
    for native in [false, true] {
        let (mut session, host) = session(native, 2);
        let response = invoke_session(&mut session, &request, &control(native));
        assert!(
            matches!(response, ProgramExecutionResponse::Failure { message } if message.contains("console UTF-8 bytes"))
        );
        assert!(matches!(
            host.finish(true).unwrap().completion(),
            ConsoleCompletion::Rejected { .. }
        ));
    }
}

#[test]
fn portable_input_fails_explicitly_after_preserving_the_emitted_prefix() {
    let request = request(
        "function y = outer(); fprintf(1,'before input'); y=input('prompt','s'); end",
        None,
        1,
    );
    let (mut session, host) = session(false, 100);
    let response = invoke_session(&mut session, &request, &InvocationControl::default());
    assert!(
        matches!(response, ProgramExecutionResponse::Failure { message } if message.contains("portable execution does not permit interactive input"))
    );
    let transcript = host.finish(false).unwrap();
    assert_eq!(transcript.completion(), ConsoleCompletion::Interrupted);
    assert_eq!(transcript.records()[0].text.as_ref(), "before input");
}

#[test]
fn original_capture_controls_bind_request_identity_and_cold_parts() {
    let mut original = request("function y=outer(); y=7; end", None, 1);
    let disabled = original.canonical_digest().unwrap();
    original.console = Some(ConsoleLimits {
        max_records: 20,
        max_text_bytes: 100,
    });
    original.validate_for_portable_host().unwrap();
    let digest = original.canonical_digest().unwrap();
    assert_ne!(disabled, digest);
    assert_eq!(digest, original.as_borrowed().canonical_digest().unwrap());
    assert_eq!(
        serde_json::to_vec(&original).unwrap(),
        serde_json::to_vec(&original.as_borrowed()).unwrap()
    );
    let cold: ProgramExecutionRequest =
        serde_json::from_slice(&serde_json::to_vec(&original).unwrap()).unwrap();
    assert_eq!(cold.canonical_digest().unwrap(), digest);
    let descriptor = runmat_execution_artifact::ProgramExecutionDescriptor {
        session: runmat_execution::InvocationSession::Full,
        schema_version: original.schema_version,
        recipe: original.recipe.clone(),
        artifact: original.artifact.clone(),
        callable: original.callable.clone(),
        requested_outputs: original.requested_outputs,
        environment: original.environment.clone(),
        console: original.console,
    };
    let rebuilt = ProgramExecutionRequest::from_parts(
        descriptor,
        runmat_execution_artifact::ProgramExecutionInputs {
            schema_version: runmat_execution_artifact::PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
            context: original.context.clone(),
            objects: Vec::new(),
            arguments: original.arguments.clone(),
        },
    )
    .unwrap();
    assert_eq!(rebuilt.canonical_digest().unwrap(), digest);
    original.console.as_mut().unwrap().max_text_bytes += 1;
    assert_ne!(original.canonical_digest().unwrap(), digest);
}

#[test]
fn ordinary_executable_invocation_rejects_sealed_host_without_running_source() {
    let original = request("function y=outer(); y=7; end", None, 1);
    let envelope = original.artifact.executable_unit().unwrap().unwrap();
    let unit = crate::ExecutableUnit::from_portable_envelope(&envelope).unwrap();
    for native in [false, true] {
        let (mut session, host) = session(native, 100);
        host.finish(true).unwrap();
        let result = block_on(session.invoke_executable(
            &unit,
            crate::ProcedureInvocation {
                target: crate::ProcedureTarget::SemanticFunction(
                    envelope.manifest.identity.entrypoint_function.unwrap(),
                ),
                arguments: crate::ProcedureArguments::Source(Vec::new()),
                requested_outputs: 1,
            },
            &control(native),
        ));
        assert!(result.is_err());
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(session.generic_native_cache_counts().0, 0);
    }
}

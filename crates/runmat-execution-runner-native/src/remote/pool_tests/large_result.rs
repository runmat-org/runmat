use runmat_execution_artifact::{ProgramExecutionObject, ProgramExecutionResponse};

use super::*;

const RUN: &str = "run-large-result";
const MATRIX: &str = "function y = answer(); y = reshape((1:4e5)/7, 1000, 400); end\n";

/// Run `MATRIX` as one task of a worker, and return its report and the objects it names.
async fn run_on_worker(
    task_id: TaskId,
    memory_bytes: u64,
) -> (AttemptReport, Vec<ProgramExecutionObject>) {
    let _gc = runmat_gc::gc_test_guard();
    let CertifiedKey { cert, signing_key } =
        generate_simple_self_signed(vec!["runmat.execution".into()]).unwrap();
    let certificate_der = cert.der().to_vec();
    let listener = QuicOverlayListener::bind(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        vec![certificate_der.clone()],
        signing_key.serialize_der(),
        FrameLimits::default(),
    )
    .unwrap();
    let authority = listener.local_addr().unwrap();
    let mut resources = request();
    resources.memory_bytes = memory_bytes;
    resources.scratch_bytes = 64 * 1024 * 1024;
    resources.max_artifact_bytes = 64 * 1024 * 1024;
    resources.max_egress_bytes = 64 * 1024 * 1024;
    let mut capacity = inventory(1_000);
    capacity.memory_bytes = capacity.memory_bytes.max(memory_bytes);
    capacity.scratch_bytes = capacity.scratch_bytes.max(resources.scratch_bytes);
    let scope_id = ExecutionScopeId::derive(&[b"large-result-scope"]);
    let pool_id = PoolId::derive(&[b"large-result-pool"]);
    let worker = WorkerSpec {
        id: WorkerId::derive(&[b"large-result-worker"]),
        pool_id,
        resources: capacity,
        host: host_inventory(),
    };
    let (mut program, artifact_id, bundle) = executable_bundle_of(MATRIX).await;
    let scheduling = runmat_execution_runner::AttemptRequest {
        id: runmat_execution::identity::AttemptId::derive(&[b"large-result-attempt"]),
        task_id,
        scope_id,
        worker_id: worker.id,
        ordinal: 1,
        driver_fence: 9,
        resource_assignment: Default::default(),
        task: TaskRequest {
            controls: runmat_execution::ProgramInvocationControls::full(),
            console: None,
            environment: runmat_execution::EnvironmentSnapshot::default(),
            id: task_id,
            scope_id,
            pool_id,
            schema_version: runmat_execution::task::TASK_REQUEST_SCHEMA_VERSION,
            executable: runmat_execution::TaskExecutableIdentity::ProgramArtifact(artifact_id),
            callable: Callable::for_program("remote-test", &program.callable),
            invocation_context: ProgramInvocationContext::Direct,
            inputs: Vec::new(),
            outputs: OutputContract {
                requested_outputs: 1,
                owned_work: None,
            },
            resources,
            host: host_requirement(),
            retry: RetryPolicy::Never,
            deadline_unix_millis: None,
        },
    };
    program.assignment = Some(runmat_execution::ProgramExecutionAssignment {
        scope_id,
        pool_id,
        task_id,
        attempt_id: scheduling.id,
        worker_id: worker.id,
        backend: runmat_execution::PoolBackend::Remote,
        resources: scheduling.resource_assignment.clone(),
    });
    let run_key =
        runmat_execution_artifact::encryption::RunKeyMaterial::from_entropy([5; 32]).unwrap();
    let server = run_remote_worker_quic(RemoteWorkerQuicRequest {
        listener,
        run_identity: RUN.into(),
        worker: worker.clone(),
        driver_fence: 9,
        session_id: [7; 16],
        run_key: run_key.clone(),
        limits: FrameLimits::default(),
    });
    let client = async {
        let channel = QuicRemoteWorkerChannel::connect(
            super::super::RemoteWorkerChannelConfig {
                run_identity: RUN.into(),
                node_identity: "node-quic".into(),
                worker: worker.clone(),
                driver_fence: 9,
                session_id: [7; 16],
                run_key,
                limits: FrameLimits::default(),
            },
            &PinnedQuicEndpoint {
                authority,
                server_name: "runmat.execution".into(),
                certificate_der,
            },
        )
        .await
        .unwrap();
        channel
            .install_bundle(Digest::sha256(&bundle), &bundle)
            .await
            .unwrap();
        let report = channel
            .execute(RemoteAttempt {
                scheduling,
                program: super::super::RemoteAttemptProgram::Direct(Box::new(program)),
            })
            .await
            .unwrap();
        let mut objects = Vec::new();
        if let AttemptReport::Succeeded { result } = &report {
            for reference in result.result_objects() {
                objects.push(ProgramExecutionObject {
                    reference: reference.clone(),
                    bytes: channel.download_object(reference.clone()).await.unwrap(),
                });
            }
        }
        channel.drain().await.unwrap();
        (report, objects)
    };
    let (server_result, reported) = tokio::join!(server, client);
    server_result.expect("remote worker retired successfully");
    reported
}

#[tokio::test]
async fn the_program_of_a_run_returns_a_large_matrix_from_its_worker() {
    let root = crate::remote::pool_tasks::root_task_id(RUN);
    let (report, pieces) = run_on_worker(root, 64 * 1024 * 1024).await;
    let AttemptReport::Succeeded {
        result:
            AttemptSuccess::Values {
                outputs,
                result_objects,
                ..
            },
    } = report
    else {
        panic!("unexpected report: {report:?}");
    };
    let response = ProgramExecutionResponse::ExternalizedSuccess {
        outputs,
        result_objects,
    };
    assert!(response.is_large_result());
    let ProgramExecutionResponse::Success { outputs } =
        response.restore_large_result(pieces).unwrap()
    else {
        panic!("the values are not in place");
    };
    let ValuePayload::Inline(value) = &outputs[0] else {
        panic!("the value is not in place");
    };
    let InlineValue::Dense(value) = value.as_ref() else {
        panic!("the value is not a matrix");
    };
    assert_eq!(value.shape, [1000, 400]);
    for (index, bytes) in value.little_endian_data.chunks_exact(8).enumerate() {
        let number = f64::from_le_bytes(bytes.try_into().unwrap());
        assert_eq!(number, (index + 1) as f64 / 7.0);
    }
}

#[tokio::test]
async fn a_worker_names_the_size_of_a_result_beyond_its_memory() {
    let root = crate::remote::pool_tasks::root_task_id(RUN);
    let (report, _) = run_on_worker(root, 2_000_000).await;
    let AttemptReport::Failed { message, .. } = report else {
        panic!("unexpected report: {report:?}");
    };
    assert_eq!(
        message,
        "The run had to store a result of 3.2 MB, which is more than the 2.0 MB of memory it was given, so it was ended. Return less data."
    );
}

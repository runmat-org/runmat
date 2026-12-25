//! A worker's late proof that its attempt is over must not change what the attempt answered.
use super::*;

/// Answers at once with its report. Its proof that the attempt is over is missing for the first
/// `unanswered` queries, as from a worker on a loaded machine.
struct LateProofWorker {
    original: FailingRouteWorker,
    failure: Option<runmat_execution::ProgramRuntimeFailure>,
    unanswered: AtomicUsize,
}

#[async_trait]
impl RemoteWorkerChannel for LateProofWorker {
    async fn authenticated_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<Option<super::super::AuthenticatedPhysicalRetirement>> {
        let missing = self
            .unanswered
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        if missing {
            return Ok(None);
        }
        self.original
            .authenticated_physical_retirement(request)
            .await
    }
    async fn acknowledge_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<()> {
        self.original.acknowledge_physical_retirement(request).await
    }
    fn node_identity(&self) -> &str {
        self.original.node_identity()
    }
    fn worker(&self) -> &WorkerSpec {
        self.original.worker()
    }
    async fn describe_worker(&self) -> NativeExecutionResult<WorkerSpec> {
        self.original.describe_worker().await
    }
    async fn install_bundle(
        &self,
        digest: Digest,
        bytes: &[u8],
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        self.original.install_bundle(digest, bytes).await
    }
    async fn activate_bundle(&self, digest: Digest) -> NativeExecutionResult<RemoteBundleReceipt> {
        self.original.activate_bundle(digest).await
    }
    async fn transfer_value(
        &self,
        reference: runmat_execution::value::ValueRef,
        encoded: &[u8],
    ) -> NativeExecutionResult<super::super::RemoteValueReceipt> {
        self.original.transfer_value(reference, encoded).await
    }
    async fn cancel(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
        reason: runmat_execution::CancellationReason,
    ) -> NativeExecutionResult<()> {
        self.original.cancel(request, reason).await
    }
    async fn drain(&self) -> NativeExecutionResult<()> {
        self.original.drain().await
    }
    async fn execute(&self, attempt: RemoteAttempt) -> NativeExecutionResult<AttemptReport> {
        match &self.failure {
            Some(failure) => Ok(AttemptReport::RuntimeFailed {
                failure: failure.clone(),
            }),
            None => self.original.execute(attempt).await,
        }
    }
}

/// Runs one task on one worker whose proof is missing for `unanswered` queries.
async fn answer_with_late_proof(
    name: &str,
    unanswered: usize,
    failure: Option<runmat_execution::ProgramRuntimeFailure>,
) -> (
    Result<(), NativeProgramFailure>,
    runmat_execution_runner::pool::WorkerLifecycle,
    bool,
) {
    let scope = ExecutionScopeId::derive(&[b"late-proof", name.as_bytes()]);
    let pool_id = PoolId::derive(&[scope.bytes()]);
    let bundle = Arc::new(executable_bundle().await.2);
    let pool = RemotePoolDriver::new(
        scope,
        PoolSpec {
            id: pool_id,
            min_workers: 1,
            max_workers: 1,
            max_in_flight: 1,
            resource_limit: inventory(1_000),
        },
        29,
        bundle.as_ref().clone(),
    )
    .unwrap();
    let worker_id = WorkerId::derive(&[scope.bytes(), b"worker"]);
    pool.add_worker(Arc::new(LateProofWorker {
        original: FailingRouteWorker {
            spec: WorkerSpec {
                host: crate::test_support::host_inventory(),
                id: worker_id,
                pool_id,
                resources: inventory(1_000),
            },
            bundle,
            fail_execute: false,
            fail_drain: false,
        },
        failure,
        unanswered: AtomicUsize::new(unanswered),
    }))
    .await
    .unwrap();
    let (program, artifact_id) = program().await;
    let task_id = TaskId::derive(&[scope.bytes(), b"task"]);
    let completion = pool
        .submit(submission(scope, pool_id, task_id, artifact_id), program)
        .unwrap();
    let answer = tokio::time::timeout(Duration::from_secs(20), completion.wait())
        .await
        .expect("the task answers")
        .map(|_| ());
    let lifecycle = pool.snapshot().pools[&pool_id].workers[&worker_id].lifecycle;
    let routed = pool.channels.read().await.contains_key(&worker_id);
    (answer, lifecycle, routed)
}

fn authored_failure() -> runmat_execution::ProgramRuntimeFailure {
    runmat_execution::ProgramRuntimeFailure {
        message: "the study's own error".into(),
        identifier: Some("RunMat:test:Authored".into()),
        span: None,
        builtin: None,
        task_id: None,
        call_frames: Vec::new(),
        call_frames_elided: 0,
        call_stack: Vec::new(),
        phase: Some("execute".into()),
    }
}

#[tokio::test]
async fn a_finished_result_survives_a_late_proof_of_its_end() {
    for (name, unanswered) in [("prompt", 0), ("late", 150)] {
        let (answer, lifecycle, routed) = answer_with_late_proof(name, unanswered, None).await;
        assert!(
            answer.is_ok(),
            "{name}: {answer:?}, worker {lifecycle:?}, connected {routed}"
        );
    }
}

#[tokio::test]
async fn an_authored_error_survives_a_late_proof_of_its_end() {
    for (name, unanswered) in [("prompt-error", 0), ("late-error", 150)] {
        let (answer, lifecycle, routed) =
            answer_with_late_proof(name, unanswered, Some(authored_failure())).await;
        assert!(
            matches!(&answer, Err(NativeProgramFailure::Runtime(failure)) if *failure == authored_failure()),
            "{name}: {answer:?}, worker {lifecycle:?}, connected {routed}"
        );
    }
}

//! A worker's late proof that its attempt is over must not change what the attempt answered.
//! It only keeps new work away from that worker.
use super::*;
use runmat_execution_runner::pool::WorkerLifecycle;
use std::sync::atomic::AtomicBool;

#[derive(Clone)]
enum Answer {
    Original,
    OwnError,
    Infrastructure,
    Ranks,
    UntilCancelled,
}

/// What the worker says when it is asked whether its attempt is over.
#[derive(Clone, Copy)]
enum Proof {
    Prompt,
    /// Missing until the test sets `over`.
    Late,
    OtherAttempt,
    QueryFails,
    /// Missing at first, then wrong from the moment the test sets `over`.
    LateOtherAttempt,
    /// Missing at first, then every query fails once the test sets `over`.
    LateQueryFails,
    /// Like `Late`, but the worker never confirms that its capacity is free.
    LateUnconfirmed,
}

struct LateProofWorker {
    original: Arc<dyn RemoteWorkerChannel>,
    answer: Answer,
    proof: Proof,
    over: AtomicBool,
    executions: AtomicUsize,
    acknowledgements: AtomicUsize,
    cancelled: Notify,
    /// The worker's software readiness is known.
    ready: AtomicBool,
}

#[async_trait]
impl RemoteWorkerChannel for LateProofWorker {
    no_worker_requests!(except capabilities);

    async fn authenticated_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<Option<super::super::AuthenticatedPhysicalRetirement>> {
        match self.proof {
            Proof::Late
            | Proof::LateOtherAttempt
            | Proof::LateQueryFails
            | Proof::LateUnconfirmed
                if !self.over.load(Ordering::Acquire) =>
            {
                Ok(None)
            }
            Proof::Prompt | Proof::Late | Proof::LateUnconfirmed => {
                self.original
                    .authenticated_physical_retirement(request)
                    .await
            }
            Proof::OtherAttempt | Proof::LateOtherAttempt => {
                let mut other = request.clone();
                other.ordinal += 1;
                Ok(Some(super::super::AuthenticatedPhysicalRetirement::issue(
                    other,
                )))
            }
            Proof::QueryFails | Proof::LateQueryFails => Err(
                crate::NativeExecutionError::Protocol("fixture query failed".into()),
            ),
        }
    }
    async fn acknowledge_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<()> {
        self.acknowledgements.fetch_add(1, Ordering::AcqRel);
        if matches!(self.proof, Proof::LateUnconfirmed) {
            return Err(crate::NativeExecutionError::Protocol(
                "fixture confirmation failed".into(),
            ));
        }
        self.original.acknowledge_physical_retirement(request).await
    }
    fn verified_software_capabilities(&self) -> Option<BTreeSet<Capability>> {
        self.ready
            .load(Ordering::Acquire)
            .then(super::super::worker_protocol::software_capabilities)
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
        self.cancelled.notify_one();
        self.original.cancel(request, reason).await
    }
    async fn drain(&self) -> NativeExecutionResult<()> {
        self.original.drain().await
    }
    async fn download_object(
        &self,
        reference: runmat_execution::value::ValueRef,
    ) -> NativeExecutionResult<Vec<u8>> {
        self.original.download_object(reference).await
    }
    async fn execute_observed(
        &self,
        attempt: RemoteAttempt,
        _: Option<runmat_execution::console::ConsoleBudget>,
    ) -> NativeExecutionResult<runmat_execution_runner::port::BackendReport> {
        self.executions.fetch_add(1, Ordering::AcqRel);
        let request = attempt.scheduling.clone();
        let report = match self.answer {
            Answer::Original => self.original.execute(attempt).await?,
            Answer::OwnError => AttemptReport::RuntimeFailed {
                failure: own_error(),
            },
            Answer::Infrastructure => AttemptReport::Failed {
                kind: runmat_execution_runner::AttemptFailureKind::Infrastructure,
                message: "fixture infrastructure failed".into(),
            },
            Answer::Ranks => AttemptReport::Succeeded {
                result: AttemptSuccess::Spmd {
                    outputs: vec![None],
                },
            },
            Answer::UntilCancelled => {
                self.cancelled.notified().await;
                AttemptReport::Cancelled
            }
        };
        Ok(runmat_execution_runner::port::BackendReport::for_request(
            &request, report,
        ))
    }
}

fn own_error() -> runmat_execution::ProgramRuntimeFailure {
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

fn is_own_error<T>(answer: &Result<T, NativeProgramFailure>) -> bool {
    matches!(answer, Err(NativeProgramFailure::Runtime(failure)) if *failure == own_error())
}

fn wrap(
    original: Arc<dyn RemoteWorkerChannel>,
    answer: Answer,
    proof: Proof,
) -> Arc<LateProofWorker> {
    Arc::new(LateProofWorker {
        original,
        answer,
        proof,
        over: AtomicBool::new(false),
        executions: AtomicUsize::new(0),
        acknowledgements: AtomicUsize::new(0),
        cancelled: Notify::new(),
        ready: AtomicBool::new(false),
    })
}

struct Bench {
    scope: ExecutionScopeId,
    pool_id: PoolId,
    pool: Arc<RemotePoolDriver>,
    worker: Arc<LateProofWorker>,
}

impl Bench {
    async fn new(name: &str, answer: Answer, proof: Proof) -> Self {
        Self::with(name, answer, proof, None, plain_worker).await
    }

    /// The pool gives a worker up after `wait` instead of the usual time.
    async fn waiting(name: &str, proof: Proof, wait: Duration) -> Self {
        Self::with(name, Answer::Original, proof, Some(wait), plain_worker).await
    }

    async fn with(
        name: &str,
        answer: Answer,
        proof: Proof,
        wait: Option<Duration>,
        original: impl FnOnce(WorkerSpec, Arc<Vec<u8>>) -> Arc<dyn RemoteWorkerChannel>,
    ) -> Self {
        let scope = ExecutionScopeId::derive(&[b"late-proof", name.as_bytes()]);
        let pool_id = PoolId::derive(&[scope.bytes()]);
        let bundle = Arc::new(executable_bundle().await.2);
        let mut pool = RemotePoolDriver::new(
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
        if let Some(wait) = wait {
            Arc::get_mut(&mut pool)
                .expect("nothing uses the new pool yet")
                .late_retirement_wait = wait;
        }
        let spec = worker_spec(scope, pool_id, b"worker");
        let worker = wrap(original(spec, bundle), answer, proof);
        pool.add_worker(worker.clone()).await.unwrap();
        Self {
            scope,
            pool_id,
            pool,
            worker,
        }
    }

    async fn submit(&self, task: &str, retry: RetryPolicy) -> super::super::RemoteTaskCompletion {
        self.try_submit(task, retry).await.unwrap()
    }

    async fn try_submit(
        &self,
        task: &str,
        retry: RetryPolicy,
    ) -> NativeExecutionResult<super::super::RemoteTaskCompletion> {
        let (program, artifact_id) = program().await;
        let task_id = TaskId::derive(&[self.scope.bytes(), task.as_bytes()]);
        let mut submission = submission(self.scope, self.pool_id, task_id, artifact_id);
        submission.request.retry = retry;
        self.pool.submit(submission, program)
    }

    fn lifecycle(&self) -> WorkerLifecycle {
        self.pool.snapshot().pools[&self.pool_id].workers[&self.worker.worker().id].lifecycle
    }

    fn executions(&self) -> usize {
        self.worker.executions.load(Ordering::Acquire)
    }

    fn prove(&self) {
        self.worker.over.store(true, Ordering::Release);
    }

    async fn until(&self, lifecycle: WorkerLifecycle) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while self.lifecycle() != lifecycle {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("the worker becomes {lifecycle:?}"));
    }

    /// The worker is lost and can't come back. A new task is refused while no worker is left;
    /// the one that waited runs on a new worker.
    async fn is_replaced(&self, waiting: super::super::RemoteTaskCompletion, reason: &str) {
        self.until(WorkerLifecycle::Lost).await;
        let id = self.worker.worker().id;
        assert!(!self.pool.keeps_worker(id).await);
        let reconnect = self.pool.may_reconnect(id).unwrap_err().to_string();
        assert!(reconnect.contains(reason), "{reconnect}");
        let refused = self.pool.add_worker(self.worker.clone()).await;
        let refused = refused.unwrap_err().to_string();
        assert!(refused.contains(reason), "{refused}");

        let Err(refused) = self.try_submit("too late", RetryPolicy::Never).await else {
            panic!("a pool without a worker accepts no task");
        };
        assert!(
            refused.to_string().contains("worker"),
            "the error names the missing worker: {refused}"
        );
        let spec = worker_spec(self.scope, self.pool_id, b"new worker");
        let bundle = Arc::new(executable_bundle().await.2);
        let new = wrap(plain_worker(spec, bundle), Answer::Original, Proof::Prompt);
        self.pool.add_worker(new.clone()).await.unwrap();
        answer(waiting).await.unwrap();
        assert_eq!(new.executions.load(Ordering::Acquire), 1);
        assert_eq!(self.executions(), 1, "the lost worker gets nothing more");
    }
}

fn plain_worker(spec: WorkerSpec, bundle: Arc<Vec<u8>>) -> Arc<dyn RemoteWorkerChannel> {
    Arc::new(FailingRouteWorker {
        spec,
        bundle,
        fail_execute: false,
        fail_drain: false,
    })
}

fn worker_spec(scope: ExecutionScopeId, pool_id: PoolId, name: &[u8]) -> WorkerSpec {
    WorkerSpec {
        host: crate::test_support::host_inventory(),
        id: WorkerId::derive(&[scope.bytes(), name]),
        pool_id,
        resources: inventory(1_000),
    }
}

async fn answer(
    completion: super::super::RemoteTaskCompletion,
) -> Result<AttemptSuccess, NativeProgramFailure> {
    tokio::time::timeout(Duration::from_secs(20), completion.wait())
        .await
        .expect("the task answers")
}

#[tokio::test]
async fn a_finished_result_and_an_own_error_survive_a_late_proof() {
    for (name, kind) in [("result", Answer::Original), ("error", Answer::OwnError)] {
        for (when, proof) in [("prompt", Proof::Prompt), ("late", Proof::Late)] {
            let bench = Bench::new(&format!("{name}-{when}"), kind.clone(), proof).await;
            let completion = bench.submit("task", RetryPolicy::Never).await;
            let answer = answer(completion).await;
            match kind {
                Answer::OwnError => assert!(is_own_error(&answer), "{name}, {when}: {answer:?}"),
                _ => assert!(answer.is_ok(), "{name}, {when}: {answer:?}"),
            }
            if matches!(proof, Proof::Late) {
                assert_eq!(bench.lifecycle(), WorkerLifecycle::Draining, "{name}");
                assert_eq!(bench.worker.acknowledgements.load(Ordering::Acquire), 0);
                bench.prove();
            }
            bench.until(WorkerLifecycle::Ready).await;
            assert_eq!(bench.worker.acknowledgements.load(Ordering::Acquire), 1);
        }
    }
}

#[tokio::test]
async fn a_worker_without_its_proof_gets_no_new_work() {
    let bench = Bench::new("next-task", Answer::Original, Proof::Late).await;
    answer(bench.submit("first", RetryPolicy::Never).await)
        .await
        .unwrap();
    let second = bench.submit("second", RetryPolicy::Never).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(bench.executions(), 1, "the second task waits for the proof");
    bench.prove();
    answer(second).await.unwrap();
    assert_eq!(bench.executions(), 2);
}

#[tokio::test]
async fn a_retry_on_the_same_worker_waits_for_the_proof() {
    let bench = Bench::new("retry", Answer::Infrastructure, Proof::Late).await;
    let completion = bench
        .submit(
            "task",
            RetryPolicy::ExplicitlyIdempotent { max_attempts: 2 },
        )
        .await;
    tokio::time::sleep(Duration::from_millis(2_000)).await;
    assert_eq!(bench.executions(), 1, "the retry waits for the proof");
    assert_eq!(bench.lifecycle(), WorkerLifecycle::Draining);
    bench.prove();
    let answer = answer(completion).await;
    assert!(
        matches!(&answer, Err(NativeProgramFailure::Infrastructure(message)) if message.contains("fixture infrastructure failed")),
        "{answer:?}"
    );
    assert_eq!(bench.executions(), 2);
}

#[tokio::test]
async fn a_wrong_proof_and_a_failed_query_stay_strict() {
    for (name, proof, expected) in [
        ("other", Proof::OtherAttempt, "belongs to another attempt"),
        ("query", Proof::QueryFails, "fixture query failed"),
    ] {
        let bench = Bench::new(name, Answer::Original, proof).await;
        let answer = answer(bench.submit("task", RetryPolicy::Never).await).await;
        assert!(
            matches!(&answer, Err(NativeProgramFailure::WorkerLost(message)) if message.contains(expected)),
            "{name}: {answer:?}"
        );
        assert_eq!(bench.lifecycle(), WorkerLifecycle::Lost, "{name}");
    }
}

#[tokio::test]
async fn a_worker_that_never_proves_its_end_is_lost_and_the_answer_stays() {
    let bench = Bench::waiting("never", Proof::Late, Duration::from_secs(2)).await;
    answer(bench.submit("task", RetryPolicy::Never).await)
        .await
        .unwrap();
    let waiting = bench.submit("next", RetryPolicy::Never).await;
    assert_eq!(bench.lifecycle(), WorkerLifecycle::Draining);
    bench
        .is_replaced(waiting, "no retirement proof within 2s")
        .await;
}

#[tokio::test]
async fn a_wrong_proof_after_the_answer_loses_the_worker_at_once() {
    // The usual wait: only the wrong proof can end it within this test.
    let bench = Bench::new("late-other", Answer::Original, Proof::LateOtherAttempt).await;
    answer(bench.submit("task", RetryPolicy::Never).await)
        .await
        .unwrap();
    let waiting = bench.submit("next", RetryPolicy::Never).await;
    bench.prove();
    bench
        .is_replaced(waiting, "belongs to another attempt")
        .await;
}

#[tokio::test]
async fn failing_queries_and_confirmations_after_the_answer_come_to_an_end() {
    for (name, proof, reason) in [
        ("query", Proof::LateQueryFails, "fixture query failed"),
        (
            "confirmation",
            Proof::LateUnconfirmed,
            "fixture confirmation failed",
        ),
    ] {
        let bench = Bench::waiting(name, proof, Duration::from_secs(2)).await;
        answer(bench.submit("task", RetryPolicy::Never).await)
            .await
            .unwrap();
        let waiting = bench.submit("next", RetryPolicy::Never).await;
        bench.prove();
        bench.is_replaced(waiting, reason).await;
    }
}

#[tokio::test]
async fn a_task_submitted_after_the_pool_was_refreshed_waits_for_the_proof() {
    let bench = Bench::new("refresh", Answer::Original, Proof::Late).await;
    answer(bench.submit("first", RetryPolicy::Never).await)
        .await
        .unwrap();
    bench.pool.refresh_pool_state().unwrap();
    let second = bench.submit("second", RetryPolicy::Never).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(bench.executions(), 1, "the second task waits for the proof");
    bench.prove();
    answer(second).await.unwrap();
    assert_eq!(bench.executions(), 2);
}

#[tokio::test]
async fn readiness_first_seen_while_waiting_counts_after_the_proof() {
    let bench = Bench::new("readiness", Answer::Original, Proof::Late).await;
    answer(bench.submit("first", RetryPolicy::Never).await)
        .await
        .unwrap();
    bench.worker.ready.store(true, Ordering::Release);
    let pool = &bench.pool;
    pool.refresh_worker_software_capabilities().await.unwrap();
    bench.prove();
    bench.until(WorkerLifecycle::Ready).await;
    pool.refresh_worker_software_capabilities().await.unwrap();

    let (program, artifact_id) = program().await;
    let task_id = TaskId::derive(&[bench.scope.bytes(), b"needs software"]);
    let mut submission = submission(bench.scope, bench.pool_id, task_id, artifact_id);
    let software = super::super::worker_protocol::software_capabilities();
    assert!(!software.is_empty());
    submission
        .request
        .resources
        .required_capabilities
        .extend(software);
    answer(pool.submit(submission, program).unwrap())
        .await
        .unwrap();
    assert_eq!(bench.executions(), 2);
}

#[tokio::test]
async fn a_result_whose_data_cannot_be_fetched_stays_lost() {
    let bytes = Arc::new(b"original result bytes".to_vec());
    let bench = Bench::with(
        "fetch",
        Answer::Original,
        Proof::Late,
        None,
        |spec, bundle| {
            Arc::new(ResultObjectWorker {
                spec,
                bundle,
                reference: object_reference("late-proof", &bytes),
                bytes,
                corrupt_download: true,
            })
        },
    )
    .await;
    let answer = answer(bench.submit("task", RetryPolicy::Never).await).await;
    assert!(
        matches!(&answer, Err(NativeProgramFailure::WorkerLost(_))),
        "{answer:?}"
    );
    assert_eq!(bench.lifecycle(), WorkerLifecycle::Lost);
    assert!(!bench.pool.awaits_retirement(bench.worker.worker().id));
}

#[tokio::test]
async fn a_late_proof_never_brings_back_a_worker_that_left() {
    let bench = Bench::new("leaving", Answer::Original, Proof::Late).await;
    answer(bench.submit("task", RetryPolicy::Never).await)
        .await
        .unwrap();
    let id = bench.worker.worker().id;
    bench.pool.remove_worker(id, false).await.unwrap();
    bench.prove();
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    assert_eq!(bench.lifecycle(), WorkerLifecycle::Draining);
}

#[tokio::test]
async fn a_worker_that_is_waiting_is_kept_and_reconnects_only_after_its_proof() {
    let bench = Bench::new("reconnect", Answer::Original, Proof::Late).await;
    answer(bench.submit("task", RetryPolicy::Never).await)
        .await
        .unwrap();
    let id = bench.worker.worker().id;
    assert!(
        bench.pool.keeps_worker(id).await,
        "reconciliation keeps the worker"
    );
    bench.pool.remove_worker(id, true).await.unwrap();
    assert!(!bench.pool.keeps_worker(id).await);
    assert!(bench.pool.add_worker(bench.worker.clone()).await.is_err());
    bench.prove();
    tokio::time::timeout(Duration::from_secs(10), async {
        while bench.pool.awaits_retirement(id) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    bench.pool.add_worker(bench.worker.clone()).await.unwrap();
    assert_eq!(bench.lifecycle(), WorkerLifecycle::Ready);
}

/// Two ranks on two workers: the first answers with a late proof, the second as given.
async fn two_ranks(
    first: Answer,
    second: Answer,
) -> (
    Result<Vec<runmat_runtime::execution::SpmdRankResult>, NativeProgramFailure>,
    usize,
) {
    let program = compile_spmd_region_bundle("spmd\n  reached = spmdIndex();\nend\n", 1).await;
    let bundle = Arc::new(program.bundle);
    let scope_id = ExecutionScopeId::derive(&[b"late-proof-ranks"]);
    let pool_id = PoolId::derive(&[scope_id.bytes()]);
    let pool = RemotePoolDriver::new(
        scope_id,
        PoolSpec {
            id: pool_id,
            min_workers: 2,
            max_workers: 2,
            max_in_flight: 2,
            resource_limit: inventory(2_000),
        },
        31,
        bundle.as_ref().clone(),
    )
    .unwrap();
    for (name, answer, proof) in [
        (b"rank-1", first, Proof::Late),
        (b"rank-2", second, Proof::Prompt),
    ] {
        let original = Arc::new(FailingRouteWorker {
            spec: WorkerSpec {
                host: crate::test_support::host_inventory(),
                id: WorkerId::derive(&[scope_id.bytes(), name]),
                pool_id,
                resources: inventory(1_000),
            },
            bundle: Arc::clone(&bundle),
            fail_execute: false,
            fail_drain: false,
        });
        pool.add_worker(wrap(original, answer, proof))
            .await
            .unwrap();
    }
    let completion = pool
        .submit_spmd_gang(RemoteSpmdGangProgram {
            gang: GangHandle {
                id: GangId::derive(&[scope_id.bytes()]),
                scope_id,
                generation: 1,
                pool: PoolHandle {
                    id: pool_id,
                    scope_id,
                    generation: 1,
                },
                labs: runmat_types::LabCount(2),
            },
            region: program.region,
            recipe: program.recipe,
            artifact: program.artifact,
            captures: Vec::new(),
            requested_outputs: program.requested_outputs,
            resources: request(),
            console: None,
        })
        .unwrap();
    let answer = tokio::time::timeout(Duration::from_secs(20), completion.wait())
        .await
        .expect("the ranks answer");
    let lost = pool.snapshot().pools[&pool_id]
        .workers
        .values()
        .filter(|worker| worker.lifecycle == WorkerLifecycle::Lost)
        .count();
    (answer, lost)
}

#[tokio::test]
async fn a_rank_with_a_late_proof_keeps_its_answer_while_the_other_rank_waits() {
    let (answer, lost) = two_ranks(Answer::Ranks, Answer::Ranks).await;
    assert_eq!(answer.unwrap().len(), 2);
    assert_eq!(lost, 0);
    // The second rank only ends when the first rank's error releases it.
    let (answer, lost) = two_ranks(Answer::OwnError, Answer::UntilCancelled).await;
    assert!(is_own_error(&answer), "{answer:?}");
    assert_eq!(lost, 0);
}

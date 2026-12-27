//! What a run says when it ends because of a lost worker.
use super::other_build::{allocation_resources, drive, FENCE, RUN_ID};
use super::*;
use crate::remote::pool_execution::{RemoteExecutionStop, RemotePoolExecutionResult};
use crate::remote::test_ids::worker_allocation;
use crate::remote::worker_loss::{name_lost_worker, ReplacementWait, WORKER_LOST};
use crate::remote::RemoteTaskCompletion;
use crate::NativeExecutionError;
use runmat_execution_artifact::ProgramExecutionResponse;

/// How long the server may look for a machine in these tests.
const PATIENCE: Duration = Duration::from_secs(20);
/// One look at the pool takes a second, and a worker has 90 seconds to start.
const ROUNDS: usize = 20 + 90;

struct Run {
    pool: Arc<RemotePoolDriver>,
    bundle: Arc<Vec<u8>>,
    program: ProgramExecutionRequest,
    artifact: ArtifactId,
    scope: ExecutionScopeId,
    pool_id: PoolId,
    worker: WorkerId,
}

impl Run {
    /// One worker, which loses its connection when it gets work. The pool has room for a second one,
    /// because a lost worker keeps its place while its work may still run.
    async fn new() -> Self {
        let scope = ExecutionScopeId::derive(&[b"worker-loss"]);
        let pool_id = PoolId::derive(&[b"worker-loss"]);
        let worker = WorkerId::derive(&[b"worker-loss"]);
        let bundle = Arc::new(executable_bundle().await.2);
        let resources = inventory(1_000);
        let pool = RemotePoolDriver::new(
            scope,
            PoolSpec {
                id: pool_id,
                min_workers: 1,
                max_workers: 2,
                max_in_flight: 2,
                resource_limit: inventory(2_000),
            },
            7,
            bundle.as_ref().clone(),
        )
        .unwrap();
        pool.add_worker(Arc::new(FailingRouteWorker {
            spec: WorkerSpec {
                host: crate::test_support::host_inventory(),
                id: worker,
                pool_id,
                resources,
            },
            bundle: Arc::clone(&bundle),
            fail_execute: true,
            fail_drain: false,
        }))
        .await
        .unwrap();
        let (program, artifact) = program().await;
        Self {
            pool,
            bundle,
            program,
            artifact,
            scope,
            pool_id,
            worker,
        }
    }

    fn submit(&self, task: &[u8], cores: u32) -> NativeExecutionResult<RemoteTaskCompletion> {
        let task = TaskId::derive(&[task]);
        let mut submission = submission(self.scope, self.pool_id, task, self.artifact);
        submission.request.resources.cpu_millicores = cores;
        submission
            .request
            .resources
            .required_capabilities
            .insert(Capability::ProcessIsolation);
        self.pool.submit(submission, self.program.clone())
    }

    /// A task that waits behind the one that was lost with the only worker.
    async fn waiting_task(&self) -> RemoteTaskCompletion {
        let running = self.submit(b"running", 1_000).unwrap();
        let waiting = self.submit(b"waiting", 1_000).unwrap();
        running.wait().await.unwrap_err();
        waiting
    }

    async fn add_replacement(&self) {
        self.pool
            .add_worker(Arc::new(FailingRouteWorker {
                spec: WorkerSpec {
                    host: crate::test_support::host_inventory(),
                    id: WorkerId::derive(&[b"replacement"]),
                    pool_id: self.pool_id,
                    resources: inventory(1_000),
                },
                bundle: Arc::clone(&self.bundle),
                fail_execute: false,
                fail_drain: false,
            }))
            .await
            .unwrap();
    }

    /// The reason that the person reads when the run ends with `error`.
    fn reason(&self, error: &str) -> String {
        let failure = ProgramExecutionResponse::Failure {
            message: format!("meshing DAG stage execution failed: {error}"),
        };
        let ended = RemotePoolExecutionResult::without_objects(failure);
        match name_lost_worker(&self.pool, Ok(Ok(ended))).unwrap() {
            Ok(RemotePoolExecutionResult {
                response: ProgramExecutionResponse::Failure { message },
                ..
            }) => message,
            Err(RemoteExecutionStop::Indeterminate(message)) => message,
            _ => panic!("the run has failed"),
        }
    }
}

fn refusal(submitted: NativeExecutionResult<RemoteTaskCompletion>) -> String {
    match submitted {
        Ok(_) => panic!("the task is refused"),
        Err(error) => error.to_string(),
    }
}

#[tokio::test]
async fn work_that_is_refused_after_the_loss_of_the_worker_names_the_loss() {
    let run = Run::new().await;
    run.pool.remove_worker(run.worker, true).await.unwrap();
    let error = refusal(run.submit(b"next", 1_000));
    assert!(error.contains("cannot be satisfied"), "{error}");
    assert_eq!(run.reason(&error), WORKER_LOST);
}

#[tokio::test]
async fn work_that_is_lost_with_its_worker_names_the_loss() {
    let run = Run::new().await;
    let lost = run.submit(b"running", 1_000).unwrap().wait().await;
    let error = lost.unwrap_err().to_string();
    assert_eq!(run.reason(&error), WORKER_LOST);
    // The driver itself can fail on it too.
    let ended = name_lost_worker(&run.pool, Err(NativeExecutionError::Protocol(error)));
    assert!(matches!(
        ended,
        Ok(Err(RemoteExecutionStop::Indeterminate(message))) if message == WORKER_LOST
    ));
}

#[tokio::test]
async fn a_failure_without_a_lost_worker_keeps_its_error() {
    let run = Run::new().await;
    let error = refusal(run.submit(b"too-large", 9_000));
    assert!(run.reason(&error).contains("requested 9000 millicores"));
    // A lost worker that no work needed does not explain another failure.
    run.pool.remove_worker(run.worker, true).await.unwrap();
    assert!(run.reason("no solution").ends_with("no solution"));
}

#[tokio::test]
async fn a_worker_that_is_lost_after_a_failure_does_not_explain_it() {
    let run = Run::new().await;
    run.pool.note_own_failure();
    let lost = run.submit(b"running", 1_000).unwrap().wait().await;
    lost.unwrap_err();
    assert!(run.reason("no solution").ends_with("no solution"));

    // A failure that follows the loss may come from it.
    let run = Run::new().await;
    let lost = run.submit(b"running", 1_000).unwrap().wait().await;
    lost.unwrap_err();
    run.pool.note_own_failure();
    assert_eq!(run.reason("no solution"), WORKER_LOST);
}

#[tokio::test]
async fn a_cancelled_run_stays_cancelled_after_the_loss_of_its_worker() {
    let run = Run::new().await;
    run.pool.remove_worker(run.worker, true).await.unwrap();
    refusal(run.submit(b"next", 1_000));
    for ended in [
        name_lost_worker(&run.pool, Ok(Err(RemoteExecutionStop::Cancelled))),
        name_lost_worker(&run.pool, Err(NativeExecutionError::Cancelled)),
    ] {
        assert!(matches!(
            ended,
            Ok(Err(RemoteExecutionStop::Cancelled)) | Err(NativeExecutionError::Cancelled)
        ));
    }
}

#[tokio::test]
async fn work_waits_as_long_for_a_replacement_as_for_a_first_worker() {
    let run = Run::new().await;
    let mut wait = ReplacementWait::new(PATIENCE);
    assert!((0..2 * ROUNDS).all(|_| !wait.is_over(&run.pool)));
    let waiting = run.waiting_task().await;
    assert!((1..ROUNDS).all(|_| !wait.is_over(&run.pool)));
    assert!(wait.is_over(&run.pool));
    drop(waiting);
}

#[tokio::test]
async fn a_replacement_ends_the_wait_and_takes_the_work() {
    let run = Run::new().await;
    let mut wait = ReplacementWait::new(PATIENCE);
    let waiting = run.waiting_task().await;
    assert!((1..ROUNDS).all(|_| !wait.is_over(&run.pool)));
    run.add_replacement().await;
    waiting.wait().await.unwrap();
    assert!((0..2 * ROUNDS).all(|_| !wait.is_over(&run.pool)));
}

#[tokio::test]
async fn a_lost_worker_without_waiting_work_ends_nothing() {
    let run = Run::new().await;
    run.pool.remove_worker(run.worker, true).await.unwrap();
    let mut wait = ReplacementWait::new(PATIENCE);
    assert!((0..2 * ROUNDS).all(|_| !wait.is_over(&run.pool)));
}

/// Computes until its connection is gone.
pub(super) struct BusyWorker(pub(super) FailingRouteWorker);

#[async_trait]
impl RemoteWorkerChannel for BusyWorker {
    no_worker_requests!();

    async fn authenticated_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<Option<crate::remote::AuthenticatedPhysicalRetirement>> {
        self.0.authenticated_physical_retirement(request).await
    }
    async fn acknowledge_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<()> {
        self.0.acknowledge_physical_retirement(request).await
    }
    fn node_identity(&self) -> &str {
        self.0.node_identity()
    }
    fn worker(&self) -> &WorkerSpec {
        self.0.worker()
    }
    async fn describe_worker(&self) -> NativeExecutionResult<WorkerSpec> {
        self.0.describe_worker().await
    }
    async fn install_bundle(
        &self,
        digest: Digest,
        bundle: &[u8],
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        self.0.install_bundle(digest, bundle).await
    }
    async fn activate_bundle(&self, digest: Digest) -> NativeExecutionResult<RemoteBundleReceipt> {
        self.0.activate_bundle(digest).await
    }
    async fn transfer_value(
        &self,
        reference: runmat_execution::value::ValueRef,
        encoded: &[u8],
    ) -> NativeExecutionResult<crate::remote::RemoteValueReceipt> {
        self.0.transfer_value(reference, encoded).await
    }
    async fn execute_observed(
        &self,
        _: RemoteAttempt,
        _: Option<runmat_execution::console::ConsoleBudget>,
    ) -> NativeExecutionResult<runmat_execution_runner::port::BackendReport> {
        std::future::pending().await
    }
    async fn cancel(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
        reason: runmat_execution::CancellationReason,
    ) -> NativeExecutionResult<()> {
        self.0.cancel(request, reason).await
    }
    async fn drain(&self) -> NativeExecutionResult<()> {
        self.0.drain().await
    }
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_when_the_server_hands_out_no_replacement() {
    let (root, artifact, bundle) = executable_bundle().await;
    let scope = ExecutionScopeId::derive(&[b"no-replacement"]);
    let pool_id = PoolId::derive(&[b"no-replacement"]);
    let worker_id = WorkerId::derive(&[RUN_ID.as_bytes(), b"allocation-0"]);
    let pool = RemotePoolDriver::new_with_value_scope(
        scope,
        PoolSpec {
            id: pool_id,
            min_workers: 1,
            max_workers: 1,
            max_in_flight: 1,
            resource_limit: inventory(1_000),
        },
        FENCE,
        bundle.clone(),
        RUN_ID,
    )
    .unwrap();
    pool.add_worker(Arc::new(BusyWorker(FailingRouteWorker {
        spec: WorkerSpec {
            host: crate::test_support::host_inventory(),
            id: worker_id,
            pool_id,
            resources: inventory(1_000),
        },
        bundle: Arc::new(bundle),
        fail_execute: true,
        fail_drain: false,
    })))
    .await
    .unwrap();
    // The root waits behind this task.
    let running = TaskId::derive(&[b"running"]);
    let _running = pool
        .submit(submission(scope, pool_id, running, artifact), root.clone())
        .unwrap();
    let resources = allocation_resources();
    let allocation = worker_allocation(RUN_ID, "allocation-0", 41, &resources);

    let lost_after = Duration::from_secs(5);
    let started = tokio::time::Instant::now();
    let run = tokio::time::timeout(
        Duration::from_secs(3600),
        drive(root, &pool, vec![allocation], resources),
    );
    let loss = async {
        tokio::time::sleep(lost_after).await;
        pool.remove_worker(worker_id, true).await.unwrap();
    };
    let (ended, ()) = tokio::join!(run, loss);
    let (outcome, _) = ended.expect("the run ends");
    assert!(matches!(
        outcome,
        Ok(Err(RemoteExecutionStop::Indeterminate(message))) if message == WORKER_LOST
    ));
    let waited = started.elapsed() - lost_after;
    let first_worker = 9 * 60 + 89..=11 * 60 + 92;
    assert!(
        first_worker.contains(&waited.as_secs()),
        "the run waited {waited:?} for a replacement"
    );
}

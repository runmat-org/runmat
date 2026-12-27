//! Cases of one run that plan the same task. The case that comes first runs it, and every other
//! case takes its result or its failure.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use runmat_execution::security::{
    EndpointIdentitySigner, NodeClockEndV1, NodeClockOwnerV1, NodeClockStartV1,
};
use runmat_execution::CancellationReason;
use runmat_execution_runner::AttemptFailureKind;
use runmat_execution_transport_native::control::ClockObservationReleaseEntryV1;
use tokio::sync::mpsc;

use super::*;
use crate::remote::clock_observer::ClockCommand;
use crate::remote::RemoteObservedWave;
use crate::NativeExecutionError;

pub(super) const LIMIT: Duration = Duration::from_secs(20);
/// The cases of a sweep start at the same moment. Many repeats hit every order of events.
const REPEATS: usize = 40;
pub(super) const DIAGNOSTIC: &str = "the solver found no solution";

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Behavior {
    Succeed,
    Fail,
    /// The attempt runs until the pool cancels it.
    UntilCancelled,
    /// The end of the attempt is uncertain.
    Lose,
    /// The attempt runs until the pool cancels it, and its end is then uncertain.
    LoseWhenCancelled,
    /// The task `fails`, `is lost` or `is lost when cancelled`, or else runs until a cancel.
    ByName,
}

impl Behavior {
    fn of(self, id: TaskId) -> Self {
        if self != Self::ByName {
            self
        } else if id == task("fails") {
            Self::Fail
        } else if id == task("is lost") {
            Self::Lose
        } else if id == task("is lost when cancelled") {
            Self::LoseWhenCancelled
        } else {
            Self::UntilCancelled
        }
    }
}

fn lost() -> AttemptReport {
    AttemptReport::RetirementUnverified {
        message: "the worker does not answer".into(),
    }
}

/// Counts the runs of each task.
struct CountingWorker {
    spec: WorkerSpec,
    bundle: Vec<u8>,
    runs: Arc<Mutex<BTreeMap<TaskId, usize>>>,
    behavior: Behavior,
    cancelled: Arc<Notify>,
}

#[async_trait]
impl RemoteWorkerChannel for CountingWorker {
    no_worker_requests!();

    async fn authenticated_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<Option<crate::remote::AuthenticatedPhysicalRetirement>> {
        Ok(Some(crate::remote::AuthenticatedPhysicalRetirement::issue(
            request.clone(),
        )))
    }

    async fn acknowledge_physical_retirement(
        &self,
        _: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<()> {
        Ok(())
    }

    fn node_identity(&self) -> &str {
        "node-counting"
    }

    fn worker(&self) -> &WorkerSpec {
        &self.spec
    }

    async fn describe_worker(&self) -> NativeExecutionResult<WorkerSpec> {
        Ok(self.spec.clone())
    }

    async fn install_bundle(
        &self,
        bundle_digest: Digest,
        bundle: &[u8],
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        Ok(bundle_receipt(bundle_digest, bundle))
    }

    async fn activate_bundle(
        &self,
        bundle_digest: Digest,
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        Ok(bundle_receipt(bundle_digest, &self.bundle))
    }

    async fn transfer_value(
        &self,
        _: runmat_execution::value::ValueRef,
        _: &[u8],
    ) -> NativeExecutionResult<crate::remote::RemoteValueReceipt> {
        Err(NativeExecutionError::Protocol("no value is sent".into()))
    }

    async fn execute_observed(
        &self,
        attempt: RemoteAttempt,
        _: Option<runmat_execution::console::ConsoleBudget>,
    ) -> NativeExecutionResult<runmat_execution_runner::port::BackendReport> {
        let request = &attempt.scheduling;
        *self
            .runs
            .lock()
            .unwrap()
            .entry(request.task_id)
            .or_default() += 1;
        tokio::time::sleep(Duration::from_millis(3)).await;
        let report = match self.behavior.of(request.task_id) {
            Behavior::Succeed => AttemptReport::Succeeded {
                result: AttemptSuccess::new(
                    request,
                    vec![ValuePayload::Inline(Box::new(InlineValue::String(
                        request.task_id.to_string().into(),
                    )))],
                    Vec::new(),
                    2,
                    0,
                    0,
                )
                .unwrap(),
            },
            Behavior::Fail => AttemptReport::Failed {
                kind: AttemptFailureKind::Execution,
                message: DIAGNOSTIC.into(),
            },
            Behavior::UntilCancelled => {
                self.cancelled.notified().await;
                AttemptReport::Cancelled
            }
            Behavior::Lose => lost(),
            Behavior::LoseWhenCancelled => {
                self.cancelled.notified().await;
                lost()
            }
            Behavior::ByName => unreachable!("the name gives the behavior"),
        };
        Ok(runmat_execution_runner::port::BackendReport::for_request(
            request, report,
        ))
    }

    async fn cancel(
        &self,
        _: &runmat_execution_runner::AttemptRequest,
        _: CancellationReason,
    ) -> NativeExecutionResult<()> {
        self.cancelled.notify_one();
        Ok(())
    }

    async fn drain(&self) -> NativeExecutionResult<()> {
        Ok(())
    }
}

pub(super) struct Run {
    pub(super) pool: Arc<RemotePoolDriver>,
    pub(super) program: ProgramExecutionRequest,
    pub(super) artifact: ArtifactId,
    pub(super) runs: Arc<Mutex<BTreeMap<TaskId, usize>>>,
    clocks: Arc<Mutex<usize>>,
}

impl Run {
    pub(super) async fn new(
        workers: u32,
        behavior: Behavior,
        (program, artifact, bundle): &(ProgramExecutionRequest, ArtifactId, Vec<u8>),
    ) -> Self {
        let pool_id = PoolId::derive(&[b"shared-tasks"]);
        let pool = RemotePoolDriver::new(
            ExecutionScopeId::derive(&[b"shared-tasks"]),
            PoolSpec {
                id: pool_id,
                min_workers: workers,
                max_workers: workers,
                max_in_flight: workers,
                resource_limit: inventory(1_000 * workers),
            },
            7,
            bundle.clone(),
        )
        .unwrap();
        let runs = Arc::new(Mutex::new(BTreeMap::new()));
        for worker in 0..workers {
            pool.add_worker(Arc::new(CountingWorker {
                spec: WorkerSpec {
                    host: crate::test_support::host_inventory(),
                    id: WorkerId::derive(&[b"shared-tasks", &worker.to_be_bytes()]),
                    pool_id,
                    resources: inventory(1_000),
                },
                bundle: bundle.clone(),
                runs: Arc::clone(&runs),
                behavior,
                cancelled: Arc::default(),
            }))
            .await
            .unwrap();
        }
        let clocks = Arc::new(Mutex::new(0));
        let (sender, commands) = mpsc::channel(16);
        tokio::spawn(clock_node(
            Arc::downgrade(&pool),
            commands,
            Arc::clone(&clocks),
        ));
        pool.install_clock_commands(sender).unwrap();
        Self {
            pool,
            program: program.clone(),
            artifact: *artifact,
            runs,
            clocks,
        }
    }

    /// Start one case for each entry, all at once, and return how each of them ended.
    async fn cases(
        &self,
        waves: &[Vec<TaskId>],
    ) -> Vec<NativeExecutionResult<Vec<AttemptSuccess>>> {
        let cases = waves
            .iter()
            .map(|tasks| {
                tokio::spawn(case(
                    Arc::clone(&self.pool),
                    self.program.clone(),
                    self.artifact,
                    tasks.clone(),
                ))
            })
            .collect::<Vec<_>>();
        tokio::time::timeout(LIMIT, futures::future::join_all(cases))
            .await
            .expect("no case waits forever")
            .into_iter()
            .map(|case| case.unwrap())
            .collect()
    }
}

/// One wave of a case, as every coordinator of a study runs it.
async fn case(
    pool: Arc<RemotePoolDriver>,
    program: ProgramExecutionRequest,
    artifact: ArtifactId,
    tasks: Vec<TaskId>,
) -> NativeExecutionResult<Vec<AttemptSuccess>> {
    let mut wave = RemoteObservedWave::begin(Arc::clone(&pool), &tasks).await?;
    let submissions = tasks
        .iter()
        .map(|task| {
            (
                program.clone(),
                submission(pool.scope_id(), pool.pool_id(), *task, artifact),
            )
        })
        .collect();
    wave.arm(&tasks)?;
    let completions = pool.submit_graph(submissions)?;
    wave.checkpoint().await?;
    let mut results = Vec::new();
    for completion in completions {
        results.push(
            completion
                .wait()
                .await
                .map_err(|failure| NativeExecutionError::Protocol(failure.to_string()))?,
        );
    }
    wave.close().await?;
    Ok(results)
}

/// Signs the clocks of the waves and releases every clock that has ended at a close.
async fn clock_node(
    pool: std::sync::Weak<RemotePoolDriver>,
    mut commands: mpsc::Receiver<ClockCommand>,
    clocks: Arc<Mutex<usize>>,
) {
    let signer = EndpointIdentitySigner::from_secret([41; 32]).unwrap();
    let mut ended = HashMap::new();
    let mut ticks = 5;
    while let Some(command) = commands.recv().await {
        ticks += 10;
        match command {
            ClockCommand::Begin(reply) => {
                let count = {
                    let mut clocks = clocks.lock().unwrap();
                    *clocks += 1;
                    *clocks as u64
                };
                let mut observation_id = [1; 16];
                observation_id[..8].copy_from_slice(&count.to_be_bytes());
                let mut start = NodeClockStartV1 {
                    schema_version: 1,
                    owner: NodeClockOwnerV1 {
                        org_id: "org".into(),
                        cluster_id: "cluster".into(),
                        node_id: "node".into(),
                        run_id: "run".into(),
                        driver_allocation_lease_id: "allocation".into(),
                        driver_allocation_fence: 7,
                        driver_process_launch_nonce: [13; 16],
                        observation_id,
                        clock_domain_nonce: [17; 16],
                        ticks_per_second: 1_000,
                        identity_public_key: signer.public_key().to_vec(),
                        identity_fingerprint: signer.fingerprint(),
                    },
                    started_monotonic_ticks: ticks,
                    signature: Vec::new(),
                };
                signer.sign_node_clock_start(&mut start).unwrap();
                let _ = reply.send(Ok(start));
            }
            ClockCommand::Checkpoint(reply) => {
                let _ = reply.send(Ok(()));
            }
            ClockCommand::End { start, respond } => {
                let mut end = NodeClockEndV1 {
                    schema_version: 1,
                    owner: start.owner.clone(),
                    start_receipt_digest: start.receipt_digest().unwrap(),
                    demand_challenge: [19; 16],
                    ended_monotonic_ticks: ticks,
                    signature: Vec::new(),
                };
                signer.sign_node_clock_end(&mut end).unwrap();
                ended.insert(
                    start.owner.observation_id,
                    ClockObservationReleaseEntryV1 {
                        observation_id: start.owner.observation_id,
                        start_receipt_digest: start.receipt_digest().unwrap(),
                        end_receipt_digest: end.receipt_digest().unwrap(),
                    },
                );
                let _ = respond.send(Ok(end));
            }
            ClockCommand::Close(.., reply) => {
                let Some(pool) = pool.upgrade() else { return };
                // The end of another wave may be signed here and not recorded there yet.
                ended.retain(|_, entry| {
                    pool.prune_released_clock_entries(std::slice::from_ref(entry))
                        .is_err()
                });
                let _ = reply.send(Ok(()));
            }
        }
    }
}

pub(super) fn task(name: &str) -> TaskId {
    TaskId::derive(&[name.as_bytes()])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cases_with_the_same_task_run_it_once() {
    let bundle = executable_bundle().await;
    for (cases, workers) in [(2, 1), (4, 2)] {
        for _ in 0..REPEATS {
            let run = Run::new(workers, Behavior::Succeed, &bundle).await;
            let results = run.cases(&vec![vec![task("mesh")]; cases]).await;
            let first = results[0].as_ref().unwrap();
            for result in &results {
                assert_eq!(result.as_ref().unwrap(), first);
            }
            assert_eq!(
                *run.runs.lock().unwrap(),
                BTreeMap::from([(task("mesh"), 1)])
            );
            // The task has one attempt and one measured time, those of the case that ran it.
            assert_eq!(run.pool.snapshot().attempts.len(), 1);
            assert_eq!(*run.clocks.lock().unwrap(), 1);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cases_that_share_a_part_of_their_tasks_run_each_task_once() {
    let bundle = executable_bundle().await;
    let waves = [
        vec![task("a"), task("b"), task("own-1")],
        vec![task("b"), task("c"), task("own-2")],
        vec![task("c"), task("a"), task("own-3")],
        vec![task("own-4")],
    ];
    for _ in 0..REPEATS {
        let run = Run::new(2, Behavior::Succeed, &bundle).await;
        for (result, tasks) in run.cases(&waves).await.into_iter().zip(&waves) {
            assert_eq!(result.unwrap().len(), tasks.len());
        }
        let runs = run.runs.lock().unwrap();
        assert_eq!(runs.len(), 7);
        assert!(runs.values().all(|count| *count == 1), "{runs:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cases_with_different_tasks_do_not_wait_for_each_other() {
    let bundle = executable_bundle().await;
    let run = Run::new(1, Behavior::Succeed, &bundle).await;
    let open = RemoteObservedWave::begin(Arc::clone(&run.pool), &[task("fine")])
        .await
        .unwrap();
    let results = run.cases(&[vec![task("coarse")]]).await;
    assert_eq!(results[0].as_ref().unwrap().len(), 1);
    drop(open);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_case_gets_the_failure_of_the_shared_task() {
    let bundle = executable_bundle().await;
    let waves = [
        vec![task("mesh")],
        vec![task("mesh"), task("own-2")],
        vec![task("mesh"), task("own-3")],
    ];
    for _ in 0..REPEATS {
        let run = Run::new(2, Behavior::Fail, &bundle).await;
        for result in run.cases(&waves).await {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(DIAGNOSTIC), "{error}");
        }
        assert_eq!(run.runs.lock().unwrap()[&task("mesh")], 1);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_case_ends_when_the_shared_task_is_cancelled() {
    let bundle = executable_bundle().await;
    for _ in 0..REPEATS {
        let run = Run::new(1, Behavior::UntilCancelled, &bundle).await;
        let pool = Arc::clone(&run.pool);
        let runs = Arc::clone(&run.runs);
        let cancel = async move {
            while runs.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            pool.cancel(CancellationReason::User).unwrap();
        };
        let waves = vec![vec![task("mesh")]; 3];
        let (results, ()) = tokio::join!(run.cases(&waves), cancel);
        for result in results {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("cancelled"), "{error}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_case_that_ends_before_it_submits_leaves_its_tasks_to_the_others() {
    let bundle = executable_bundle().await;
    let run = Run::new(1, Behavior::Succeed, &bundle).await;
    let abandoned = RemoteObservedWave::begin(Arc::clone(&run.pool), &[task("mesh")])
        .await
        .unwrap();
    let waves = [vec![task("mesh")]];
    let (results, ()) = tokio::join!(run.cases(&waves), async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(abandoned);
    });
    assert_eq!(results[0].as_ref().unwrap().len(), 1);
}

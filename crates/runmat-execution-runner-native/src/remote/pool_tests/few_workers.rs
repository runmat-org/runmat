//! A run that gets fewer workers than it asked for.
use std::sync::Mutex;

use super::other_build::{allocation_resources, drive_for, Workers, FENCE, RUN_ID};
use super::worker_loss::BusyWorker;
use super::*;
use crate::remote::pool_execution::RemoteExecutionStop;
use crate::remote::test_ids::worker_allocation;
use crate::remote::worker_loss::WORKER_LOST;
use runmat_execution_artifact::ProgramExecutionResponse;
use runmat_execution_transport_native::control::DriverWorkerAllocation;

struct Run {
    pool: Arc<RemotePoolDriver>,
    root: ProgramExecutionRequest,
    bundle: Arc<Vec<u8>>,
    artifact: ArtifactId,
    scope: ExecutionScopeId,
    pool_id: PoolId,
}

impl Run {
    /// A run with room for two workers, none of which has joined.
    async fn new() -> Self {
        let (root, artifact, bundle) = executable_bundle().await;
        let scope = ExecutionScopeId::derive(&[b"few-workers"]);
        let pool_id = PoolId::derive(&[b"few-workers"]);
        let pool = RemotePoolDriver::new_with_value_scope(
            scope,
            PoolSpec {
                id: pool_id,
                min_workers: 1,
                max_workers: 2,
                max_in_flight: 2,
                resource_limit: inventory(2_000),
            },
            FENCE,
            bundle.clone(),
            RUN_ID,
        )
        .unwrap();
        Self {
            pool,
            root,
            bundle: Arc::new(bundle),
            artifact,
            scope,
            pool_id,
        }
    }

    fn spec(&self, allocation: &str) -> WorkerSpec {
        WorkerSpec {
            host: crate::test_support::host_inventory(),
            id: worker_id(allocation),
            pool_id: self.pool_id,
            resources: inventory(1_000),
        }
    }

    /// A worker that never ends its task joins and gets one, so the program of the run waits.
    async fn occupy(&self, allocation: &str) {
        self.pool
            .add_worker(Arc::new(BusyWorker(FailingRouteWorker {
                spec: self.spec(allocation),
                bundle: Arc::clone(&self.bundle),
                fail_execute: true,
                fail_drain: false,
            })))
            .await
            .unwrap();
        let task = TaskId::derive(&[b"few-workers-running"]);
        let task = submission(self.scope, self.pool_id, task, self.artifact);
        drop(self.pool.submit(task, self.root.clone()).unwrap());
    }

    /// A worker that executes its tasks joins. Returns what it gets to do.
    async fn join(
        &self,
        allocation: &str,
    ) -> Arc<Mutex<Vec<runmat_execution::ProgramExecutionAssignment>>> {
        let assignments = Arc::new(Mutex::new(Vec::new()));
        self.pool
            .add_worker(Arc::new(ExecutingWorker {
                spec: self.spec(allocation),
                bundle: Arc::clone(&self.bundle),
                assignments: Arc::clone(&assignments),
            }))
            .await
            .unwrap();
        assignments
    }
}

fn worker_id(allocation: &str) -> WorkerId {
    WorkerId::derive(&[RUN_ID.as_bytes(), allocation.as_bytes()])
}

fn allocation(name: &str, entropy: u8) -> DriverWorkerAllocation {
    worker_allocation(RUN_ID, name, entropy, &allocation_resources())
}

fn workers(ready: &[&str]) -> Workers {
    let ready = ready.iter().zip(41..);
    Arc::new(Mutex::new(
        ready
            .map(|(name, entropy)| allocation(name, entropy))
            .collect(),
    ))
}

fn assert_succeeds(
    outcome: NativeExecutionResult<crate::remote::pool_execution::RemotePoolExecutionOutcome>,
) {
    let response = outcome.unwrap().ok().unwrap().response;
    assert!(
        matches!(response, ProgramExecutionResponse::Success { .. }),
        "{response:?}"
    );
}

#[tokio::test]
async fn a_run_with_one_of_two_workers_goes_on_with_it() {
    // The script allocates in the process-wide GC heap.
    let _gc = runmat_gc::gc_test_guard();
    let run = Run::new().await;
    let used = run.join("allocation-0").await;
    let (outcome, _) = drive_for(
        run.root.clone(),
        &run.pool,
        workers(&["allocation-0"]),
        2,
        false,
        Duration::from_secs(1),
        allocation_resources(),
    )
    .await;
    assert_succeeds(outcome);
    assert_eq!(used.lock().unwrap().len(), 1);
}

/// The server refuses the request for two workers after it has placed one, which is still starting.
#[tokio::test]
async fn a_run_on_a_full_cluster_goes_on_with_the_worker_it_got() {
    // The script allocates in the process-wide GC heap.
    let _gc = runmat_gc::gc_test_guard();
    let run = Run::new().await;
    let used = run.join("allocation-0").await;
    let present = workers(&["allocation-0"]);
    present.lock().unwrap()[0].state = "offered".into();
    let driven = drive_for(
        run.root.clone(),
        &run.pool,
        Arc::clone(&present),
        2,
        true,
        Duration::from_secs(30),
        allocation_resources(),
    );
    let started = async {
        tokio::time::sleep(Duration::from_secs(1)).await;
        present.lock().unwrap()[0].state = "active".into();
    };
    let ((outcome, _), ()) = tokio::join!(driven, started);
    assert_succeeds(outcome);
    assert_eq!(used.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_run_without_a_ready_worker_ends_with_a_sentence() {
    let run = Run::new().await;
    let (outcome, _) = drive_for(
        run.root.clone(),
        &run.pool,
        workers(&[]),
        2,
        false,
        Duration::from_secs(1),
        allocation_resources(),
    )
    .await;
    assert_eq!(
        outcome.err().unwrap().to_string(),
        "No worker of this run got ready within 90 seconds, so nothing was computed. Send the run again."
    );
}

#[tokio::test]
async fn a_worker_that_comes_late_joins_and_gets_work() {
    // The script allocates in the process-wide GC heap.
    let _gc = runmat_gc::gc_test_guard();
    let run = Run::new().await;
    run.occupy("allocation-0").await;
    let present = workers(&["allocation-0"]);
    let driven = drive_for(
        run.root.clone(),
        &run.pool,
        Arc::clone(&present),
        2,
        false,
        Duration::from_secs(1),
        allocation_resources(),
    );
    let late = async {
        tokio::time::sleep(Duration::from_secs(4)).await;
        let used = run.join("allocation-1").await;
        present.lock().unwrap().push(allocation("allocation-1", 42));
        used
    };
    let (ended, used) = tokio::time::timeout(Duration::from_secs(120), async {
        tokio::join!(driven, late)
    })
    .await
    .expect("the late worker computes the program");
    assert_succeeds(ended.0);
    assert_eq!(used.lock().unwrap().len(), 1);
    // The driver asked for the missing worker as long as the run went on.
    assert!(
        ended
            .1
            .iter()
            .filter(|request| **request == "resize")
            .count()
            > 1
    );
}

#[tokio::test(start_paused = true)]
async fn a_run_that_loses_its_only_worker_later_says_so() {
    let run = Run::new().await;
    run.occupy("allocation-0").await;
    let driven = drive_for(
        run.root.clone(),
        &run.pool,
        workers(&["allocation-0"]),
        2,
        false,
        Duration::from_secs(90),
        allocation_resources(),
    );
    let loss = async {
        tokio::time::sleep(Duration::from_secs(300)).await;
        let worker = worker_id("allocation-0");
        run.pool.remove_worker(worker, true).await.unwrap();
    };
    let (ended, ()) = tokio::time::timeout(Duration::from_secs(3600), async {
        tokio::join!(driven, loss)
    })
    .await
    .expect("the run ends");
    assert!(matches!(
        ended.0,
        Ok(Err(RemoteExecutionStop::Indeterminate(message))) if message == WORKER_LOST
    ));
}

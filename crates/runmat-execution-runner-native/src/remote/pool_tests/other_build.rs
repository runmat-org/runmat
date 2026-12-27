//! The part of a run with workers in which the driver looks for a worker with the sender's build.

use std::sync::Mutex;

use runmat_execution_artifact::encryption::RunKeyMaterial;
use runmat_execution_artifact::ProgramExecutionResponse;
use runmat_execution_transport_native::control::{
    DriverArtifactDownload, DriverAuthority, DriverBootstrap, DriverControlPlane, DriverHeartbeat,
    DriverRunTransition, DriverWorkerAllocation, DriverWorkerPool,
    ResourceRequest as AllocationResources, StoreDriverArtifact, StoredDriverArtifact,
};
use runmat_execution_transport_native::{TransportError, TransportResult};

use super::*;
use crate::remote::clock_observer::RemoteWaveIdentity;
use crate::remote::config::DriverClockParent;
use crate::remote::pool_execution::{
    execute_with_allocated_workers, AllocatedExecution, RootProgram,
};
use crate::remote::pool_reconcile::WorkerAuthorizationContext;
use crate::remote::test_ids::{test_driver_lease_id, test_org_id, worker_allocation};

pub(super) const RUN_ID: &str = "run-other-build";
pub(super) const FENCE: u64 = 1;

pub(super) type Workers = Arc<Mutex<Vec<DriverWorkerAllocation>>>;

/// A server that keeps the workers of the run and notes every request.
struct Server {
    pool: DriverWorkerPool,
    /// The workers as they are now; a test may change them during the run.
    workers: Workers,
    /// Whether it has no machine for more workers than those.
    full: bool,
    requests: Mutex<Vec<&'static str>>,
}

impl Server {
    fn refuse<T>(&self, request: &'static str) -> TransportResult<T> {
        self.requests.lock().unwrap().push(request);
        Err(TransportError::Unavailable(request.into()))
    }
}

#[async_trait]
impl DriverControlPlane for Server {
    async fn bootstrap(&self, _: &DriverAuthority) -> TransportResult<DriverBootstrap> {
        self.refuse("bootstrap")
    }
    async fn heartbeat(&self, _: &DriverAuthority, _: u64) -> TransportResult<DriverHeartbeat> {
        self.refuse("heartbeat")
    }
    async fn clock_heartbeat(
        &self,
        _: &DriverAuthority,
        _: u64,
        _: runmat_execution_transport_native::control::ClockDriverHeartbeatRequestV1,
    ) -> TransportResult<runmat_execution_transport_native::control::ClockDriverHeartbeatResponseV1>
    {
        self.refuse("clock heartbeat")
    }
    async fn record_usage(&self, _: &DriverAuthority, _: u64) -> TransportResult<bool> {
        self.refuse("usage")
    }
    async fn download(&self, _: &DriverArtifactDownload) -> TransportResult<Vec<u8>> {
        self.refuse("download")
    }
    async fn store_artifact(
        &self,
        _: &DriverAuthority,
        _: StoreDriverArtifact<'_>,
    ) -> TransportResult<StoredDriverArtifact> {
        self.refuse("store")
    }
    async fn transition(&self, _: &DriverAuthority, _: DriverRunTransition) -> TransportResult<()> {
        self.refuse("transition")
    }
    async fn resize_workers(
        &self,
        _: &DriverAuthority,
        _: u64,
        desired_workers: u32,
        _: AllocationResources,
    ) -> TransportResult<DriverWorkerPool> {
        self.requests.lock().unwrap().push("resize");
        if self.full && self.workers.lock().unwrap().len() < desired_workers as usize {
            return Err(TransportError::NoFreeMachine);
        }
        self.list()
    }
    async fn list_workers(&self, _: &DriverAuthority) -> TransportResult<DriverWorkerPool> {
        self.requests.lock().unwrap().push("list");
        self.list()
    }
}

impl Server {
    fn list(&self) -> TransportResult<DriverWorkerPool> {
        let mut pool = self.pool.clone();
        pool.workers = self.workers.lock().unwrap().clone();
        Ok(pool)
    }
}

struct Ended {
    outcome: NativeExecutionResult<crate::remote::pool_execution::RemotePoolExecutionOutcome>,
    pool: Arc<RemotePoolDriver>,
    requests: Vec<&'static str>,
    /// Which workers, in the order of `hosts`, executed a task.
    used: Vec<bool>,
}

impl Ended {
    fn response(self) -> ProgramExecutionResponse {
        self.outcome.unwrap().ok().unwrap().response
    }
}

fn older_host() -> (runmat_execution::host::ExecutionHostInventory, String) {
    let (build, text) = crate::remote::release_match::tests::an_older_cluster();
    let mut host = host_inventory();
    host.runtime_fingerprint = build.runtime_fingerprint;
    (host, text)
}

/// Drive `root` on a pool whose workers have joined. The server hands out no others.
pub(super) async fn drive(
    root: ProgramExecutionRequest,
    pool: &Arc<RemotePoolDriver>,
    workers: Vec<DriverWorkerAllocation>,
    resources: AllocationResources,
) -> (
    NativeExecutionResult<crate::remote::pool_execution::RemotePoolExecutionOutcome>,
    Vec<&'static str>,
) {
    let count = u32::try_from(workers.len()).unwrap();
    let workers = Arc::new(Mutex::new(workers));
    drive_for(
        root,
        pool,
        workers,
        count,
        false,
        Duration::from_secs(30),
        resources,
    )
    .await
}

/// As [`drive`], for a run that asks for `count` workers and gives them `ready` to join. A `full`
/// cluster refuses the request as long as it has fewer.
pub(super) async fn drive_for(
    root: ProgramExecutionRequest,
    pool: &Arc<RemotePoolDriver>,
    workers: Workers,
    count: u32,
    full: bool,
    ready: Duration,
    resources: AllocationResources,
) -> (
    NativeExecutionResult<crate::remote::pool_execution::RemotePoolExecutionOutcome>,
    Vec<&'static str>,
) {
    let authority = DriverAuthority {
        server_url: "https://control.invalid".into(),
        run_id: RUN_ID.into(),
        org_id: test_org_id(),
        project_id: "project-1".into(),
        allocation_lease_id: "allocation-driver".into(),
        driver_lease_id: test_driver_lease_id(1),
        fencing_token: FENCE,
        credential: "credential".into(),
    };
    let present = workers.lock().unwrap().clone();
    let server = Server {
        pool: DriverWorkerPool {
            generation: 1,
            desired_workers: count,
            resources: resources.clone(),
            workers: present,
        },
        workers,
        full,
        requests: Mutex::default(),
    };
    let run_key = RunKeyMaterial::from_entropy([43; 32]).unwrap();
    let authorization = WorkerAuthorizationContext {
        authority: &authority,
        run_key: &run_key,
        ready_v1: false,
    };
    let clocks = tempfile::tempdir().unwrap();
    let (_cancel, cancellation) = tokio::sync::watch::channel(false);
    let mut driver_ticks = tokio::time::interval(Duration::from_millis(250));
    driver_ticks.tick().await;
    let outcome = execute_with_allocated_workers(AllocatedExecution {
        control: &server,
        authorization: &authorization,
        pool: Arc::clone(pool),
        pool_id: pool.pool_id(),
        root: RootProgram::Direct(Box::new(root)),
        recovered: None,
        pool_catalog: None,
        pool_locations: Default::default(),
        project_revision: "project-revision".into(),
        checkpoint_sequence: 1,
        desired_workers: count,
        resources,
        cancellation,
        worker_pool: server.pool.clone(),
        generation: Arc::new(std::sync::atomic::AtomicU64::new(1)),
        deadline: tokio::time::Instant::now() + ready,
        driver_ticks,
        clock_parent: Some(DriverClockParent {
            allocation_fence: 1,
            process_launch_nonce: [1; 16],
            clock_domain_nonce: [2; 16],
            node_fingerprint: "node".into(),
            request_directory: clocks.path().into(),
            receipt_directory: clocks.path().into(),
            signal_directory: None,
        }),
    })
    .await;
    let requests = server.requests.lock().unwrap().clone();
    (outcome, requests)
}

pub(super) fn allocation_resources() -> AllocationResources {
    AllocationResources {
        cpu_millicores: 1_000,
        memory_bytes: 1024 * 1024,
        scratch_bytes: 1024 * 1024,
        accelerators: Vec::new(),
        maximum_wall_millis: 60_000,
    }
}

/// Run `root` on workers with these hosts, which have already joined the run.
async fn run_on(
    root: ProgramExecutionRequest,
    bundle: Vec<u8>,
    hosts: Vec<runmat_execution::host::ExecutionHostInventory>,
) -> Ended {
    let count = u32::try_from(hosts.len()).unwrap();
    let resources = allocation_resources();
    let pool_id = PoolId::derive(&[b"other-build-pool"]);
    let pool = RemotePoolDriver::new_with_value_scope(
        ExecutionScopeId::derive(&[b"other-build-scope"]),
        PoolSpec {
            id: pool_id,
            min_workers: 1,
            max_workers: count,
            max_in_flight: count,
            resource_limit: inventory(1_000 * count),
        },
        FENCE,
        bundle.clone(),
        RUN_ID,
    )
    .unwrap();

    // Equal workers are chosen by the smaller id, so the hosts take the ids in their order.
    let worker_id =
        |allocation: &str| WorkerId::derive(&[RUN_ID.as_bytes(), allocation.as_bytes()]);
    let mut allocations = (0..hosts.len())
        .map(|index| format!("allocation-{index}"))
        .collect::<Vec<_>>();
    allocations.sort_by_key(|allocation| worker_id(allocation));
    let bundle = Arc::new(bundle);
    let mut workers = Vec::<DriverWorkerAllocation>::new();
    let mut assignments = Vec::new();
    for ((host, allocation), entropy) in hosts.into_iter().zip(&allocations).zip(41..) {
        let mut worker = worker_allocation(RUN_ID, allocation, entropy, &resources);
        worker.host = host.clone();
        workers.push(worker);
        let assigned = Arc::new(Mutex::new(Vec::new()));
        assignments.push(Arc::clone(&assigned));
        pool.add_worker(Arc::new(ExecutingWorker {
            spec: WorkerSpec {
                id: worker_id(allocation),
                pool_id,
                resources: inventory(1_000),
                host,
            },
            bundle: Arc::clone(&bundle),
            assignments: assigned,
        }))
        .await
        .unwrap();
    }

    let (outcome, requests) = drive(root, &pool, workers, resources).await;
    let used = assignments
        .iter()
        .map(|assigned| !assigned.lock().unwrap().is_empty())
        .collect();
    Ended {
        outcome,
        pool,
        requests,
        used,
    }
}

/// A root that takes clocks for its tasks, as simulations do.
fn simulation(script: &ProgramExecutionRequest) -> ProgramExecutionRequest {
    let mut root = script.clone();
    root.recipe.entrypoint = "analysis_workload".into();
    root.recipe.execution_mode = crate::STRUCTURAL_STUDY_ROOT_EXECUTION_MODE.into();
    root.artifact =
        ProgramArtifact::materialize(&root.recipe, ExecutableForm::AnalysisWorkload, vec![1])
            .unwrap();
    root
}

/// Each root ends with `text` on two workers with this host, before anything has started.
async fn assert_ends_before_its_first_task(
    roots: impl IntoIterator<Item = ProgramExecutionRequest>,
    bundle: Vec<u8>,
    host: runmat_execution::host::ExecutionHostInventory,
    text: String,
) {
    for root in roots {
        let ended = run_on(root, bundle.clone(), vec![host.clone(), host.clone()]).await;
        assert_eq!(ended.used, [false, false]);
        assert_eq!(ended.requests, Vec::<&str>::new());
        let first_task = TaskId::derive(&[RUN_ID.as_bytes(), b"remote-root"]);
        assert_eq!(ended.pool.task_state(first_task), None);
        // Without a clock bridge no clock can be taken. An installed bridge fails here, because
        // the run that served it has ended.
        let tasks = [first_task];
        let wave = RemoteWaveIdentity::new(ended.pool.scope_id(), &tasks).unwrap();
        let clock = ended.pool.begin_clock_wave(wave, &tasks).await.unwrap();
        assert!(clock.0.is_none());
        assert_eq!(
            ended.response(),
            ProgramExecutionResponse::Failure {
                message: text.clone()
            }
        );
    }
}

/// The program file was replaced, but the older service still runs and reports its own build.
#[tokio::test]
async fn an_older_service_with_the_senders_program_ends_the_run_before_its_first_task() {
    let (host, text) = older_host();
    let (script, _, bundle) = executable_bundle().await;
    let roots = [simulation(&script), script];
    assert_ends_before_its_first_task(roots, bundle, host, text).await;
}

/// The service has the sender's build, but starts an older program for the driver and the workers.
#[tokio::test]
async fn an_older_program_under_the_senders_service_ends_a_simulation_before_its_first_task() {
    let (build, text) = crate::remote::release_match::tests::an_older_cluster();
    let _build = crate::remote::release_match::tests::drive_with(build);
    let (script, _, bundle) = executable_bundle().await;
    let roots = [simulation(&script)];
    assert_ends_before_its_first_task(roots, bundle, host_inventory(), text).await;
}

/// The driver only passes a script on to the worker, which loads it and checks its build.
#[tokio::test]
async fn an_older_driver_passes_a_script_to_a_worker_with_the_senders_build() {
    // The script allocates in the process-wide GC heap.
    let _gc = runmat_gc::gc_test_guard();
    let (script, _, bundle) = executable_bundle().await;
    let (build, _) = crate::remote::release_match::tests::an_older_cluster();
    let _build = crate::remote::release_match::tests::drive_with(build);
    let ended = run_on(script, bundle, vec![host_inventory()]).await;
    assert_eq!(ended.used, [true]);
    let response = ended.response();
    assert!(
        matches!(response, ProgramExecutionResponse::Success { .. }),
        "{response:?}"
    );
}

#[tokio::test]
async fn a_worker_with_the_same_build_gets_the_task() {
    // The script allocates in the process-wide GC heap.
    let _gc = runmat_gc::gc_test_guard();
    let (script, _, bundle) = executable_bundle().await;
    let ended = run_on(script, bundle, vec![older_host().0, host_inventory()]).await;
    assert_eq!(ended.used, [false, true]);
    let response = ended.response();
    assert!(
        matches!(response, ProgramExecutionResponse::Success { .. }),
        "{response:?}"
    );
}

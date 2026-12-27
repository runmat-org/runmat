//! The permission for simulations that a script starts on a worker of its run.
use std::collections::VecDeque;
use std::sync::Mutex;

use runmat_execution::cancellation::CancellationSource;
use runmat_execution::identity::AttemptId;
use runmat_execution::{CancellationReason, ProgramExecutionAssignment};
use runmat_execution_runner::port::BackendReport;
use runmat_execution_transport_native::control::DriverAuthority;
use runmat_runtime::analysis::fea_run_admission::{
    FeaRunKind, FeaRunOutcome, FeaRunRequest, FeaRunSite, FeaRunUsage,
};
use serde_json::json;

use super::*;
use crate::fea_proxy::{Call, Operation, Reply};

pub(in crate::remote) mod server;
use server::{PermitServer, CREDENTIAL};

/// A simulation needs more memory for its permit than the tasks of the other tests have.
const MEMORY: u64 = 16 * 1024 * 1024;

/// What the program on the worker does after it asked for its permit.
#[derive(Clone, Copy, PartialEq)]
enum Then {
    Finish,
    Fail,
    /// Compute until the worker is lost or the run is cancelled.
    Compute,
}

struct SimulatingWorker {
    spec: WorkerSpec,
    bundle: Arc<Vec<u8>>,
    then: Then,
    /// Asks in the name of a worker of another run.
    foreign: bool,
    site: FeaRunSite,
    /// Holds every permit until this many workers have one.
    together: Arc<ConcurrencyGate>,
    calls: Mutex<VecDeque<Call>>,
    replies: Mutex<VecDeque<Reply>>,
    /// Everything the driver sent to this worker, as it travels.
    received: Arc<Mutex<Vec<u8>>>,
    stopped: Notify,
    /// Ends the connection to this worker while it computes.
    lost: Arc<Notify>,
    running: AtomicUsize,
}

impl SimulatingWorker {
    fn assignment(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> ProgramExecutionAssignment {
        ProgramExecutionAssignment {
            scope_id: if self.foreign {
                ExecutionScopeId::derive(&[b"another-run"])
            } else {
                request.scope_id
            },
            pool_id: request.task.pool_id,
            task_id: request.task_id,
            attempt_id: request.id,
            worker_id: request.worker_id,
            backend: runmat_execution::PoolBackend::Remote,
            resources: request.resource_assignment.clone(),
        }
    }

    async fn ask(&self, call: Call) -> Reply {
        self.calls.lock().unwrap().push_back(call);
        loop {
            if let Some(reply) = self.replies.lock().unwrap().pop_front() {
                return reply;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    async fn simulate(&self, request: &runmat_execution_runner::AttemptRequest) -> AttemptReport {
        let failed = |message: String| AttemptReport::Failed {
            kind: runmat_execution_runner::AttemptFailureKind::Execution,
            message,
        };
        let mut simulation = FeaRunRequest::local(
            FeaRunKind::Solve,
            u64::from(request.task.resources.cpu_millicores),
            Digest::sha256(b"study"),
        )
        .unwrap();
        simulation.site = self.site;
        let start = Call {
            assignment: self.assignment(request),
            sequence: 1,
            operation: Operation::Start {
                request: simulation,
            },
        };
        if let Reply::Denied { denied } = self.ask(start).await {
            return failed(format!("denied: {denied:?}"));
        }
        self.together.arrive_and_wait().await;
        match self.then {
            Then::Fail => return failed("the solver stopped".into()),
            Then::Compute => {
                self.stopped.notified().await;
                return AttemptReport::Cancelled;
            }
            Then::Finish => {}
        }
        let settle = Call {
            assignment: self.assignment(request),
            sequence: 2,
            operation: Operation::Settle {
                root: 1,
                outcome: FeaRunOutcome::Completed,
                usage: FeaRunUsage {
                    completed_ops: runmat_simulation_usage::CompletedUsage {
                        solve: runmat_simulation_usage::OperationCount::from_operations(17),
                        ..Default::default()
                    },
                    resources: Default::default(),
                },
            },
        };
        match self.ask(settle).await {
            Reply::Settled => AttemptReport::Succeeded {
                result: AttemptSuccess::new(
                    request,
                    vec![ValuePayload::Inline(Box::new(InlineValue::String(
                        "solved".into(),
                    )))],
                    Vec::new(),
                    1,
                    0,
                    0,
                )
                .unwrap(),
            },
            other => failed(format!("{other:?}")),
        }
    }
}

#[async_trait]
impl RemoteWorkerChannel for SimulatingWorker {
    fn stop_restoring(&self) {}
    fn verified_software_capabilities(&self) -> Option<BTreeSet<Capability>> {
        None
    }
    fn drain_progress(&self, _: AttemptId) -> Vec<crate::ProgramProgress> {
        Vec::new()
    }
    fn drain_collective_requests(&self, _: AttemptId) -> Vec<runmat_execution::CollectiveRequest> {
        Vec::new()
    }
    fn drain_secret_calls(&self, _: AttemptId) -> Vec<crate::protocol::SecretWire> {
        Vec::new()
    }
    fn drain_fea_calls(&self, _: AttemptId) -> Vec<Call> {
        self.calls.lock().unwrap().drain(..).collect()
    }
    async fn complete_fea_call(
        &self,
        _: AttemptId,
        sequence: u64,
        reply: Reply,
    ) -> NativeExecutionResult<()> {
        self.received
            .lock()
            .unwrap()
            .extend(crate::fea_proxy::encode_reply(sequence, reply.clone()).unwrap());
        self.replies.lock().unwrap().push_back(reply);
        Ok(())
    }
    async fn authenticated_physical_retirement(
        &self,
        request: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<Option<super::super::AuthenticatedPhysicalRetirement>> {
        Ok((self.running.load(Ordering::SeqCst) == 0)
            .then(|| super::super::AuthenticatedPhysicalRetirement::issue(request.clone())))
    }
    async fn acknowledge_physical_retirement(
        &self,
        _: &runmat_execution_runner::AttemptRequest,
    ) -> NativeExecutionResult<()> {
        Ok(())
    }
    fn node_identity(&self) -> &str {
        "node-simulating"
    }
    fn worker(&self) -> &WorkerSpec {
        &self.spec
    }
    async fn describe_worker(&self) -> NativeExecutionResult<WorkerSpec> {
        Ok(self.spec.clone())
    }
    async fn install_bundle(
        &self,
        digest: Digest,
        bundle: &[u8],
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        self.received.lock().unwrap().extend(bundle);
        Ok(bundle_receipt(digest, bundle))
    }
    async fn activate_bundle(&self, digest: Digest) -> NativeExecutionResult<RemoteBundleReceipt> {
        Ok(bundle_receipt(digest, &self.bundle))
    }
    async fn transfer_value(
        &self,
        reference: runmat_execution::value::ValueRef,
        encoded: &[u8],
    ) -> NativeExecutionResult<super::super::RemoteValueReceipt> {
        Ok(super::super::RemoteValueReceipt {
            value_id: reference.id,
            encoded_bytes: encoded.len() as u64,
        })
    }
    async fn execute_observed(
        &self,
        attempt: RemoteAttempt,
        _: Option<runmat_execution::console::ConsoleBudget>,
    ) -> NativeExecutionResult<BackendReport> {
        let request = &attempt.scheduling;
        self.received
            .lock()
            .unwrap()
            .extend(serde_json::to_vec(request).unwrap());
        if let super::super::RemoteAttemptProgram::Direct(program) = &attempt.program {
            self.received
                .lock()
                .unwrap()
                .extend(serde_json::to_vec(program).unwrap());
        }
        self.running.fetch_add(1, Ordering::SeqCst);
        let report = tokio::select! {
            report = self.simulate(request) => report,
            _ = self.lost.notified() => {
                return Err(crate::NativeExecutionError::Protocol("the connection ended".into()));
            }
        };
        self.running.fetch_sub(1, Ordering::SeqCst);
        Ok(BackendReport::for_request(request, report))
    }
    async fn cancel(
        &self,
        _: &runmat_execution_runner::AttemptRequest,
        _: CancellationReason,
    ) -> NativeExecutionResult<()> {
        self.stopped.notify_waiters();
        while self.running.load(Ordering::SeqCst) != 0 {
            tokio::task::yield_now().await;
        }
        Ok(())
    }
    async fn drain(&self) -> NativeExecutionResult<()> {
        Ok(())
    }
}

struct Run {
    server: PermitServer,
    pool: Arc<RemotePoolDriver>,
    /// Ends the whole run, as the driver does.
    end: CancellationSource,
    received: Arc<Mutex<Vec<u8>>>,
    lost: Arc<Notify>,
    scope: ExecutionScopeId,
    pool_id: PoolId,
    program: ProgramExecutionRequest,
    artifact: ArtifactId,
}

struct Setup {
    workers: u8,
    then: Then,
    foreign: bool,
    site: FeaRunSite,
    /// Whether the main program is a script, so that its workers get the run's permission.
    script: bool,
    refusal: Option<(&'static str, serde_json::Value)>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            workers: 1,
            then: Then::Finish,
            foreign: false,
            site: FeaRunSite::Dispatched,
            script: true,
            refusal: None,
        }
    }
}

impl Run {
    async fn begin(setup: Setup) -> Self {
        let server = PermitServer::start(setup.refusal).await;
        let scope = ExecutionScopeId::derive(&[b"simulation-run"]);
        let pool_id = PoolId::derive(&[b"simulation-pool"]);
        let (program, artifact, bundle) = executable_bundle().await;
        let bundle = Arc::new(bundle);
        let count = u32::from(setup.workers);
        let pool = RemotePoolDriver::new(
            scope,
            PoolSpec {
                id: pool_id,
                min_workers: count,
                max_workers: count,
                max_in_flight: count,
                resource_limit: resources_of(count),
            },
            7,
            bundle.as_ref().clone(),
        )
        .unwrap();
        let end = CancellationSource::new();
        if setup.script {
            pool.set_script_fea_provider(permission(&server.url, &end));
        }
        let received = Arc::new(Mutex::new(Vec::new()));
        let lost = Arc::new(Notify::new());
        let together = Arc::new(ConcurrencyGate::new(usize::from(setup.workers)));
        for ordinal in 0..setup.workers {
            pool.add_worker(Arc::new(SimulatingWorker {
                spec: WorkerSpec {
                    id: worker(ordinal),
                    pool_id,
                    resources: resources_of(1),
                    host: host_inventory(),
                },
                bundle: Arc::clone(&bundle),
                then: setup.then,
                foreign: setup.foreign,
                site: setup.site,
                together: Arc::clone(&together),
                calls: Mutex::default(),
                replies: Mutex::default(),
                received: Arc::clone(&received),
                stopped: Notify::new(),
                lost: Arc::clone(&lost),
                running: AtomicUsize::new(0),
            }))
            .await
            .unwrap();
        }
        Self {
            server,
            pool,
            end,
            received,
            lost,
            scope,
            pool_id,
            program,
            artifact,
        }
    }

    fn submit(&self, ordinal: u8) -> crate::RemoteTaskCompletion {
        let task = TaskId::derive(&[b"simulation", &[ordinal]]);
        let mut submission = submission(self.scope, self.pool_id, task, self.artifact);
        submission.request.resources.memory_bytes = MEMORY;
        self.pool.submit(submission, self.program.clone()).unwrap()
    }

    /// The end of one simulation: nothing, or the text of its failure.
    async fn simulate(&self) -> Result<(), String> {
        end_of(self.submit(0)).await
    }

    async fn until_permit_is_open(&self) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while self.pool_is_waiting() {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("the worker gets its permit");
    }

    fn pool_is_waiting(&self) -> bool {
        let received = self.received.lock().unwrap();
        !received
            .windows(b"fea_admission_reply".len())
            .any(|part| part == b"fea_admission_reply")
    }
}

async fn end_of(completion: crate::RemoteTaskCompletion) -> Result<(), String> {
    tokio::time::timeout(Duration::from_secs(20), completion.wait())
        .await
        .expect("the simulation ends")
        .map(|_| ())
        .map_err(|failure| format!("{failure:?}"))
}

fn resources_of(workers: u32) -> ResourceInventory {
    ResourceInventory {
        memory_bytes: MEMORY * u64::from(workers),
        ..inventory(1_000 * workers)
    }
}

fn worker(ordinal: u8) -> WorkerId {
    WorkerId::derive(&[b"simulating-worker", &[ordinal]])
}

/// The permission that the driver of a run creates for its workers.
fn permission(server: &str, end: &CancellationSource) -> crate::fea_proxy::Provider {
    super::super::fea_admission::for_workers_of_driver(
        &DriverAuthority {
            server_url: server.into(),
            run_id: "run-with-simulations".into(),
            org_id: crate::remote::test_ids::test_org_id(),
            project_id: "project".into(),
            allocation_lease_id: "allocation".into(),
            driver_lease_id: crate::remote::test_ids::test_driver_lease_id(1),
            fencing_token: 1,
            credential: CREDENTIAL.into(),
        },
        &runmat_execution_transport_native::control::ResourceRequest {
            cpu_millicores: 1_000,
            memory_bytes: 1024,
            scratch_bytes: 1024,
            accelerators: Vec::new(),
            maximum_wall_millis: 60_000,
        },
        60_000,
        super::super::fea_admission::AllocationClock::begin(),
        None,
        end.token(),
        tokio::sync::watch::channel(0).1,
    )
}

#[tokio::test]
async fn a_worker_of_the_run_gets_a_permit_and_gives_it_back() {
    let run = Run::begin(Setup::default()).await;
    run.simulate().await.unwrap();
    assert_eq!(run.server.actions(), ["leases", "settle"]);
    let requests = run.server.requests();
    assert!(requests.iter().all(|request| request.authenticated));
    assert_eq!(requests[1].body["outcome"], "completed");
    assert_eq!(requests[1].body["usedOps"]["solve"], "17");

    let received = String::from_utf8_lossy(&run.received.lock().unwrap()).into_owned();
    assert!(received.contains("fea_admission_reply"));
    for secret in [CREDENTIAL, run.server.url.as_str(), "drv_"] {
        assert!(!received.contains(secret), "the worker received {secret}");
    }
}

#[tokio::test]
async fn two_workers_simulate_at_the_same_time_with_a_permit_each() {
    let run = Run::begin(Setup {
        workers: 2,
        ..Setup::default()
    })
    .await;
    // No worker continues before both have their permit.
    let (first, second) = tokio::join!(end_of(run.submit(0)), end_of(run.submit(1)));
    first.unwrap();
    second.unwrap();
    let requests = run.server.requests();
    let runs = requests
        .iter()
        .filter(|request| request.action == "leases")
        .map(|request| request.body["runId"].as_str().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(runs.len(), 2, "each simulation has its own number");
    assert_eq!(run.server.outcomes(2).await, ["completed", "completed"]);
}

#[tokio::test]
async fn a_worker_of_another_run_gets_no_permit() {
    let run = Run::begin(Setup {
        foreign: true,
        ..Setup::default()
    })
    .await;
    let failure = run.simulate().await.unwrap_err();
    assert!(failure.contains("denied: LicenseInvalid"), "{failure}");
    assert_eq!(run.server.actions(), [""; 0]);
}

#[tokio::test]
async fn after_the_end_of_the_run_a_worker_gets_no_permit() {
    let run = Run::begin(Setup::default()).await;
    run.end.cancel(CancellationReason::Shutdown);
    let failure = run.simulate().await.unwrap_err();
    assert!(failure.contains("denied: LeaseExpired"), "{failure}");
    assert_eq!(run.server.actions(), [""; 0]);
}

#[tokio::test]
async fn a_program_that_is_not_a_worker_gets_no_permit() {
    // A program on its own computer asks for itself, not as a worker that got a task.
    let run = Run::begin(Setup {
        site: FeaRunSite::Local,
        ..Setup::default()
    })
    .await;
    let failure = run.simulate().await.unwrap_err();
    assert!(failure.contains("denied: LicenseInvalid"), "{failure}");
    assert_eq!(run.server.actions(), [""; 0]);

    // A program at the address of a worker that can't prove to be that worker.
    let listen = || {
        let CertifiedKey { cert, signing_key } =
            generate_simple_self_signed(vec!["runmat.execution".into()]).unwrap();
        let certificate = cert.der().to_vec();
        let listener = QuicOverlayListener::bind(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            vec![certificate.clone()],
            signing_key.serialize_der(),
            FrameLimits::default(),
        )
        .unwrap();
        (listener, certificate)
    };
    let (_worker, certificate_of_the_worker) = listen();
    let (stranger, _) = listen();
    let authority = stranger.local_addr().unwrap();
    let spec = WorkerSpec {
        id: worker(0),
        pool_id: run.pool_id,
        resources: inventory(1_000),
        host: host_inventory(),
    };
    let run_key =
        runmat_execution_artifact::encryption::RunKeyMaterial::from_entropy([5; 32]).unwrap();
    let server = run_remote_worker_quic(RemoteWorkerQuicRequest {
        listener: stranger,
        run_identity: "run-with-simulations".into(),
        worker: spec.clone(),
        driver_fence: 7,
        session_id: [7; 16],
        run_key: run_key.clone(),
        limits: FrameLimits::default(),
    });
    let endpoint = PinnedQuicEndpoint {
        authority,
        server_name: "runmat.execution".into(),
        certificate_der: certificate_of_the_worker,
    };
    let connection = QuicRemoteWorkerChannel::connect(
        super::super::RemoteWorkerChannelConfig {
            run_identity: "run-with-simulations".into(),
            node_identity: "node".into(),
            worker: spec,
            driver_fence: 7,
            session_id: [7; 16],
            run_key,
            limits: FrameLimits::default(),
        },
        &endpoint,
    );
    let connected = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::select! {
            connected = connection => connected.map(|_| ()),
            _ = async { let _ = server.await; std::future::pending::<()>().await } => unreachable!(),
        }
    })
    .await
    .expect("the driver refuses the connection");
    assert!(connected.is_err());
}

#[tokio::test]
async fn a_run_without_a_script_never_asks_the_server_for_its_workers() {
    let run = Run::begin(Setup {
        script: false,
        ..Setup::default()
    })
    .await;
    let failure = run.simulate().await.unwrap_err();
    assert!(failure.contains("denied: "), "{failure}");
    assert_eq!(run.server.actions(), [""; 0]);
}

#[tokio::test]
async fn a_refusal_of_the_server_reaches_the_worker() {
    let run = Run::begin(Setup {
        refusal: Some((
            "409 Conflict",
            json!({"error": {"code": "simulation.allowance_used", "details": {}}}),
        )),
        ..Setup::default()
    })
    .await;
    let failure = run.simulate().await.unwrap_err();
    assert!(failure.contains("denied: AllowanceUsed"), "{failure}");
    assert_eq!(run.server.actions(), ["leases"]);
}

#[tokio::test]
async fn a_simulation_that_fails_gives_its_permit_back() {
    let run = Run::begin(Setup {
        then: Then::Fail,
        ..Setup::default()
    })
    .await;
    let failure = run.simulate().await.unwrap_err();
    assert!(failure.contains("the solver stopped"), "{failure}");
    assert_eq!(run.server.outcomes(1).await, ["failed"]);
}

#[tokio::test]
async fn the_permit_of_a_lost_worker_is_given_back() {
    let run = Run::begin(Setup {
        then: Then::Compute,
        ..Setup::default()
    })
    .await;
    let completion = run.submit(0);
    run.until_permit_is_open().await;
    run.lost.notify_one();
    end_of(completion).await.unwrap_err();
    assert_eq!(run.server.outcomes(1).await, ["failed"]);
}

#[tokio::test]
async fn cancelling_the_run_gives_an_open_permit_back() {
    let run = Run::begin(Setup {
        then: Then::Compute,
        ..Setup::default()
    })
    .await;
    let completion = run.submit(0);
    run.until_permit_is_open().await;
    run.end.cancel(CancellationReason::User);
    run.pool.cancel(CancellationReason::User).unwrap();
    end_of(completion).await.unwrap_err();
    assert_eq!(run.server.outcomes(1).await, ["failed"]);
    assert_eq!(run.server.actions(), ["leases", "settle"]);
}

#[test]
fn only_the_simulations_of_a_script_use_the_permission_of_the_run() {
    use super::super::pool_execution::is_script;
    assert!(is_script(ExecutableForm::ExecutableUnitV4));
    for study in [
        ExecutableForm::AnalysisWorkload,
        ExecutableForm::MeshingWorkload,
    ] {
        assert!(!is_script(study));
    }
}

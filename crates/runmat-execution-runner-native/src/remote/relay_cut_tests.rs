//! Real workers and the real driver channel over a relay that cuts connections.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::{SinkExt as _, StreamExt as _};
use runmat_execution::identity::{ExecutionScopeId, PoolId, TaskId, WorkerId};
use runmat_execution::resource::ResourceInventory;
use runmat_execution_artifact::encryption::RunKeyMaterial;
use runmat_execution_runner::pool::PoolSpec;
use runmat_execution_runner::WorkerSpec;
use runmat_execution_transport_native::control::{
    DriverAuthority, DriverWorkerAllocation, DriverWorkerPool, HttpDriverControlPlane,
    ResourceRequest,
};
use runmat_execution_transport_native::frame::FrameLimits;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::Message;

use super::pool_execution::RemoteExecutionStop;
use super::pool_reconcile::{reconcile_workers, WorkerAuthorizationContext};
use super::pool_tests::{executable_bundle_of, inventory, object_reference, submission};
use super::quic_channel::RESPONSE_TIMEOUT;
use super::resumable_route::{
    connect_failure, connect_relay, ConnectFailure, FrameLink, RouteConnector, RouteLimits,
};
use super::test_ids::worker_allocation;
use super::worker_entry::{run_remote_worker_relay_cached_with_meshing, RemoteWorkerRelayRequest};
use super::worker_loss::{name_lost_worker, WORKER_LOST};
use super::{
    RelayRemoteWorkerChannel, RemotePoolDriver, RemoteWorkerChannel as _, RemoteWorkerChannelConfig,
};
use crate::NativeExecutionError;

const RUN: &str = "relay-cut";
const FENCE: u64 = 3;

/// `name/driver` or `name/worker`.
type Place = String;

#[derive(Default)]
struct Places {
    open: HashMap<Place, (u64, mpsc::UnboundedSender<Message>)>,
    occupied_until: HashMap<Place, tokio::time::Instant>,
    /// Names whose run is over.
    ended: HashSet<String>,
    accepted: HashMap<Place, usize>,
    next: u64,
}

/// The place that a path names, in the form of the tests or of the server.
fn place_of(path: &str) -> Place {
    match path.split_once("/workers/") {
        Some((_, rest)) => format!("{}/driver", rest.split('/').next().unwrap()),
        None => path.trim_start_matches('/').into(),
    }
}

/// One place per side, as the server's relay. Frames for an absent side are lost.
#[derive(Clone)]
struct Relay {
    base: String,
    places: Arc<Mutex<Places>>,
}

impl Relay {
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let relay = Self {
            base: format!("ws://{}", listener.local_addr().unwrap()),
            places: Arc::default(),
        };
        let serving = relay.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(serving.clone().serve(stream));
            }
        });
        relay
    }

    async fn serve(self, stream: tokio::net::TcpStream) {
        let mut taken = None;
        let (sender, mut outgoing) = mpsc::unbounded_channel();
        let accepted = tokio_tungstenite::accept_hdr_async(
            stream,
            |request: &Request, mut response: Response| {
                let place = place_of(request.uri().path());
                match self.take(&place, sender) {
                    Ok(id) => {
                        taken = Some((place, id));
                        let protocol = "Sec-WebSocket-Protocol";
                        if let Some(asked) = request.headers().get(protocol) {
                            response.headers_mut().insert(protocol, asked.clone());
                        }
                        Ok(response)
                    }
                    Err(code) => {
                        let body = format!(r#"{{"error":{{"code":"{code}"}}}}"#);
                        let mut refusal = ErrorResponse::new(Some(body));
                        *refusal.status_mut() =
                            tokio_tungstenite::tungstenite::http::StatusCode::CONFLICT;
                        Err(refusal)
                    }
                }
            },
        )
        .await;
        let (Ok(socket), Some((place, id))) = (accepted, taken) else {
            return;
        };
        let peer = match place.rsplit_once('/').unwrap() {
            (name, "driver") => format!("{name}/worker"),
            (name, _) => format!("{name}/driver"),
        };
        let (mut sink, mut source) = socket.split();
        // The server reads nothing from a side before the other one has joined.
        let mut joined = false;
        loop {
            tokio::select! {
                () = self.first_joining(&peer), if !joined => joined = true,
                message = outgoing.recv() => match message {
                    Some(message) => if sink.send(message).await.is_err() { break },
                    // Cut: the socket is dropped without a close message.
                    None => break,
                },
                message = source.next(), if joined => match message {
                    Some(Ok(message @ Message::Binary(_))) => {
                        if let Some((_, peer)) = self.places.lock().unwrap().open.get(&peer) {
                            let _ = peer.send(message);
                        }
                    }
                    Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                    Some(Ok(_)) => {}
                },
            }
        }
        let mut places = self.places.lock().unwrap();
        if places.open.get(&place).is_some_and(|(open, _)| *open == id) {
            places.open.remove(&place);
        }
    }

    fn take(
        &self,
        place: &str,
        sender: mpsc::UnboundedSender<Message>,
    ) -> Result<u64, &'static str> {
        let mut places = self.places.lock().unwrap();
        if places.ended.contains(place.rsplit_once('/').unwrap().0) {
            return Err("execution.relay_unavailable");
        }
        let held = places
            .occupied_until
            .get(place)
            .is_some_and(|until| tokio::time::Instant::now() < *until);
        if held || places.open.contains_key(place) {
            return Err("execution.relay_role_connected");
        }
        places.next += 1;
        let id = places.next;
        places.open.insert(place.into(), (id, sender));
        *places.accepted.entry(place.into()).or_default() += 1;
        Ok(id)
    }

    fn cut(&self, place: &str, occupied_for: Duration) {
        let mut places = self.places.lock().unwrap();
        places.open.remove(place);
        places
            .occupied_until
            .insert(place.into(), tokio::time::Instant::now() + occupied_for);
    }

    /// The run of this name is over: both places are gone for good.
    fn end(&self, name: &str) {
        self.places.lock().unwrap().ended.insert(name.into());
        for side in ["driver", "worker"] {
            self.cut(&format!("{name}/{side}"), Duration::ZERO);
        }
    }

    fn accepted(&self, place: &str) -> usize {
        self.places
            .lock()
            .unwrap()
            .accepted
            .get(place)
            .copied()
            .unwrap_or_default()
    }

    /// Waits until `place` was taken for the first time.
    async fn first_joining(&self, place: &str) {
        while self.accepted(place) == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn url(&self, place: &str) -> String {
        format!("{}/{place}", self.base)
    }
}

struct WorkerConnector(String);

#[async_trait]
impl RouteConnector for WorkerConnector {
    async fn connect(&self, _: u64) -> Result<Arc<dyn FrameLink>, ConnectFailure> {
        connect_relay(&self.0, &[], FrameLimits::default())
            .await
            .map_err(connect_failure)
    }
}

struct Fixture {
    relay: Relay,
    scope_id: ExecutionScopeId,
    pool_id: PoolId,
    key: RunKeyMaterial,
    resources: ResourceInventory,
    route_limits: RouteLimits,
    response_timeout: Duration,
}

impl Fixture {
    async fn new() -> Self {
        Self {
            relay: Relay::start().await,
            scope_id: ExecutionScopeId::derive(&[b"relay-cut-scope"]),
            pool_id: PoolId::derive(&[b"relay-cut-pool"]),
            key: RunKeyMaterial::from_entropy([47; 32]).unwrap(),
            resources: inventory(1_000),
            route_limits: RouteLimits::default(),
            response_timeout: RESPONSE_TIMEOUT,
        }
    }

    /// Every time of the connection is a twentieth of its real length.
    async fn hurried() -> Self {
        let real = RouteLimits::default();
        Self {
            route_limits: RouteLimits {
                sign_of_life: real.sign_of_life / 20,
                silence: real.silence / 20,
                restore_within: real.restore_within / 20,
                retry_pauses: vec![Duration::from_millis(200)],
                ..real
            },
            response_timeout: RESPONSE_TIMEOUT / 20,
            ..Self::new().await
        }
    }

    fn worker(&self, name: &str) -> WorkerSpec {
        WorkerSpec {
            id: WorkerId::derive(&[RUN.as_bytes(), name.as_bytes()]),
            pool_id: self.pool_id,
            resources: self.resources.clone(),
            host: crate::test_support::host_inventory(),
        }
    }

    fn pool(&self, workers: u32, bundle: Vec<u8>) -> Arc<RemotePoolDriver> {
        RemotePoolDriver::new(
            self.scope_id,
            PoolSpec {
                id: self.pool_id,
                min_workers: 1,
                max_workers: workers,
                max_in_flight: workers,
                resource_limit: inventory(1_000 * workers),
            },
            FENCE,
            bundle,
        )
        .unwrap()
    }

    fn session(name: &str) -> [u8; 16] {
        super::worker_env::session_id(RUN, name)
    }

    async fn run_worker(&self, name: &str, resumes: bool) -> crate::NativeExecutionResult<()> {
        let url = self.relay.url(&format!("{name}/worker"));
        run_remote_worker_relay_cached_with_meshing(
            RemoteWorkerRelayRequest {
                url: &url,
                headers: &[],
                run_identity: RUN.into(),
                worker: self.worker(name),
                driver_fence: FENCE,
                session_id: Self::session(name),
                run_key: self.key.clone(),
                limits: FrameLimits::default(),
                ready_v1: true,
            },
            None,
            None,
            None,
            resumes.then(|| Box::new(WorkerConnector(url.clone())) as Box<dyn RouteConnector>),
            self.route_limits.clone(),
        )
        .await
    }

    async fn connect(&self, name: &str) -> Arc<RelayRemoteWorkerChannel> {
        // As on the server, the worker is there first. What it sends right away must arrive
        // however long the main program takes to join.
        self.relay.first_joining(&format!("{name}/worker")).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        RelayRemoteWorkerChannel::connect_within(
            &self.relay.url(&format!("{name}/driver")),
            &[],
            RemoteWorkerChannelConfig {
                run_identity: RUN.into(),
                node_identity: format!("node-{name}"),
                worker: self.worker(name),
                driver_fence: FENCE,
                session_id: Self::session(name),
                run_key: self.key.clone(),
                limits: FrameLimits::default(),
            },
            self.route_limits.clone(),
            self.response_timeout,
        )
        .await
        .unwrap()
    }
}

fn busy(seconds: u32) -> String {
    format!(
        "function y = answer(); t = tic; n = 0; while toc(t) < {seconds}; n = n + 1; end; y = 42; end\n"
    )
}

/// One worker loses either side's connection every 2.5 s while it computes and
/// moves objects. The other worker of the run doesn't notice.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_worker_keeps_its_task_through_cuts_and_the_others_do_not_notice() {
    let fixture = Fixture::new().await;
    let (program, artifact, bundle) = executable_bundle_of(&busy(20)).await;
    let pool = fixture.pool(2, bundle);
    let client = async {
        let mut channels = Vec::new();
        for name in ["cut", "quiet"] {
            let channel = fixture.connect(name).await;
            pool.add_worker(channel.clone()).await.unwrap();
            channels.push(channel);
        }
        let completions = [1_u8, 2].map(|ordinal| {
            let task = TaskId::derive(&[b"relay-cut-task", &[ordinal]]);
            let submission = submission(fixture.scope_id, fixture.pool_id, task, artifact);
            (task, pool.submit(submission, program.clone()).unwrap())
        });
        let done = AtomicBool::new(false);
        let cuts = async {
            let mut round = 0;
            while !done.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(2500)).await;
                let sides: &[&str] = match round % 3 {
                    0 => &["cut/driver"],
                    1 => &["cut/worker"],
                    _ => &["cut/driver", "cut/worker"],
                };
                for side in sides {
                    fixture.relay.cut(side, Duration::ZERO);
                }
                round += 1;
                // The route restores its connection; the worker stays known.
                tokio::time::sleep(Duration::from_millis(20)).await;
                let worker = fixture.worker("cut").id;
                assert!(pool.worker_is_ready_and_routed(worker).await);
                assert!(!pool.worker_was_lost(worker));
            }
        };
        let transfers = async {
            let mut moved = 0;
            while !done.load(Ordering::SeqCst) {
                let bytes = vec![moved as u8; 700 * 1024];
                let reference = object_reference(RUN, &bytes);
                let receipt = channels[0]
                    .transfer_object(reference.clone(), &bytes)
                    .await
                    .unwrap();
                assert!(receipt.complete);
                assert_eq!(channels[0].download_object(reference).await.unwrap(), bytes);
                moved += 1;
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            assert!(moved > 3, "{moved}");
        };
        let results = async {
            let mut results = Vec::new();
            for (task, completion) in completions {
                let success = completion.wait().await.unwrap();
                let (outputs, _) = success.values().expect("ordinary result");
                results.push(format!("{outputs:?}"));
                assert_eq!(pool.snapshot().tasks[&task].attempt_count, 1);
            }
            assert_eq!(results[0], results[1]);
            done.store(true, Ordering::SeqCst);
        };
        tokio::join!(cuts, transfers, results);
        for side in ["driver", "worker"] {
            assert!(
                fixture.relay.accepted(&format!("cut/{side}")) >= 4,
                "{side}"
            );
            assert_eq!(fixture.relay.accepted(&format!("quiet/{side}")), 1);
        }
        for channel in channels {
            channel.drain().await.unwrap();
        }
    };
    let (cut, quiet, ()) = tokio::join!(
        fixture.run_worker("cut", true),
        fixture.run_worker("quiet", true),
        client
    );
    cut.unwrap();
    quiet.unwrap();
}

/// The place of the old connection stays occupied for a while, and a cancel
/// given in that time still arrives.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_during_an_interruption_arrives_after_it() {
    let fixture = Fixture::new().await;
    let (program, artifact, bundle) = executable_bundle_of(&busy(600)).await;
    let pool = fixture.pool(1, bundle);
    let client = async {
        let channel = fixture.connect("cancel").await;
        pool.add_worker(channel.clone()).await.unwrap();
        let task = TaskId::derive(&[b"relay-cancel-task"]);
        let submission = submission(fixture.scope_id, fixture.pool_id, task, artifact);
        let completion = pool.submit(submission, program).unwrap();
        tokio::time::sleep(Duration::from_secs(3)).await;
        for side in ["cancel/worker", "cancel/driver"] {
            fixture.relay.cut(side, Duration::from_secs(8));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
        pool.cancel(runmat_execution::CancellationReason::User)
            .unwrap();
        let outcome = tokio::time::timeout(Duration::from_secs(40), completion.wait())
            .await
            .expect("the cancel reaches the worker");
        assert!(outcome.is_err());
        assert_eq!(
            pool.snapshot().tasks[&task].state,
            runmat_execution::state::TaskState::Cancelled
        );
        channel.drain().await.unwrap();
    };
    let (worker, ()) = tokio::join!(fixture.run_worker("cancel", true), client);
    worker.unwrap();
}

/// A worker that never announced the ability ends with its connection, and the
/// driver says so at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_worker_that_cannot_restore_ends_as_before() {
    let fixture = Fixture::new().await;
    let (program, artifact, bundle) = executable_bundle_of(&busy(3)).await;
    let pool = fixture.pool(1, bundle);
    let client = async {
        let channel = fixture.connect("old").await;
        pool.add_worker(channel).await.unwrap();
        let task = TaskId::derive(&[b"relay-old-task"]);
        let submission = submission(fixture.scope_id, fixture.pool_id, task, artifact);
        let completion = pool.submit(submission, program).unwrap();
        tokio::time::sleep(Duration::from_secs(1)).await;
        for side in ["old/worker", "old/driver"] {
            fixture.relay.cut(side, Duration::ZERO);
        }
        let failure = tokio::time::timeout(Duration::from_secs(10), completion.wait())
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            format!("{failure:?}").contains("can't restore it"),
            "{failure:?}"
        );
        let worker = fixture.worker("old").id;
        assert!(!pool.worker_is_ready_and_routed(worker).await);
        assert!(pool.worker_was_lost(worker));
    };
    let (worker, ()) = tokio::join!(fixture.run_worker("old", false), client);
    assert!(worker.is_err());
}

/// The server says that the run is over: the worker ends at once, without the
/// five minutes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_worker_ends_at_once_when_its_run_is_over() {
    let fixture = Fixture::new().await;
    let (program, artifact, bundle) = executable_bundle_of(&busy(600)).await;
    let pool = fixture.pool(1, bundle);
    let client = async {
        let channel = fixture.connect("over").await;
        pool.add_worker(channel).await.unwrap();
        let task = TaskId::derive(&[b"relay-over-task"]);
        let submission = submission(fixture.scope_id, fixture.pool_id, task, artifact);
        let completion = pool.submit(submission, program).unwrap();
        tokio::time::sleep(Duration::from_secs(2)).await;
        fixture.relay.end("over");
        assert!(completion.wait().await.is_err());
    };
    let both = async { tokio::join!(fixture.run_worker("over", true), client) };
    let (worker, ()) = tokio::time::timeout(Duration::from_secs(60), both)
        .await
        .expect("neither side waits for the other");
    assert!(worker.is_err());
}

/// A task that computes for longer than a worker may take to answer finishes: the worker's own
/// process keeps saying that it is there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_that_says_nothing_while_it_computes_finishes() {
    let fixture = Fixture::hurried().await;
    let (program, artifact, bundle) = executable_bundle_of(&busy(12)).await;
    let pool = fixture.pool(1, bundle);
    let client = async {
        let channel = fixture.connect("silent").await;
        pool.add_worker(channel.clone()).await.unwrap();
        let task = TaskId::derive(&[b"relay-silent-task"]);
        let submission = submission(fixture.scope_id, fixture.pool_id, task, artifact);
        let begun = tokio::time::Instant::now();
        let success = pool
            .submit(submission, program)
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert!(success.values().is_some());
        assert!(begun.elapsed() > 3 * fixture.response_timeout);
        assert_eq!(pool.snapshot().tasks[&task].attempt_count, 1);
        channel.drain().await.unwrap();
    };
    let (worker, ()) = tokio::join!(fixture.run_worker("silent", true), client);
    worker.unwrap();
}

/// The same kind of task, and its worker is gone without a word. The machine and the relay are
/// still there, and the run does not wait for the end of the task or for a time limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_worker_ends_its_silent_task() {
    let fixture = Fixture::hurried().await;
    let (program, artifact, bundle) = executable_bundle_of(&busy(10)).await;
    let pool = fixture.pool(1, bundle);
    let (kill, killed) = tokio::sync::oneshot::channel::<()>();
    let worker = async {
        tokio::select! {
            ended = fixture.run_worker("killed", true) => panic!("{ended:?}"),
            _ = killed => fixture.relay.cut("killed/worker", Duration::ZERO),
        }
    };
    let client = async {
        let channel = fixture.connect("killed").await;
        pool.add_worker(channel).await.unwrap();
        let task = TaskId::derive(&[b"relay-killed-task"]);
        let submission = submission(fixture.scope_id, fixture.pool_id, task, artifact);
        let completion = pool.submit(submission, program).unwrap();
        // The task has outlasted the time for an answer when its worker goes.
        tokio::time::sleep(2 * fixture.response_timeout).await;
        assert!(!pool.worker_was_lost(fixture.worker("killed").id));
        kill.send(()).unwrap();
        let bound = fixture.route_limits.restore_within + 2 * fixture.response_timeout;
        let outcome = tokio::time::timeout(bound, completion.wait())
            .await
            .expect("the run does not wait for a worker that is gone");
        assert!(outcome.is_err());
        // The run names the lost worker as its reason.
        assert!(pool.worker_was_lost(fixture.worker("killed").id));
        assert_eq!(
            pool.snapshot().tasks[&task].state,
            runmat_execution::state::TaskState::Indeterminate
        );
        let error = NativeExecutionError::Protocol(outcome.unwrap_err().to_string());
        assert!(matches!(
            name_lost_worker(&pool, Err(error)),
            Ok(Err(RemoteExecutionStop::Indeterminate(message))) if message == WORKER_LOST
        ));
    };
    tokio::join!(worker, client);
}

/// A task that would never end stops at the end of the run, and the limit is the reason given.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_that_never_ends_stops_at_the_time_limit() {
    let fixture = Fixture::hurried().await;
    let (program, artifact, bundle) = executable_bundle_of(&busy(600)).await;
    let pool = fixture.pool(1, bundle);
    let client = async {
        let channel = fixture.connect("endless").await;
        pool.add_worker(channel.clone()).await.unwrap();
        let task = TaskId::derive(&[b"relay-endless-task"]);
        let mut submission = submission(fixture.scope_id, fixture.pool_id, task, artifact);
        let limit = 3 * fixture.response_timeout;
        let begun = tokio::time::Instant::now();
        let deadline = super::fea_admission::now() + limit.as_millis() as u64;
        submission.request.deadline_unix_millis = Some(deadline);
        let completion = pool.submit(submission, program).unwrap();
        // The main program's loop drives the clock of the pool in the same way.
        let clock = async {
            loop {
                pool.tick().unwrap();
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        };
        let outcome = tokio::select! {
            outcome = completion.wait() => outcome,
            () = clock => unreachable!(),
        };
        let result = outcome.map_err(|error| error.to_string());
        assert!(result.is_err());
        let elapsed = begun.elapsed();
        assert!(super::fea_admission::now() >= deadline, "{elapsed:?}");
        assert!(
            elapsed < limit + 5 * fixture.response_timeout,
            "{elapsed:?}"
        );
        let evidence = pool.task_execution_evidence(task).unwrap();
        let failure =
            crate::task_outcome::NativeTaskFailure::from_scheduler(&evidence, &result).unwrap();
        assert_eq!(
            failure.error().to_string(),
            crate::limit_text::cluster_time()
        );
        channel.drain().await.unwrap();
    };
    let (worker, ()) = tokio::join!(fixture.run_worker("endless", true), client);
    worker.unwrap();
}

/// The passes of the main program over its allocations: one that can't join is
/// tried again and holds up no other, and one whose worker is lost is left alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pass_over_the_allocations_keeps_the_faults_of_one_worker_to_itself() {
    let request = ResourceRequest {
        cpu_millicores: 1_000,
        memory_bytes: 3 * 1024 * 1024,
        scratch_bytes: 3 * 1024 * 1024,
        accelerators: Vec::new(),
        maximum_wall_millis: 180_000,
    };
    let mut fixture = Fixture::new().await;
    fixture.resources = super::pool_resources::inventory(&request, &[]).unwrap();
    let (_, _, bundle) = executable_bundle_of(&busy(1)).await;
    let mut limit = fixture.resources.clone();
    limit.cpu_millicores *= 2;
    limit.memory_bytes *= 2;
    limit.scratch_bytes *= 2;
    let pool = RemotePoolDriver::new_with_value_scope(
        fixture.scope_id,
        PoolSpec {
            id: fixture.pool_id,
            min_workers: 1,
            max_workers: 2,
            max_in_flight: 2,
            resource_limit: limit,
        },
        FENCE,
        bundle,
        RUN,
    )
    .unwrap();
    let authority = DriverAuthority {
        server_url: fixture.relay.base.replace("ws://", "http://"),
        run_id: RUN.into(),
        org_id: super::test_ids::test_org_id(),
        project_id: "project-1".into(),
        allocation_lease_id: "driver-allocation".into(),
        driver_lease_id: super::test_ids::test_driver_lease_id(FENCE),
        fencing_token: FENCE,
        credential: "relay-cut-credential".into(),
    };
    // Every worker has its key already, so no pass asks the server.
    let control = HttpDriverControlPlane::new(authority.server_url.clone()).unwrap();
    let workers = [("steady", 51), ("late", 52)]
        .map(|(name, entropy)| DriverWorkerAllocation {
            run_key_envelope_authorized: true,
            ..worker_allocation(RUN, name, entropy, &request)
        })
        .to_vec();
    let worker_pool = DriverWorkerPool {
        generation: 1,
        desired_workers: 2,
        resources: request,
        workers,
    };
    let client = async {
        for name in ["steady/worker", "late/worker"] {
            fixture.relay.first_joining(name).await;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        let context = WorkerAuthorizationContext {
            authority: &authority,
            run_key: &fixture.key,
            ready_v1: true,
        };
        let mut registered = HashMap::new();
        let names = |registered: &HashMap<String, WorkerId>| {
            let mut names = registered.keys().cloned().collect::<Vec<_>>();
            names.sort();
            names
        };
        macro_rules! pass {
            () => {
                reconcile_workers(
                    &control,
                    &context,
                    fixture.pool_id,
                    &pool,
                    &worker_pool,
                    &mut registered,
                )
                .await
                .unwrap()
            };
        }
        // Something else holds the place of the second worker.
        fixture.relay.cut("late/driver", Duration::from_secs(3600));
        pass!();
        assert_eq!(names(&registered), ["steady"]);
        // What a person reads when no worker joins in time.
        let fault = pool.last_admission_fault().expect("the fault is kept");
        assert!(fault.contains("execution.relay_role_connected"), "{fault}");
        fixture.relay.cut("late/driver", Duration::ZERO);
        pass!();
        assert_eq!(names(&registered), ["late", "steady"]);
        assert_eq!(pool.last_admission_fault(), None);

        // An interruption changes nothing for a worker that can restore.
        fixture.relay.cut("steady/driver", Duration::from_secs(2));
        pass!();
        assert_eq!(names(&registered), ["late", "steady"]);

        // The second worker can't, so it's lost, once and for all.
        fixture.relay.cut("late/worker", Duration::ZERO);
        fixture.relay.cut("late/driver", Duration::ZERO);
        let late = fixture.worker("late").id;
        // As a task on it that fails with the connection.
        pool.remove_worker(late, true).await.unwrap();
        for _ in 0..3 {
            pass!();
            assert_eq!(names(&registered), ["steady"]);
        }
        assert!(pool.worker_was_lost(late));
        assert_eq!(fixture.relay.accepted("late/driver"), 1);
        pool.remove_worker(fixture.worker("steady").id, false)
            .await
            .unwrap();
        fixture.relay.end("steady");
    };
    let all = async {
        tokio::join!(
            fixture.run_worker("steady", true),
            fixture.run_worker("late", false),
            client
        )
    };
    let (_, late, ()) = tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("both workers end");
    assert!(late.is_err());
}

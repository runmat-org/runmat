#![cfg(unix)]
//! A driver waits for the signed end of each clock observation. The service brings it to the
//! server as soon as the driver says that it is demanded, and otherwise with its heartbeat.

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::PermissionsExt as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use runmat_execution::security::{
    EndpointIdentitySigner, NodeClockEndV1, NodeClockStartRequestV1, NodeClockStartV1,
};
use runmat_execution_transport_native::control::{
    AllocationRole, ClockNodeDemandV1, ClockNodeHeartbeatResponseV1, DriverBootstrapCredential,
    EnrolledNode, EnrollmentRequest, NodeAllocation, NodeControlPlane, NodeHeartbeat, NodeStatus,
    ResourceRequest, RotatedCredential, WorkerBootstrapCredential,
};
use runmat_execution_transport_native::{TransportError, TransportResult};
use runmat_node_agent::enrollment::{CredentialStore, NodeCredential};
use runmat_node_agent::service::{NodeAgentService, Shutdown};
use runmat_node_agent::AgentConfig;
use runmat_process_host::is_process_alive;

/// The interval in the settings file of every installed service.
const INSTALLED: Duration = Duration::from_secs(15);

#[derive(Default)]
struct Observation {
    start: Option<NodeClockStartV1>,
    demanded: bool,
    end: Option<NodeClockEndV1>,
}

struct Server {
    drivers: Vec<&'static str>,
    wall: Duration,
    accepted: Mutex<BTreeSet<String>>,
    /// How often the start data of a driver is refused, because its files are not there yet.
    not_ready: AtomicU32,
    silent: AtomicBool,
    hangs: AtomicBool,
    heartbeats: Mutex<Vec<Instant>>,
    listings: AtomicU32,
    observations: Mutex<BTreeMap<[u8; 16], Observation>>,
    /// The starts that the node agent has sent itself.
    sent_starts: Mutex<Vec<([u8; 16], Instant)>>,
}

impl Server {
    fn new(drivers: &[&'static str]) -> Self {
        Self {
            drivers: drivers.to_vec(),
            wall: Duration::from_secs(600),
            accepted: Default::default(),
            not_ready: AtomicU32::new(0),
            silent: AtomicBool::new(false),
            hangs: AtomicBool::new(false),
            heartbeats: Default::default(),
            listings: AtomicU32::new(0),
            observations: Default::default(),
            sent_starts: Default::default(),
        }
    }

    fn heartbeats_since(&self, since: Instant) -> usize {
        let heartbeats = self.heartbeats.lock().unwrap();
        heartbeats.iter().filter(|at| **at >= since).count()
    }

    /// The driver has sent its start and demands the end.
    fn demand(&self, start: NodeClockStartV1) {
        let id = start.owner.observation_id;
        let mut observations = self.observations.lock().unwrap();
        let observation = observations.entry(id).or_default();
        observation.start = Some(start);
        observation.demanded = true;
    }

    fn end(&self, id: &[u8; 16]) -> Option<NodeClockEndV1> {
        self.observations.lock().unwrap().get(id)?.end.clone()
    }
}

#[async_trait]
impl NodeControlPlane for Server {
    async fn enroll(&self, _: EnrollmentRequest) -> TransportResult<EnrolledNode> {
        unreachable!()
    }

    async fn heartbeat(&self, _: NodeHeartbeat) -> TransportResult<NodeStatus> {
        unreachable!()
    }

    async fn clock_heartbeat(
        &self,
        _: NodeHeartbeat,
        starts: Vec<NodeClockStartV1>,
        ends: Vec<NodeClockEndV1>,
        confirms: Vec<[u8; 16]>,
    ) -> TransportResult<ClockNodeHeartbeatResponseV1> {
        self.heartbeats.lock().unwrap().push(Instant::now());
        if self.hangs.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_secs(15)).await;
        }
        if self.silent.load(Ordering::SeqCst) || self.hangs.load(Ordering::SeqCst) {
            return Err(TransportError::Unavailable("no answer".into()));
        }
        let mut observations = self.observations.lock().unwrap();
        for start in &starts {
            let id = start.owner.observation_id;
            self.sent_starts.lock().unwrap().push((id, Instant::now()));
            let known = observations.entry(id).or_default();
            assert!(known.end.is_none(), "a start was sent after its end");
            assert!(known.start.as_ref().is_none_or(|known| known == start));
            known.start = Some(start.clone());
        }
        for end in &ends {
            let known = observations.get_mut(&end.owner.observation_id).unwrap();
            assert!(known.demanded, "an end was sent without a demand");
            assert!(known.end.as_ref().is_none_or(|known| known == end));
            end.measured_wall_millis(known.start.as_ref().unwrap())
                .unwrap();
            known.end = Some(end.clone());
        }
        let demands = observations
            .iter()
            .filter(|(_, known)| known.demanded && known.end.is_none())
            .map(|(id, known)| ClockNodeDemandV1 {
                start_receipt: known.start.clone().unwrap(),
                demand_challenge: *id,
            })
            .collect();
        let open = observations.values().filter(|known| known.end.is_none());
        Ok(ClockNodeHeartbeatResponseV1 {
            node: NodeStatus {
                state: "active".into(),
                credential_epoch: 1,
                lease_epoch: 1,
            },
            open_observer_count: u32::try_from(open.count()).unwrap(),
            demands,
            acked_start_ids: starts.iter().map(|s| s.owner.observation_id).collect(),
            acked_end_ids: ends.iter().map(|end| end.owner.observation_id).collect(),
            acked_release_confirm_ids: confirms,
        })
    }

    async fn rotate_credential(&self, _: &NodeHeartbeat) -> TransportResult<RotatedCredential> {
        unreachable!()
    }

    async fn allocations(&self, _: &NodeHeartbeat) -> TransportResult<Vec<NodeAllocation>> {
        self.listings.fetch_add(1, Ordering::SeqCst);
        let accepted = self.accepted.lock().unwrap();
        let listed = self.drivers.iter().map(|id| NodeAllocation {
            id: (*id).into(),
            run_id: format!("run-of-{id}"),
            project_id: "project-1".into(),
            queue: "default".into(),
            resources: ResourceRequest {
                cpu_millicores: 1,
                memory_bytes: 1024 * 1024 * 1024,
                scratch_bytes: 1024,
                accelerators: Vec::new(),
                maximum_wall_millis: u64::try_from(self.wall.as_millis()).unwrap(),
            },
            accelerator_devices: Vec::new(),
            role: AllocationRole::Driver,
            state: if accepted.contains(*id) {
                "active"
            } else {
                "offered"
            }
            .into(),
            fencing_token: 1,
            expires_at_millis: 4_000_000_000_000,
        });
        Ok(listed.collect())
    }

    async fn accept(&self, _: &NodeHeartbeat, lease: &NodeAllocation) -> TransportResult<()> {
        self.accepted.lock().unwrap().insert(lease.id.clone());
        Ok(())
    }

    async fn publish_endpoint_identity(
        &self,
        _: &NodeHeartbeat,
        _: &NodeAllocation,
        _: runmat_execution::security::EndpointIdentityEvidence,
    ) -> TransportResult<()> {
        Ok(())
    }

    async fn driver_bootstrap(
        &self,
        heartbeat: &NodeHeartbeat,
        allocation: &NodeAllocation,
    ) -> TransportResult<DriverBootstrapCredential> {
        let waits = |left: u32| left.checked_sub(1);
        let refused = self
            .not_ready
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, waits);
        if refused.is_ok() {
            return Err(TransportError::NotReady);
        }
        Ok(DriverBootstrapCredential {
            run_id: allocation.run_id.clone(),
            org_id: heartbeat.org_id.clone(),
            project_id: allocation.project_id.clone(),
            allocation_lease_id: allocation.id.clone(),
            driver_lease_id: "driver-lease-1".into(),
            fencing_token: 1,
            credential: "driver-credential".into(),
            ready_v1: false,
            expires_at_millis: allocation.expires_at_millis,
        })
    }

    async fn worker_bootstrap(
        &self,
        _: &NodeHeartbeat,
        _: &NodeAllocation,
    ) -> TransportResult<WorkerBootstrapCredential> {
        unreachable!()
    }

    async fn release(&self, _: &NodeHeartbeat, _: &NodeAllocation) -> TransportResult<()> {
        Ok(())
    }

    async fn complete_drain(&self, _: &NodeHeartbeat) -> TransportResult<()> {
        Ok(())
    }
}

struct Node {
    server: Arc<Server>,
    directory: tempfile::TempDir,
    shutdown: Shutdown,
    running: tokio::task::JoinHandle<runmat_node_agent::AgentResult<()>>,
}

impl Node {
    fn start(server: Server, heartbeat_interval: Duration) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let executable = directory.path().join("run.sh");
        let script = "#!/bin/bash\nenv | grep ^RUNMAT_EXECUTION_\necho pid=$$\nexec sleep 300\n";
        std::fs::write(&executable, script).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let state_directory = directory.path().join("state");
        std::fs::create_dir(&state_directory).unwrap();
        let secret = [19; 32];
        let signer = EndpointIdentitySigner::from_secret(secret).unwrap();
        let server_url = "http://127.0.0.1:1";
        CredentialStore::new(&state_directory)
            .claim()
            .unwrap()
            .store(&NodeCredential {
                server_endpoint: runmat_node_agent::config::ServerEndpoint::parse(server_url)
                    .unwrap(),
                node_id: "node-1".into(),
                cluster_id: "cluster-1".into(),
                org_id: "org-1".into(),
                identity_secret: URL_SAFE_NO_PAD.encode(secret),
                identity_public_key: signer.public_key().to_vec(),
                identity_fingerprint: signer.fingerprint(),
                credential: "c".repeat(43),
                credential_epoch: 1,
                lease_epoch: 1,
            })
            .unwrap();
        let config = AgentConfig {
            state_directory,
            server_url: server_url.into(),
            runmat_executable: executable,
            heartbeat_interval,
            heartbeat_ttl: Duration::from_secs(600),
            drain_timeout: Duration::from_millis(100),
            maximum_allocations: None,
            trust_tier: runmat_execution::security::ExecutionTrustTier::CustomerTrusted,
        };
        let server = Arc::new(server);
        let service = NodeAgentService::load(config, server.clone()).unwrap();
        let shutdown = Shutdown::default();
        let running = tokio::spawn(service.run(shutdown.subscribe()));
        Self {
            server,
            directory,
            shutdown,
            running,
        }
    }

    async fn driver(&self, allocation_id: &str) -> Driver {
        let allocations = self.directory.path().join("state/allocations");
        let log = allocations.join(allocation_id).join("stdout.log");
        let printed = within(Duration::from_secs(20), || {
            let printed = std::fs::read_to_string(&log).unwrap_or_default();
            printed.contains("pid=").then_some(printed)
        })
        .await;
        let lines = printed.lines().filter_map(|line| line.split_once('='));
        Driver {
            allocation_id: allocation_id.into(),
            environment: lines
                .map(|(name, value)| (name.into(), value.into()))
                .collect(),
        }
    }

    async fn stop(self) {
        assert!(!self.running.is_finished(), "the service ended");
        self.shutdown.trigger();
        self.running.await.unwrap().unwrap();
    }
}

/// The part of a driver that observes a wave.
struct Driver {
    allocation_id: String,
    environment: BTreeMap<String, String>,
}

impl Driver {
    fn value(&self, name: &str) -> &str {
        &self.environment[&format!("RUNMAT_EXECUTION_{name}")]
    }

    fn nonce(&self, name: &str) -> [u8; 16] {
        let bytes = URL_SAFE_NO_PAD.decode(self.value(name)).unwrap();
        bytes.try_into().unwrap()
    }

    async fn begin(&self, observation_id: [u8; 16]) -> NodeClockStartV1 {
        let request = NodeClockStartRequestV1 {
            schema_version: 1,
            run_id: self.value("RUN_ID").into(),
            driver_allocation_lease_id: self.allocation_id.clone(),
            driver_allocation_fence: 1,
            driver_process_launch_nonce: self.nonce("DRIVER_PROCESS_NONCE"),
            observation_id,
            clock_domain_nonce: self.nonce("CLOCK_DOMAIN_NONCE"),
        };
        let name = format!("{}.json", URL_SAFE_NO_PAD.encode(observation_id));
        let requests = PathBuf::from(self.value("CLOCK_REQUEST_DIRECTORY"));
        std::fs::write(
            requests.join(".pending"),
            serde_json::to_vec(&request).unwrap(),
        )
        .unwrap();
        std::fs::rename(requests.join(".pending"), requests.join(&name)).unwrap();
        let receipt = PathBuf::from(self.value("CLOCK_RECEIPT_DIRECTORY")).join(name);
        within(Duration::from_secs(2), || {
            serde_json::from_slice(&std::fs::read(&receipt).ok()?).ok()
        })
        .await
    }

    fn signal(&self, name: &str) {
        let directory = PathBuf::from(self.value("NODE_SIGNAL_DIRECTORY"));
        std::fs::write(directory.join(name), "").unwrap();
    }

    fn is_alive(&self) -> bool {
        is_process_alive(self.environment["pid"].parse().unwrap())
    }
}

async fn within<T>(bound: Duration, mut attempt: impl FnMut() -> Option<T>) -> T {
    let waiting = Instant::now();
    loop {
        if let Some(value) = attempt() {
            return value;
        }
        assert!(waiting.elapsed() < bound, "not within {bound:?}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_ends_of_two_drivers_arrive_between_two_heartbeats() {
    let node = Node::start(Server::new(&["lease-1", "lease-2"]), INSTALLED);
    let drivers = [node.driver("lease-1").await, node.driver("lease-2").await];
    // The round that started them ends now.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let began = Instant::now();
    let listings = node.server.listings.load(Ordering::SeqCst);
    let mut slowest = Duration::ZERO;
    for wave in 1..=5_u8 {
        let mut starts = Vec::new();
        for (index, driver) in drivers.iter().enumerate() {
            let id = [wave * 10 + u8::try_from(index).unwrap(); 16];
            starts.push(driver.begin(id).await);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        let demanded = Instant::now();
        for (driver, start) in drivers.iter().zip(&starts) {
            node.server.demand(start.clone());
            driver.signal("clock-end");
        }
        for start in &starts {
            let id = start.owner.observation_id;
            within(Duration::from_secs(1), || node.server.end(&id)).await;
        }
        slowest = slowest.max(demanded.elapsed());
    }
    println!("slowest end {slowest:?}, all waves {:?}", began.elapsed());
    assert!(began.elapsed() < Duration::from_secs(10));
    // At most one round for each signal, with one heartbeat to ask and one to send.
    let heartbeats = node.server.heartbeats_since(began);
    println!("{heartbeats} heartbeats for 10 observations");
    assert!(heartbeats <= 21, "{heartbeats}");
    assert!(node.server.listings.load(Ordering::SeqCst) <= listings + 1);
    // The drivers send their starts themselves.
    assert!(node.server.sent_starts.lock().unwrap().is_empty());
    node.stop().await;
}

/// The driver has no signal directory in earlier versions, and a replacement driver may run on
/// another machine.
#[tokio::test(flavor = "multi_thread")]
async fn a_demand_without_a_signal_is_answered_in_the_round_that_brings_it() {
    let node = Node::start(Server::new(&["lease-1"]), Duration::from_secs(4));
    let start = node.driver("lease-1").await.begin([1; 16]).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let demanded = Instant::now();
    node.server.demand(start);
    within(Duration::from_secs(6), || node.server.end(&[1; 16])).await;
    // The first heartbeat asks, the second one sends the end at once.
    assert_eq!(node.server.heartbeats_since(demanded), 2);
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_signal_the_service_keeps_its_pace() {
    for drivers in [&[][..], &["lease-1"][..]] {
        let node = Node::start(Server::new(drivers), Duration::from_secs(2));
        for driver in drivers {
            // An open observation alone causes no request.
            node.driver(driver).await.begin([1; 16]).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        let began = Instant::now();
        tokio::time::sleep(Duration::from_secs(7)).await;
        let heartbeats = node.server.heartbeats_since(began);
        assert!((3..=4).contains(&heartbeats), "{drivers:?}: {heartbeats}");
        node.stop().await;
    }
}

/// The code of a run can write signals as well.
#[tokio::test(flavor = "multi_thread")]
async fn signals_without_end_cause_few_requests() {
    let node = Node::start(Server::new(&["lease-1"]), INSTALLED);
    let driver = node.driver("lease-1").await;
    for (name, most) in [("clock-end", 5), ("workers", 2)] {
        tokio::time::sleep(Duration::from_millis(1_200)).await;
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(4) {
            driver.signal(name);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let heartbeats = node.server.heartbeats_since(began);
        println!("{name}: {heartbeats} heartbeats in 4 s");
        assert!((3..=4 * most).contains(&heartbeats), "{name}: {heartbeats}");
    }
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_end_demanded_during_an_outage_arrives_once_after_it() {
    let node = Node::start(Server::new(&["lease-1"]), Duration::from_secs(1));
    let driver = node.driver("lease-1").await;
    let start = driver.begin([1; 16]).await;
    node.server.demand(start);
    node.server.silent.store(true, Ordering::SeqCst);
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(4) {
        driver.signal("clock-end");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // The pauses are 1, 2 and 4 s, and signals do not shorten them.
    let heartbeats = node.server.heartbeats_since(began);
    assert!((2..=4).contains(&heartbeats), "{heartbeats}");
    assert!(driver.is_alive());
    node.server.silent.store(false, Ordering::SeqCst);
    let end = within(Duration::from_secs(9), || node.server.end(&[1; 16])).await;
    // Each further end must be the same; the server of this test checks that.
    driver.signal("clock-end");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(node.server.end(&[1; 16]), Some(end));
    node.stop().await;
}

/// The service asks for the ends while the server takes 15 s for each answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_hanging_clock_round_does_not_hold_up_the_end_of_a_run() {
    let mut server = Server::new(&["lease-1"]);
    server.wall = Duration::from_secs(5);
    let node = Node::start(server, INSTALLED);
    let driver = node.driver("lease-1").await;
    let launched = Instant::now();
    tokio::time::sleep(Duration::from_millis(500)).await;
    node.server.hangs.store(true, Ordering::SeqCst);
    let before = Instant::now();
    driver.signal("clock-end");
    within(Duration::from_secs(1), || {
        (node.server.heartbeats_since(before) > 0).then_some(())
    })
    .await;
    within(Duration::from_secs(8), || {
        (!driver.is_alive()).then_some(())
    })
    .await;
    println!("ended {:?} after its launch", launched.elapsed());
    node.stop().await;
}

/// The driver was ended between the signed start and its own message to the server.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_that_the_driver_never_sends_is_sent_after_five_seconds() {
    let node = Node::start(Server::new(&["lease-1"]), Duration::from_secs(1));
    let driver = node.driver("lease-1").await;
    driver.begin([1; 16]).await;
    let signed = Instant::now();
    let pid = driver.environment["pid"].clone();
    let killed = std::process::Command::new("kill")
        .args(["-9", &pid])
        .status();
    assert!(killed.unwrap().success());
    let (id, sent) = within(Duration::from_secs(8), || {
        node.server.sent_starts.lock().unwrap().first().copied()
    })
    .await;
    assert_eq!(id, [1; 16]);
    let age = sent.duration_since(signed);
    assert!(age > Duration::from_millis(4_500), "{age:?}");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(node.server.sent_starts.lock().unwrap().len(), 1);
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_accepted_allocation_starts_as_soon_as_the_server_is_ready() {
    let server = Server::new(&["lease-1"]);
    server.not_ready.store(2, Ordering::SeqCst);
    let began = Instant::now();
    let node = Node::start(server, INSTALLED);
    node.driver("lease-1").await;
    println!("started after {:?}", began.elapsed());
    assert!(began.elapsed() < Duration::from_secs(6));
    // A driver that asks for workers gets a full round at once.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let listings = node.server.listings.load(Ordering::SeqCst);
    node.driver("lease-1").await.signal("workers");
    within(Duration::from_secs(1), || {
        (node.server.listings.load(Ordering::SeqCst) > listings).then_some(())
    })
    .await;
    node.stop().await;
}

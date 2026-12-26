#![cfg(unix)]
//! The service ends an overdue run also while the server is silent, and all runs when it fails.

use std::os::unix::fs::PermissionsExt as _;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use runmat_execution_transport_native::control::{
    AllocationRole, DriverBootstrapCredential, EnrolledNode, EnrollmentRequest, NodeAllocation,
    NodeControlPlane, NodeHeartbeat, NodeStatus, ResourceRequest, RotatedCredential,
    WorkerBootstrapCredential,
};
use runmat_execution_transport_native::{TransportError, TransportResult};
use runmat_node_agent::allocation::{EarlierRun, EarlierRuns};
use runmat_node_agent::enrollment::{CredentialStore, NodeCredential};
use runmat_node_agent::service::{HttpNodeControlPlane, NodeAgentService, Shutdown};
use runmat_node_agent::{AgentConfig, AgentError};
use runmat_process_host::is_process_alive;

const OFFERED: u8 = 0;
const ACTIVE: u8 = 1;
/// The server no longer answers.
const UNREACHABLE: u8 = 2;
/// The server lists a driver that does not fit beside the running one.
const TOO_MUCH: u8 = 3;
/// The server lists a worker and a driver as well; see `a_fault_of_one_run_does_not_end_the_others`.
const FAULTY: u8 = 4;
/// The server lists three allocations that cannot be started before a good one.
const REFUSED_BEFORE: u8 = 5;
/// The server offers two drivers that fit together.
const TWO: u8 = 6;
/// The server lists a worker as well, until it takes its allocation back.
const WITH_WORKER: u8 = 7;
/// The server has taken the allocation of the running driver back and offers another.
const TAKEN_BACK: u8 = 8;
/// The run is active and its cancellation was requested.
const CANCELLED: u8 = 200;

/// The allocation that a node gives back, and the reason in the header.
type ReleaseRequest = (String, Option<String>);

struct Control {
    state: AtomicU8,
    after_launch: u8,
    /// The memory and the disk of the driver that does not fit beside the running one.
    more: std::sync::Mutex<(u64, u64)>,
    cancelled: bool,
    wall: Duration,
    released: std::sync::Mutex<Vec<String>>,
    /// The releases as a server reads them: the allocation, and the reason in the header.
    release_requests: Arc<std::sync::Mutex<Vec<ReleaseRequest>>>,
    accepted: std::sync::Mutex<Vec<String>>,
    refuses_evidence: std::sync::atomic::AtomicBool,
    unanswered: std::sync::Mutex<Vec<Instant>>,
    heartbeats: AtomicU8,
    /// The allocations whose start data the node has asked for.
    asked: std::sync::Mutex<Vec<String>>,
    reports: std::sync::Mutex<Vec<(String, String, bool)>>,
    /// The answers to the next reports of an end, last one first.
    report_errors: std::sync::Mutex<Vec<TransportError>>,
}

#[async_trait]
impl NodeControlPlane for Control {
    async fn enroll(&self, _: EnrollmentRequest) -> TransportResult<EnrolledNode> {
        unreachable!()
    }

    async fn heartbeat(&self, _: NodeHeartbeat) -> TransportResult<NodeStatus> {
        self.heartbeats.fetch_add(1, Ordering::SeqCst);
        if self.state.load(Ordering::SeqCst) == UNREACHABLE {
            self.unanswered.lock().unwrap().push(Instant::now());
            return Err(TransportError::Unavailable("no answer".into()));
        }
        Ok(NodeStatus {
            state: "active".into(),
            credential_epoch: 1,
            lease_epoch: 1,
        })
    }

    async fn rotate_credential(&self, _: &NodeHeartbeat) -> TransportResult<RotatedCredential> {
        unreachable!()
    }

    async fn allocations(&self, _: &NodeHeartbeat) -> TransportResult<Vec<NodeAllocation>> {
        let state = self.state.load(Ordering::SeqCst);
        let allocation = NodeAllocation {
            id: "lease-1".into(),
            run_id: "run-1".into(),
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
            state: if state == OFFERED {
                "offered"
            } else {
                "active"
            }
            .into(),
            fencing_token: 1,
            expires_at_millis: 4_000_000_000_000,
        };
        let other = |id: &str, role| NodeAllocation {
            id: id.into(),
            role,
            ..allocation.clone()
        };
        let released = self.released.lock().unwrap().clone();
        Ok(match state {
            TOO_MUCH => {
                let mut more = other("lease-9", AllocationRole::Driver);
                let (memory, disk) = *self.more.lock().unwrap();
                more.resources.memory_bytes = memory;
                more.resources.scratch_bytes = disk;
                let mut listed = vec![more, allocation];
                listed.retain(|allocation| !released.contains(&allocation.id));
                listed
            }
            FAULTY => vec![
                other("lease-0", AllocationRole::Driver),
                other("lease-2", AllocationRole::Worker),
                allocation,
            ],
            REFUSED_BEFORE => vec![
                other("lease-0", AllocationRole::Driver),
                other("lease-refused", AllocationRole::Driver),
                NodeAllocation {
                    state: "offered".into(),
                    ..other("unsafe/name", AllocationRole::Worker)
                },
                allocation,
            ]
            .into_iter()
            .filter(|allocation| !released.contains(&allocation.id))
            .collect(),
            TAKEN_BACK => {
                let mut next = other("lease-9", AllocationRole::Driver);
                next.resources.cpu_millicores = any_heartbeat().inventory.cpu_millicores;
                if !self.accepted.lock().unwrap().contains(&next.id) {
                    next.state = "offered".into();
                }
                vec![next]
            }
            WITH_WORKER => vec![other("lease-7", AllocationRole::Worker), allocation],
            TWO => {
                let accepted = self.accepted.lock().unwrap();
                let mut listed = vec![allocation.clone(), other("lease-9", AllocationRole::Driver)];
                for allocation in &mut listed {
                    if !accepted.contains(&allocation.id) {
                        allocation.state = "offered".into();
                    }
                }
                listed.retain(|allocation| !released.contains(&allocation.id));
                listed
            }
            _ => vec![allocation],
        })
    }

    async fn accept(&self, _: &NodeHeartbeat, lease: &NodeAllocation) -> TransportResult<()> {
        self.accepted.lock().unwrap().push(lease.id.clone());
        if self.state.load(Ordering::SeqCst) == OFFERED {
            self.state.store(ACTIVE, Ordering::SeqCst);
        }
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
        self.asked.lock().unwrap().push(allocation.id.clone());
        if allocation.id == "lease-refused" {
            return Err(TransportError::Refused("404 Not Found".into()));
        }
        if self.state.load(Ordering::SeqCst) == ACTIVE {
            self.state.store(self.after_launch, Ordering::SeqCst);
        }
        let run_id = if allocation.id == "lease-0" {
            "another run".into()
        } else {
            allocation.run_id.clone()
        };
        Ok(DriverBootstrapCredential {
            run_id,
            org_id: heartbeat.org_id.clone(),
            project_id: allocation.project_id.clone(),
            allocation_lease_id: allocation.id.clone(),
            driver_lease_id: format!("driver-{}", allocation.id),
            fencing_token: 1,
            credential: "driver-credential".into(),
            ready_v1: false,
            expires_at_millis: allocation.expires_at_millis,
        })
    }

    async fn worker_bootstrap(
        &self,
        heartbeat: &NodeHeartbeat,
        allocation: &NodeAllocation,
    ) -> TransportResult<WorkerBootstrapCredential> {
        Ok(WorkerBootstrapCredential {
            run_id: allocation.run_id.clone(),
            org_id: heartbeat.org_id.clone(),
            project_id: allocation.project_id.clone(),
            allocation_lease_id: allocation.id.clone(),
            allocation_fencing_token: 1,
            driver_fencing_token: 1,
            endpoint_fingerprint: "f".repeat(64),
            run_key_envelope: vec![5; 32],
            expires_at_millis: allocation.expires_at_millis,
            relay_path: "/v1/execution/workers/lease-2/relay".into(),
            relay_protocol: "runmat-worker-relay-v1".into(),
            relay_ticket: "ticket".into(),
            ready_v1: false,
        })
    }

    async fn driver_cancellation(&self, _: &DriverBootstrapCredential) -> TransportResult<bool> {
        Ok(self.cancelled)
    }

    async fn report_driver_end(
        &self,
        driver: &DriverBootstrapCredential,
        reason: &str,
        after_start: bool,
    ) -> TransportResult<()> {
        // Longer than the pause between two looks of the agent.
        tokio::time::sleep(Duration::from_millis(500)).await;
        if let Some(error) = self.report_errors.lock().unwrap().pop() {
            return Err(error);
        }
        let report = (driver.driver_lease_id.clone(), reason.into(), after_start);
        self.reports.lock().unwrap().push(report);
        Ok(())
    }

    async fn release(
        &self,
        heartbeat: &NodeHeartbeat,
        lease: &NodeAllocation,
    ) -> TransportResult<()> {
        self.released.lock().unwrap().push(lease.id.clone());
        let _ = self.server().await.release(heartbeat, lease).await;
        Ok(())
    }

    async fn release_full(
        &self,
        heartbeat: &NodeHeartbeat,
        lease: &NodeAllocation,
    ) -> TransportResult<()> {
        self.released.lock().unwrap().push(lease.id.clone());
        let _ = self.server().await.release_full(heartbeat, lease).await;
        Ok(())
    }

    async fn release_retired_worker_evidence(
        &self,
        heartbeat: &NodeHeartbeat,
        evidence: &runmat_execution::security::WorkerTreeRetirementEvidenceV1,
    ) -> TransportResult<()> {
        let lease = evidence.allocation_lease_id.clone();
        self.released.lock().unwrap().push(lease);
        if self.refuses_evidence.load(Ordering::SeqCst) {
            return Err(TransportError::Refused("409 Conflict".into()));
        }
        let server = self.server().await;
        let _ = server
            .release_retired_worker_evidence(heartbeat, evidence)
            .await;
        Ok(())
    }

    async fn complete_drain(&self, _: &NodeHeartbeat) -> TransportResult<()> {
        Ok(())
    }
}

impl Control {
    /// The real requests to a server that notes every release. Its answer does not matter.
    async fn server(&self) -> HttpNodeControlPlane {
        use axum::extract::Path;
        use axum::http::HeaderMap;

        let requests = Arc::clone(&self.release_requests);
        let note = move |Path((_, lease)): Path<(String, String)>, headers: HeaderMap| async move {
            let reason = headers.get("x-runmat-release-reason");
            let reason = reason.map(|reason| reason.to_str().unwrap().to_owned());
            requests.lock().unwrap().push((lease, reason));
        };
        let route = "/v1/execution/nodes/:node/allocations/:lease/release";
        let routes = axum::Router::new().route(route, axum::routing::post(note));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        HttpNodeControlPlane::new(format!("http://{address}")).unwrap()
    }

    /// The releases that a server has read so far, each with the reason in its header.
    fn release_requests(&self) -> Vec<ReleaseRequest> {
        self.release_requests.lock().unwrap().clone()
    }
}

/// A release with this reason in the header, or without the header.
fn request(lease: &str, reason: Option<&str>) -> ReleaseRequest {
    (lease.into(), reason.map(Into::into))
}

fn any_heartbeat() -> NodeHeartbeat {
    runmat_node_agent::service::heartbeat_for(
        &NodeCredential {
            server_endpoint: runmat_node_agent::config::ServerEndpoint::parse("http://127.0.0.1:1")
                .unwrap(),
            node_id: "node-1".into(),
            cluster_id: "cluster-1".into(),
            org_id: "org-1".into(),
            identity_secret: String::new(),
            identity_public_key: Vec::new(),
            identity_fingerprint: String::new(),
            credential: "c".repeat(43),
            credential_epoch: 1,
            lease_epoch: 1,
        },
        runmat_node_agent::inventory::collect(
            runmat_execution::security::ExecutionTrustTier::CustomerTrusted,
        )
        .unwrap(),
        60,
    )
}

struct Node {
    service: NodeAgentService,
    control: Arc<Control>,
    directory: tempfile::TempDir,
    config: AgentConfig,
}

/// Starts one child in the group of the run and one in its own group.
const FAMILY: &str =
    "echo $$\nsleep 300 & echo $!\nset -m\nsleep 300 & echo $!\necho complete\nwait\n";

/// A node whose runs start one child in the group of the run and one in its own group.
fn node(after_launch: u8, wall: Duration, heartbeat_interval: Duration) -> Node {
    node_with_limit(after_launch, wall, heartbeat_interval, None)
}

fn node_with_limit(
    after_launch: u8,
    wall: Duration,
    heartbeat_interval: Duration,
    maximum_allocations: Option<usize>,
) -> Node {
    let script = format!(
        "case $PWD in */lease-7) echo $$; exec sleep 300;; esac\n[ -z \"$RUNMAT_EXECUTION_WORKER_REMOTE\" ] || {{ touch attempt-journal/foreign; exit; }}\n{FAMILY}"
    );
    node_running(
        &script,
        after_launch,
        wall,
        heartbeat_interval,
        maximum_allocations,
    )
}

/// A node whose runs execute `script`.
fn node_running(
    script: &str,
    after_launch: u8,
    wall: Duration,
    heartbeat_interval: Duration,
    maximum_allocations: Option<usize>,
) -> Node {
    let directory = tempfile::tempdir().unwrap();
    let executable = directory.path().join("run.sh");
    std::fs::write(&executable, format!("#!/bin/bash\n{script}")).unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
    let state_directory = directory.path().join("state");
    std::fs::create_dir(&state_directory).unwrap();
    let secret = [19; 32];
    let signer = runmat_execution::security::EndpointIdentitySigner::from_secret(secret).unwrap();
    let server_url = "http://127.0.0.1:1";
    CredentialStore::new(&state_directory)
        .claim()
        .unwrap()
        .store(&NodeCredential {
            server_endpoint: runmat_node_agent::config::ServerEndpoint::parse(server_url).unwrap(),
            node_id: "node-1".into(),
            cluster_id: "cluster-1".into(),
            org_id: "org-1".into(),
            identity_secret: base64::Engine::encode(
                &base64::engine::general_purpose::URL_SAFE_NO_PAD,
                secret,
            ),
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
        drain_timeout: Duration::from_secs(1),
        maximum_allocations,
        trust_tier: runmat_execution::security::ExecutionTrustTier::CustomerTrusted,
    };
    let control = Arc::new(Control {
        state: AtomicU8::new(OFFERED),
        after_launch: if after_launch == CANCELLED {
            ACTIVE
        } else {
            after_launch
        },
        cancelled: after_launch == CANCELLED,
        wall,
        released: Default::default(),
        release_requests: Default::default(),
        more: Default::default(),
        accepted: Default::default(),
        refuses_evidence: Default::default(),
        unanswered: Default::default(),
        heartbeats: Default::default(),
        asked: Default::default(),
        reports: Default::default(),
        report_errors: Default::default(),
    });
    Node {
        service: NodeAgentService::load(config.clone(), control.clone()).unwrap(),
        control,
        directory,
        config,
    }
}

async fn launched(directory: &std::path::Path) -> Vec<u32> {
    let log = directory.join("state/allocations/lease-1/stdout.log");
    let waiting = Instant::now();
    loop {
        let printed = std::fs::read_to_string(&log).unwrap_or_default();
        if printed.contains("complete") {
            let processes = printed.lines().filter_map(|line| line.parse().ok());
            let processes = processes.collect::<Vec<u32>>();
            assert_eq!(processes.len(), 3, "{printed}");
            return processes;
        }
        assert!(waiting.elapsed() < Duration::from_secs(30), "{printed}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn gone_within(processes: &[u32], bound: Duration) {
    let waiting = Instant::now();
    while let Some(alive) = processes.iter().find(|process| is_process_alive(**process)) {
        assert!(
            waiting.elapsed() < bound,
            "process {alive} is alive after {bound:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The run lasts 7 s, and the agent waits from second 5 to second 10 of it for the next try.
#[tokio::test(flavor = "multi_thread")]
async fn the_clock_ends_a_run_while_the_server_is_unreachable() {
    let Node {
        service, directory, ..
    } = node(UNREACHABLE, Duration::from_secs(7), Duration::from_secs(5));
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let processes = launched(directory.path()).await;
    tokio::time::sleep(Duration::from_secs(6)).await;
    assert!(is_process_alive(processes[0]), "the run ended too early");
    // A driver may use a quarter of so short a time to report, then the next tick ends it.
    gone_within(&processes, Duration::from_millis(3_600)).await;
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_goes_on_while_a_silent_server_is_asked_ever_less_often() {
    let Node {
        service,
        control,
        directory,
        ..
    } = node(
        UNREACHABLE,
        Duration::from_secs(600),
        Duration::from_secs(1),
    );
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let processes = launched(directory.path()).await;
    let started = Instant::now();
    while control.unanswered.lock().unwrap().len() < 4 {
        assert!(started.elapsed() < Duration::from_secs(60), "no attempt");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let asked = control.unanswered.lock().unwrap().clone();
    for (attempts, wait) in asked.windows(2).zip([1, 2, 4]) {
        assert!(attempts[1] - attempts[0] >= Duration::from_secs(wait));
    }
    for process in &processes {
        assert!(is_process_alive(*process), "the outage ended a run");
    }
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn an_allocation_that_does_not_fit_is_returned_and_the_running_one_stays() {
    // The whole memory of this machine fits only while nothing else runs, and more never fits.
    // Disk can become free again.
    let whole = any_heartbeat().inventory.memory_bytes;
    let full = Some("full");
    for (memory, disk, reason) in [
        (whole, 1024, full),
        (1 << 60, 1024, None),
        (1024, 1 << 60, full),
        (1 << 60, 1 << 60, None),
    ] {
        let Node {
            service,
            control,
            directory,
            ..
        } = node(TOO_MUCH, Duration::from_secs(600), Duration::from_secs(1));
        *control.more.lock().unwrap() = (memory, disk);
        let shutdown = Shutdown::default();
        let running = tokio::spawn(service.run(shutdown.subscribe()));
        let processes = launched(directory.path()).await;
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert_eq!(*control.released.lock().unwrap(), ["lease-9"]);
        assert_eq!(control.release_requests(), [request("lease-9", reason)]);
        assert!(is_process_alive(processes[0]), "the running one was ended");
        shutdown.trigger();
        running.await.unwrap().unwrap();
    }
}

/// The next run needs all cores of the machine.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_that_the_server_no_longer_lists_holds_its_place_until_it_has_ended() {
    for stays in [false, true] {
        let Node {
            service,
            control,
            directory,
            ..
        } = node(ACTIVE, Duration::from_secs(600), Duration::from_secs(1));
        let shutdown = Shutdown::default();
        let running = tokio::spawn(service.run(shutdown.subscribe()));
        let processes = launched(directory.path()).await;
        // A process that has ended, but that its parent has not asked for, stays in the group.
        let staying = stays.then(|| {
            use std::os::unix::process::CommandExt as _;
            std::process::Command::new("sleep")
                .arg("300")
                .process_group(processes[0].try_into().unwrap())
                .spawn()
                .unwrap()
        });
        control.state.store(TAKEN_BACK, Ordering::SeqCst);
        // The first run was accepted as well.
        let next_accepted = || {
            let accepted = control.accepted.lock().unwrap();
            accepted.iter().any(|id| id == "lease-9")
        };
        let waiting = Instant::now();
        if let Some(mut staying) = staying {
            while control.released.lock().unwrap().is_empty() {
                assert!(waiting.elapsed() < Duration::from_secs(60), "not returned");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert!(!next_accepted());
            assert_eq!(
                control.release_requests()[0],
                request("lease-9", Some("full"))
            );
            staying.wait().unwrap();
        }
        while !next_accepted() {
            assert!(waiting.elapsed() < Duration::from_secs(120), "not accepted");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!is_process_alive(processes[0]));
        if !stays {
            // The first ended in the pass that took the next one.
            assert_eq!(*control.released.lock().unwrap(), [""; 0]);
        }
        shutdown.trigger();
        running.await.unwrap().unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_that_was_started_is_returned_without_a_reason() {
    for script in ["exit 0\n", "echo no memory >&2\nexit 2\n"] {
        let Node {
            service,
            control,
            directory: _directory,
            ..
        } = node_running(
            script,
            ACTIVE,
            Duration::from_secs(600),
            Duration::from_millis(200),
            None,
        );
        let shutdown = Shutdown::default();
        let running = tokio::spawn(service.run(shutdown.subscribe()));
        let waiting = Instant::now();
        while control.release_requests().is_empty() {
            assert!(waiting.elapsed() < Duration::from_secs(30), "{script}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        shutdown.trigger();
        running.await.unwrap().unwrap();
        for sent in control.release_requests() {
            assert_eq!(sent, request("lease-1", None), "{script}");
        }
    }
}

/// One driver cannot be started, one worker left an unreadable journal, and the running driver
/// wrote an unreadable clock request.
#[tokio::test(flavor = "multi_thread")]
async fn a_fault_of_one_run_does_not_end_the_others() {
    let Node {
        service,
        control,
        directory,
        ..
    } = node(FAULTY, Duration::from_secs(600), Duration::from_secs(1));
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let processes = launched(directory.path()).await;
    let allocations = directory.path().join("state/allocations");
    std::fs::write(allocations.join("lease-1/clock-requests/a.json"), "?").unwrap();
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert!(allocations.join("lease-0").exists());
    assert!(allocations.join("lease-2/attempt-journal/foreign").exists());
    assert!(!running.is_finished(), "the service ended");
    for process in &processes {
        assert!(is_process_alive(*process), "a neighbor was ended");
    }
    // Asking again would tell the server that nothing of the run is left here.
    let asked = control.asked.lock().unwrap().clone();
    assert_eq!(asked.iter().filter(|id| *id == "lease-1").count(), 1);
    shutdown.trigger();
    running.await.unwrap().unwrap();
    gone_within(&processes, Duration::from_millis(500)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_allocation_does_not_keep_the_next_from_starting() {
    let Node {
        service,
        control,
        directory,
        ..
    } = node(ACTIVE, Duration::from_secs(600), Duration::from_secs(1));
    control.state.store(REFUSED_BEFORE, Ordering::SeqCst);
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let processes = launched(directory.path()).await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    // What the node could not start is returned at once. What the server refused is not.
    let released = control.released.lock().unwrap().clone();
    assert_eq!(released, ["lease-0", "unsafe/name"]);
    let sent = [request("lease-0", None), request("unsafe/name", None)];
    assert_eq!(control.release_requests(), sent);
    assert!(is_process_alive(processes[0]));
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_takes_what_fits_unless_a_limit_was_set() {
    for limit in [None, Some(1)] {
        let Node {
            service,
            control,
            directory,
            ..
        } = node_with_limit(TWO, Duration::from_secs(600), Duration::from_secs(1), limit);
        control.state.store(TWO, Ordering::SeqCst);
        let shutdown = Shutdown::default();
        let running = tokio::spawn(service.run(shutdown.subscribe()));
        let processes = launched(directory.path()).await;
        tokio::time::sleep(Duration::from_secs(3)).await;
        let second = directory
            .path()
            .join("state/allocations/lease-9/stdout.log");
        let second = std::fs::read_to_string(second).unwrap_or_default();
        assert_eq!(second.contains("complete"), limit.is_none(), "{limit:?}");
        let released = control.released.lock().unwrap().clone();
        let returned: &[&str] = if limit.is_none() { &[] } else { &["lease-9"] };
        assert_eq!(released, returned, "{limit:?}");
        let sent = returned.iter().map(|lease| request(lease, Some("full")));
        assert_eq!(control.release_requests(), sent.collect::<Vec<_>>());
        assert!(is_process_alive(processes[0]));
        shutdown.trigger();
        running.await.unwrap().unwrap();
    }
}

/// The record names a driver that has ended, and the server still lists its allocation.
#[tokio::test(flavor = "multi_thread")]
async fn the_allocation_of_an_earlier_driver_is_returned_and_not_started_again() {
    let Node {
        service,
        control,
        directory,
        ..
    } = node(TWO, Duration::from_secs(600), Duration::from_secs(1));
    control.state.store(TWO, Ordering::SeqCst);
    control.accepted.lock().unwrap().push("lease-9".into());
    let records = directory.path().join("state/run-processes");
    std::fs::create_dir(&records).unwrap();
    let record = r#"{"allocationId":"lease-9","driver":true,"processId":2147483646,
        "startedAtSeconds":1,"program":"/runmat","processGroup":1,"marker":"nothing=nothing"}"#;
    std::fs::write(records.join("lease-9.json"), record).unwrap();
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    launched(directory.path()).await;
    assert_eq!(*control.released.lock().unwrap(), ["lease-9"]);
    assert_eq!(*control.asked.lock().unwrap(), ["lease-1"]);
    let allocations = directory.path().join("state/allocations");
    assert!(!allocations.join("lease-9").exists());
    let records = std::fs::read_dir(&records).unwrap();
    let records = records.map(|record| record.unwrap().file_name());
    let mut records = records.filter_map(|name| name.into_string().ok());
    assert!(!records.any(|name| name.starts_with("lease-9")));
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

/// The server closed the run and took the allocation of the worker back before the node agent
/// could send the signed end.
#[tokio::test(flavor = "multi_thread")]
async fn a_late_end_of_a_worker_is_sent_until_it_is_accepted_or_refused_for_good() {
    for (refuses, expected) in [(false, 1), (true, 5)] {
        let Node {
            service,
            control,
            directory,
            ..
        } = node(
            WITH_WORKER,
            Duration::from_secs(600),
            Duration::from_secs(1),
        );
        control.state.store(WITH_WORKER, Ordering::SeqCst);
        control.refuses_evidence.store(refuses, Ordering::SeqCst);
        let shutdown = Shutdown::default();
        let running = tokio::spawn(service.run(shutdown.subscribe()));
        let processes = launched(directory.path()).await;
        let log = directory
            .path()
            .join("state/allocations/lease-7/stdout.log");
        let worker = loop {
            let printed = std::fs::read_to_string(&log).unwrap_or_default();
            if let Ok(worker) = printed.trim().parse::<u32>() {
                break worker;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        control.state.store(ACTIVE, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_secs(9)).await;
        assert!(!is_process_alive(worker), "the worker goes on");
        let sent = control.released.lock().unwrap().clone();
        assert_eq!(sent, vec!["lease-7"; expected], "refuses: {refuses}");
        let read = vec![request("lease-7", None); usize::from(!refuses)];
        assert_eq!(control.release_requests(), read);
        let pending = directory
            .path()
            .join("state/pending-worker-retirements.json");
        assert_eq!(std::fs::read_to_string(pending).unwrap(), "{}");
        assert!(!running.is_finished(), "the service ended");
        assert!(is_process_alive(processes[0]), "the driver was ended");
        shutdown.trigger();
        running.await.unwrap().unwrap();
    }
}

/// The first two attempts leave a process of the earlier run.
struct EndsAtLast(Arc<AtomicU8>);

#[async_trait]
impl EarlierRuns for EndsAtLast {
    async fn end(
        &mut self,
        _: &std::path::Path,
        _: &std::path::Path,
    ) -> runmat_node_agent::AgentResult<(Vec<EarlierRun>, Option<AgentError>)> {
        let earlier = self.0.fetch_add(1, Ordering::SeqCst);
        let remains = || AgentError::AllocationRejected("1 process is still there".into());
        Ok((Vec::new(), (earlier < 2).then(remains)))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_takes_no_work_while_an_earlier_run_goes_on() {
    let Node {
        service,
        control,
        directory,
        ..
    } = node(ACTIVE, Duration::from_secs(600), Duration::from_secs(2));
    let attempts = Arc::new(AtomicU8::new(0));
    let service = service.with_earlier_runs(Box::new(EndsAtLast(attempts.clone())));
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let started = std::time::Instant::now();
    // The attempts come with the heartbeats, at 0, 2 and 4 s.
    for (second, expected) in [(1, 1), (3, 2)] {
        while attempts.load(Ordering::SeqCst) < expected {
            assert!(started.elapsed() < Duration::from_secs(60), "no attempt");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(attempts.load(Ordering::SeqCst), expected, "second {second}");
        assert_eq!(control.heartbeats.load(Ordering::SeqCst), 0);
        assert!(control.accepted.lock().unwrap().is_empty());
        assert!(!directory.path().join("state/allocations").exists());
    }
    launched(directory.path()).await;
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_node_agent_on_the_same_state_ends_nothing() {
    let Node {
        service,
        control,
        directory,
        config,
    } = node(ACTIVE, Duration::from_secs(600), Duration::from_secs(1));
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let processes = launched(directory.path()).await;
    assert!(NodeAgentService::load(config, control).is_err());
    for process in &processes {
        assert!(is_process_alive(*process), "a run of the first was ended");
    }
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

/// The node agent cannot go on without its own state.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_service_ends_its_runs_and_names_the_unusable_file() {
    let Node {
        service, directory, ..
    } = node(ACTIVE, Duration::from_secs(600), Duration::from_secs(1));
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let processes = launched(directory.path()).await;
    let state = directory.path().join("state/clock-observations");
    std::fs::remove_dir_all(&state).unwrap();
    std::fs::write(&state, "").unwrap();
    let error = running.await.unwrap().unwrap_err().to_string();
    assert!(error.contains("clock-observations"), "{error}");
    gone_within(&processes, Duration::from_millis(500)).await;
}

#[tokio::test]
async fn an_answer_about_one_allocation_differs_from_a_silent_server() {
    let app = axum::Router::new().fallback(|uri: axum::http::Uri| async move {
        let status = uri
            .path()
            .split('-')
            .find_map(|part| part.get(..3)?.parse().ok());
        axum::http::StatusCode::from_u16(status.unwrap()).unwrap()
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let server = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let control = HttpNodeControlPlane::new(server).unwrap();
    let fixture = Control {
        state: AtomicU8::new(ACTIVE),
        after_launch: ACTIVE,
        wall: Duration::from_secs(1),
        released: Default::default(),
        release_requests: Default::default(),
        more: Default::default(),
        accepted: Default::default(),
        refuses_evidence: Default::default(),
        unanswered: Default::default(),
        heartbeats: Default::default(),
        asked: Default::default(),
        reports: Default::default(),
        report_errors: Default::default(),
        cancelled: false,
    };
    let heartbeat = any_heartbeat();
    let mut allocation = fixture.allocations(&heartbeat).await.unwrap().remove(0);
    for (status, one_allocation) in [(418, true), (500, true), (503, false), (401, false)] {
        allocation.id = format!("status-{status}");
        let answer = control.release(&heartbeat, &allocation).await;
        assert_eq!(
            matches!(answer, Err(TransportError::Refused(_))),
            one_allocation,
            "{status}: {answer:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_driver_that_fails_at_its_start_is_reported() {
    let Node {
        service,
        control,
        directory: _directory,
        ..
    } = node_running(
        "echo no memory >&2\nexit 2\n",
        ACTIVE,
        Duration::from_secs(600),
        Duration::from_millis(200),
        None,
    );
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let waiting = Instant::now();
    while control.reports.lock().unwrap().is_empty() {
        assert!(
            waiting.elapsed() < Duration::from_secs(10),
            "nobody learns that the driver failed"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    shutdown.trigger();
    running.await.unwrap().unwrap();
    assert_eq!(
        control.reports.lock().unwrap()[0],
        ("driver-lease-1".into(), "driver-start-failed".into(), false)
    );
}

/// The server closes the run when its allocation is given back, so its reason has to arrive first.
#[tokio::test(flavor = "multi_thread")]
async fn the_end_of_a_failed_driver_is_reported_before_its_allocation_is_given_back() {
    let Node {
        service,
        control,
        directory: _directory,
        ..
    } = node_running(
        "sleep 1\nexit 1\n",
        ACTIVE,
        Duration::from_secs(600),
        Duration::from_millis(200),
        None,
    );
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let waiting = Instant::now();
    while control.released.lock().unwrap().is_empty() {
        assert!(waiting.elapsed() < Duration::from_secs(10));
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(control.released.lock().unwrap()[0], "lease-1");
    assert_eq!(control.reports.lock().unwrap().len(), 1);
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

/// The pauses between the attempts make this test last half a minute.
#[tokio::test(flavor = "multi_thread")]
async fn a_report_outlasts_a_restart_of_the_server_and_a_refusal_does_not_hold_the_allocation() {
    let gone = TransportError::Unreachable("502 Bad Gateway".into());
    let failing = TransportError::Unavailable("500 Internal Server Error".into());
    let case = |error: TransportError, answers: usize, reported: usize| async move {
        let Node {
            service,
            control,
            directory: _directory,
            ..
        } = node_running(
            "exit 1\n",
            ACTIVE,
            Duration::from_secs(600),
            Duration::from_millis(200),
            None,
        );
        *control.report_errors.lock().unwrap() = vec![error; answers];
        let shutdown = Shutdown::default();
        let running = tokio::spawn(service.run(shutdown.subscribe()));
        let waiting = Instant::now();
        while control.released.lock().unwrap().is_empty() {
            assert!(waiting.elapsed() < Duration::from_secs(60));
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(control.reports.lock().unwrap().len(), reported);
        shutdown.trigger();
        running.await.unwrap().unwrap();
    };
    tokio::join!(case(gone, 3, 1), case(failing, 99, 0));
}

/// The processes ignore the cancellation: they have not come far enough to read it.
#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_driver_that_does_not_follow_is_ended_and_reported() {
    let Node {
        service,
        control,
        directory,
        ..
    } = node_running(
        FAMILY,
        CANCELLED,
        Duration::from_secs(600),
        Duration::from_millis(200),
        None,
    );
    let shutdown = Shutdown::default();
    let running = tokio::spawn(service.run(shutdown.subscribe()));
    let processes = launched(directory.path()).await;
    gone_within(&processes, Duration::from_secs(45)).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    shutdown.trigger();
    running.await.unwrap().unwrap();
    assert_eq!(
        control.reports.lock().unwrap()[0],
        ("driver-lease-1".into(), "driver-unresponsive".into(), true)
    );
}

#[tokio::test]
async fn a_heartbeat_to_a_silent_server_gives_up() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let control =
        HttpNodeControlPlane::new(format!("http://{}", listener.local_addr().unwrap())).unwrap();
    let heartbeat = any_heartbeat();
    let answer = tokio::time::timeout(
        Duration::from_secs(25),
        control.clock_heartbeat(heartbeat, Vec::new(), Vec::new(), Vec::new()),
    )
    .await
    .expect("the request waits without end");
    assert!(
        matches!(answer, Err(TransportError::Unavailable(_))),
        "{answer:?}"
    );
}

#[tokio::test]
async fn a_heartbeat_names_the_version_of_the_node_agent_outside_its_body() {
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let control =
        HttpNodeControlPlane::new(format!("http://{}", listener.local_addr().unwrap())).unwrap();
    for clock in [false, true] {
        let control = control.clone();
        let request = tokio::spawn(async move {
            let heartbeat = any_heartbeat();
            if clock {
                let answer = control.clock_heartbeat(heartbeat, Vec::new(), Vec::new(), Vec::new());
                drop(answer.await);
            } else {
                drop(control.heartbeat(heartbeat).await);
            }
        });
        let (stream, _) = listener.accept().await.unwrap();
        let mut stream = tokio::io::BufReader::new(stream);
        let (mut headers, mut length) = (Vec::new(), 0);
        loop {
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            let line = line.trim_end().to_ascii_lowercase();
            if line.is_empty() {
                break;
            }
            if let Some(value) = line.strip_prefix("content-length: ") {
                length = value.parse().unwrap();
            }
            headers.push(line);
        }
        let expected = concat!("x-runmat-agent-version: ", env!("CARGO_PKG_VERSION"));
        assert!(headers.iter().any(|line| line == expected), "{headers:?}");
        let mut body = vec![0; length];
        stream.read_exact(&mut body).await.unwrap();
        assert!(!String::from_utf8(body).unwrap().contains("agentVersion"));
        drop(stream);
        request.await.unwrap();
    }
}

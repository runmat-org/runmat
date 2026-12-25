#![cfg(unix)]
//! A cluster run lasts until its clock ends it, however many cores it uses.

use std::os::unix::fs::PermissionsExt as _;
use std::time::{Duration, Instant};

use runmat_execution_transport_native::control::{
    AllocationRole, DriverBootstrapCredential, NodeAllocation, ResourceRequest,
    WorkerBootstrapCredential,
};
use runmat_node_agent::allocation::{
    AllocationLaunchContext, AllocationProcesses, Sandbox, WorkerRetirementScope,
};

const BUSY: &str = "RUNMAT_TEST_BUSY_CORES";
const WALL: Duration = Duration::from_secs(6);

/// Not a test of its own: the process that the tests below launch.
#[test]
fn busy_process() {
    let Ok(cores) = std::env::var(BUSY) else {
        return;
    };
    let spin = || loop {
        std::hint::spin_loop();
    };
    for _ in 1..cores.parse::<usize>().unwrap() {
        std::thread::spawn(spin);
    }
    println!("busy on {cores}");
    spin()
}

struct Run {
    processes: AllocationProcesses,
    sandbox: Sandbox,
    started: Instant,
    _directory: tempfile::TempDir,
}

async fn launch(role: AllocationRole, script: &str) -> Run {
    let directory = tempfile::tempdir().unwrap();
    let executable = directory.path().join("run.sh");
    std::fs::write(&executable, format!("#!/bin/bash\n{script}\n")).unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
    let root = directory.path().join("allocation");
    std::fs::create_dir(&root).unwrap();
    let sandbox = Sandbox {
        stdout: root.join("stdout.log"),
        stderr: root.join("stderr.log"),
        root,
    };
    let allocation = NodeAllocation {
        id: "lease-busy".into(),
        run_id: "run".into(),
        project_id: "project".into(),
        queue: "default".into(),
        resources: ResourceRequest {
            cpu_millicores: 2_000,
            memory_bytes: 8 * 1024 * 1024 * 1024,
            scratch_bytes: 1024,
            accelerators: Vec::new(),
            maximum_wall_millis: u64::try_from(WALL.as_millis()).unwrap(),
        },
        accelerator_devices: Vec::new(),
        role,
        state: "active".into(),
        fencing_token: 1,
        expires_at_millis: 4_000_000_000_000,
    };
    let context = AllocationLaunchContext {
        runmat_executable: &executable,
        allocation: &allocation,
        sandbox: &sandbox,
        server_url: "https://server.test",
        clock_domain_nonce: [1; 16],
    };
    let mut processes = AllocationProcesses::default();
    let started = Instant::now();
    match role {
        AllocationRole::Driver => {
            let bootstrap = DriverBootstrapCredential {
                run_id: allocation.run_id.clone(),
                org_id: "org".into(),
                project_id: allocation.project_id.clone(),
                allocation_lease_id: allocation.id.clone(),
                driver_lease_id: "driver-lease".into(),
                fencing_token: 1,
                credential: "credential".into(),
                ready_v1: false,
                expires_at_millis: allocation.expires_at_millis,
            };
            processes
                .launch_driver(context, &bootstrap, "fixture-node-identity")
                .await
        }
        AllocationRole::Worker => {
            let bootstrap = WorkerBootstrapCredential {
                run_id: allocation.run_id.clone(),
                org_id: "org".into(),
                project_id: allocation.project_id.clone(),
                allocation_lease_id: allocation.id.clone(),
                allocation_fencing_token: 1,
                driver_fencing_token: 1,
                endpoint_fingerprint: "f".repeat(64),
                run_key_envelope: vec![5; 32],
                expires_at_millis: allocation.expires_at_millis,
                relay_path: "/v1/execution/workers/lease-busy/relay".into(),
                relay_protocol: "runmat-worker-relay-v1".into(),
                relay_ticket: "ticket".into(),
                ready_v1: false,
            };
            let host = runmat_node_agent::inventory::host(
                runmat_execution::security::ExecutionTrustTier::CustomerTrusted,
            )
            .unwrap();
            processes
                .launch_worker(
                    context,
                    &bootstrap,
                    &host,
                    &runmat_process_host::ProcessSpawnEvidence::default(),
                )
                .await
        }
    }
    .unwrap();
    Run {
        processes,
        sandbox,
        started,
        _directory: directory,
    }
}

/// The script of a run that keeps `cores` cores busy. It first lifts the limit on the threads
/// of the user, which counts what else this user runs on the machine.
fn busy(cores: usize) -> String {
    format!(
        "ulimit -S -u \"$(ulimit -H -u)\"\nexport {BUSY}={cores}\nexec '{}' --exact busy_process --nocapture",
        std::env::current_exe().unwrap().display()
    )
}

#[tokio::test]
async fn a_busy_run_lasts_until_its_clock_on_one_core_and_on_two() {
    let mut prepare = |_: &str, _: Option<&WorkerRetirementScope>| Ok(());
    for (role, cores) in [
        (AllocationRole::Driver, 1),
        (AllocationRole::Driver, 2),
        (AllocationRole::Worker, 2),
    ] {
        let mut run = launch(role, &busy(cores)).await;
        let logs = |run: &Run| {
            std::fs::read_to_string(&run.sandbox.stdout).unwrap()
                + &std::fs::read_to_string(&run.sandbox.stderr).unwrap()
        };
        loop {
            // The service asks for finished and for overdue processes in turn.
            let ended = run.processes.reap_finished(&mut prepare).await.unwrap();
            assert!(
                ended.is_empty(),
                "{cores} core(s): the process ended after {:.1} s of its {} s: {}",
                run.started.elapsed().as_secs_f64(),
                WALL.as_secs(),
                logs(&run),
            );
            let now = chrono::Utc::now().timestamp_millis();
            let ended = run
                .processes
                .enforce_local_limits(now, &mut prepare)
                .await
                .unwrap();
            if !ended.is_empty() {
                break;
            }
            assert!(
                run.started.elapsed() < WALL + Duration::from_secs(5),
                "the clock did not end the run"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(run.started.elapsed() >= WALL - Duration::from_millis(50));
        assert!(
            logs(&run).contains(&format!("busy on {cores}")),
            "the process never became busy: {}",
            logs(&run)
        );
    }
}

#[tokio::test]
async fn a_run_ended_by_the_processor_time_limit_says_so() {
    let mut run = launch(AllocationRole::Driver, "kill -XCPU $$").await;
    let mut prepare = |_: &str, _: Option<&WorkerRetirementScope>| Ok(());
    while run
        .processes
        .reap_finished(&mut prepare)
        .await
        .unwrap()
        .is_empty()
    {
        assert!(run.started.elapsed() < Duration::from_secs(5));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let log = std::fs::read_to_string(&run.sandbox.stderr).unwrap();
    assert!(log.contains("used up its processor time"), "{log}");
}

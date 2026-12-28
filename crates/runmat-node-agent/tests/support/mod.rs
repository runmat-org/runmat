#![allow(dead_code)] // each test program uses a part of it

use std::os::unix::fs::PermissionsExt as _;
use std::time::{Duration, Instant};

use runmat_execution_transport_native::control::{
    AllocationRole, DriverBootstrapCredential, NodeAllocation, ResourceRequest,
    WorkerBootstrapCredential,
};
use runmat_node_agent::allocation::{AllocationLaunchContext, AllocationProcesses, Sandbox};

#[allow(dead_code)]
pub struct Run {
    pub processes: AllocationProcesses,
    pub sandbox: Sandbox,
    pub started: Instant,
    _directory: tempfile::TempDir,
}

/// Start `script` as the driver or worker of a run with the cluster time `wall`.
#[allow(dead_code)]
pub async fn launch(role: AllocationRole, wall: Duration, script: &str) -> Run {
    let mut processes = AllocationProcesses::default();
    let started = Instant::now();
    let (sandbox, directory) = add(
        &mut processes,
        "lease-busy",
        role,
        wall,
        4_000_000_000_000,
        script,
    )
    .await;
    Run {
        processes,
        sandbox,
        started,
        _directory: directory,
    }
}

/// Start `script` as one more run of the same node agent, with an allocation until `expires_at`.
pub async fn add(
    processes: &mut AllocationProcesses,
    id: &str,
    role: AllocationRole,
    wall: Duration,
    expires_at_millis: i64,
    script: &str,
) -> (Sandbox, tempfile::TempDir) {
    let memory_bytes = 8 * 1024 * 1024 * 1024;
    launch_in(
        processes,
        id,
        memory_bytes,
        role,
        wall,
        expires_at_millis,
        script,
    )
    .await
}

/// Start `script` as a run that requested `memory_bytes`.
pub async fn launch_in(
    processes: &mut AllocationProcesses,
    id: &str,
    memory_bytes: u64,
    role: AllocationRole,
    wall: Duration,
    expires_at_millis: i64,
    script: &str,
) -> (Sandbox, tempfile::TempDir) {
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
        id: id.into(),
        run_id: "run".into(),
        project_id: "project".into(),
        queue: "default".into(),
        resources: ResourceRequest {
            cpu_millicores: 2_000,
            memory_bytes,
            scratch_bytes: 1024,
            accelerators: Vec::new(),
            maximum_wall_millis: u64::try_from(wall.as_millis()).unwrap(),
        },
        accelerator_devices: Vec::new(),
        role,
        state: "active".into(),
        fencing_token: 1,
        expires_at_millis,
    };
    let context = AllocationLaunchContext {
        runmat_executable: &executable,
        allocation: &allocation,
        sandbox: &sandbox,
        server_url: "https://server.test",
        clock_domain_nonce: [1; 16],
    };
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
                .launch_driver(
                    context,
                    &bootstrap,
                    "fixture-node-identity",
                    &runmat_process_host::ProcessSpawnEvidence::default(),
                )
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
    (sandbox, directory)
}

const WAITS: &str = "RUNMAT_TEST_WAITS";

/// Not a test of its own: a process that waits, launched by [`waiting`].
#[test]
fn waiting_process() {
    if std::env::var_os(WAITS).is_some() {
        let line = format!("\nwaiting {}\n", std::process::id());
        std::io::Write::write_all(&mut std::io::stdout(), line.as_bytes()).unwrap();
        std::thread::sleep(Duration::from_secs(300));
    }
}

/// A script that runs `start` and prints the numbers of the `count` processes that `start` starts
/// with `waiting`, once all of them run.
///
/// They run this test program, because an orphan is recognized by its environment and macOS hides
/// the environment of its own programs, such as `sleep`.
pub fn waiting(count: u64, start: &str) -> String {
    let program = std::env::current_exe().unwrap();
    format!(
        r#"export {WAITS}=1
running=$(mktemp)
waiting() {{ exec '{}' --exact support::waiting_process --nocapture >> "$running"; }}
{start}
until [ "$(grep -c '^waiting ' "$running")" -ge {count} ]; do sleep 0.05; done
sed -n 's/^waiting //p' "$running"
rm "$running"
"#,
        program.display()
    )
}

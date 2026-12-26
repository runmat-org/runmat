#![cfg(target_os = "linux")]
//! A run may use more memory than it requested until another run needs what it requested.

use std::time::{Duration, Instant};

use runmat_execution_transport_native::control::AllocationRole;
use runmat_node_agent::allocation::{AllocationProcesses, Sandbox, WorkerRetirementScope};
use sysinfo::{ProcessRefreshKind, UpdateKind};

mod support;
use support::launch_in;

const MIB: u64 = 1024 * 1024;
const LONG: Duration = Duration::from_secs(600);
/// The allocations end long after the test.
const FAR: i64 = 4_000_000_000_000;
/// A child of the run holds 300 MB. The limits of the run are printed first.
const LARGE: &str =
    "ulimit -v\necho complete\n{ head -c 300000000 /dev/zero; sleep 300; } | tail -c 300000000";
/// More than any machine has, so that the request of this run is never covered.
const EVERYTHING: u64 = 1 << 50;

fn nothing_to_prepare(
    _: &str,
    _: Option<&WorkerRetirementScope>,
) -> runmat_node_agent::AgentResult<()> {
    Ok(())
}

async fn overdue(processes: &mut AllocationProcesses) -> Vec<String> {
    let now = chrono::Utc::now().timestamp_millis();
    let ended = processes
        .enforce_local_limits(now, &mut nothing_to_prepare)
        .await
        .unwrap();
    ended.into_iter().map(|(id, _)| id).collect()
}

/// The order in which Linux ends processes for lack of memory, for the child with the 300 MB.
fn score_of_the_large_child() -> Option<String> {
    let details = ProcessRefreshKind::new()
        .with_memory()
        .with_environ(UpdateKind::Always);
    let mut system = sysinfo::System::new();
    system.refresh_processes_specifics(details);
    let large = system
        .processes()
        .values()
        .filter(|process| process.name() == "tail" && process.memory() > 280_000_000)
        .find(|process| {
            let marker = "RUNMAT_EXECUTION_ALLOCATION_ID=lease-large";
            process.environ().iter().any(|entry| entry == marker)
        })?;
    let score = std::fs::read_to_string(format!("/proc/{}/oom_score_adj", large.pid())).unwrap();
    Some(score.trim().to_owned())
}

async fn large_run(processes: &mut AllocationProcesses) -> (Sandbox, tempfile::TempDir) {
    let role = AllocationRole::Driver;
    let run = launch_in(processes, "lease-large", 64 * MIB, role, LONG, FAR, LARGE).await;
    let started = Instant::now();
    while score_of_the_large_child().is_none() {
        assert!(started.elapsed() < Duration::from_secs(30));
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    run
}

#[tokio::test]
async fn a_run_over_its_request_ends_only_for_another_run() {
    let mut processes = AllocationProcesses::default();
    let (large, _large) = large_run(&mut processes).await;
    let own = std::process::Command::new("/bin/bash")
        .args(["-c", "ulimit -v"])
        .output()
        .unwrap();
    let own = String::from_utf8(own.stdout).unwrap();
    let limits = std::fs::read_to_string(&large.stdout).unwrap();
    assert_eq!(limits, format!("{own}complete\n"));

    assert!(overdue(&mut processes).await.is_empty());
    assert_eq!(score_of_the_large_child().as_deref(), Some("1000"));

    let role = AllocationRole::Worker;
    let small = "echo complete\nsleep 300";
    let _small = launch_in(
        &mut processes,
        "lease-small",
        EVERYTHING,
        role,
        LONG,
        FAR,
        small,
    )
    .await;
    assert_eq!(overdue(&mut processes).await, ["lease-large"]);
    assert_eq!(score_of_the_large_child(), None);
    assert!(overdue(&mut processes)
        .await
        .iter()
        .all(|id| id == "lease-large"));

    let log = std::fs::read_to_string(&large.stderr).unwrap();
    assert!(log.contains("had requested 0.07 GB"), "{log}");
    let reported = processes.take_ended_drivers();
    assert_eq!(reported.len(), 1);
    let reason = &reported[0].reason;
    assert!(
        reason.starts_with("memory-used-") && reason.ends_with("-of-64-mib"),
        "{reason}"
    );
    let used: u64 = reason.split('-').nth(2).unwrap().parse().unwrap();
    assert!((280..360).contains(&used), "{reason}");
    processes
        .terminate_all(&mut nothing_to_prepare)
        .await
        .unwrap();
}

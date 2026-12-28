#![cfg(unix)]
//! However a run ends, none of its processes stays behind.

use std::time::{Duration, Instant};

use runmat_execution_transport_native::control::AllocationRole;
use runmat_node_agent::allocation::{AllocationProcesses, WorkerRetirementScope};
use runmat_process_host::is_process_alive;

mod support;
use support::{add, launch, waiting, Run};

/// Start a child in the group of the run, one in its own group, and one in its own group whose
/// parent has ended.
const FAMILY: &str = "waiting &
set -m
waiting &
( waiting & )";

async fn family(role: AllocationRole, wall: Duration, last: &str) -> (Run, Vec<u32>) {
    let script = waiting(3, FAMILY) + "echo complete\n" + last;
    let run = launch(role, wall, &script).await;
    loop {
        let printed = std::fs::read_to_string(&run.sandbox.stdout).unwrap();
        if printed.contains("complete") {
            let children = printed.lines().filter_map(|line| line.parse().ok());
            let children = children.collect::<Vec<u32>>();
            assert_eq!(children.len(), 3, "{printed}");
            return (run, children);
        }
        assert!(run.started.elapsed() < Duration::from_secs(10), "{printed}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn assert_gone(run: &Run, children: &[u32], what: &str) {
    for (index, child) in children.iter().enumerate() {
        assert!(
            !is_process_alive(*child),
            "{what}: child {index} survived the end of {}",
            run.sandbox.root.display()
        );
    }
}

fn nothing_to_prepare(
    _: &str,
    _: Option<&WorkerRetirementScope>,
) -> runmat_node_agent::AgentResult<()> {
    Ok(())
}

#[tokio::test]
async fn the_clock_ends_every_process_of_a_run() {
    for role in [AllocationRole::Driver, AllocationRole::Worker] {
        let wall = Duration::from_secs(2);
        let (mut run, children) = family(role, wall, "wait; sleep 300").await;
        let ended = loop {
            let now = chrono::Utc::now().timestamp_millis();
            let ended = run
                .processes
                .enforce_local_limits(now, &mut nothing_to_prepare)
                .await
                .unwrap();
            if !ended.is_empty() {
                break ended;
            }
            assert!(
                run.started.elapsed() < 2 * wall,
                "the clock did not end the run"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        assert!(run.started.elapsed() >= wall - Duration::from_millis(50));
        assert_eq!(ended.len(), 1);
        assert_gone(&run, &children, "clock");
        let log = std::fs::read_to_string(&run.sandbox.stderr).unwrap();
        assert!(log.contains("the end of its cluster time of 2 s"), "{log}");
    }
}

#[tokio::test]
async fn a_cancelled_run_and_a_stopped_node_leave_no_process() {
    for role in [AllocationRole::Driver, AllocationRole::Worker] {
        let (mut run, children) = family(role, Duration::from_secs(600), "wait; sleep 300").await;
        // The server no longer lists the allocation of a cancelled run.
        let now = chrono::Utc::now().timestamp_millis();
        let ended = run
            .processes
            .fence_stale(&[], now, &mut nothing_to_prepare)
            .await
            .unwrap();
        assert_eq!(ended.len(), 1);
        assert_gone(&run, &children, "cancelled");

        let (mut run, children) = family(role, Duration::from_secs(600), "wait; sleep 300").await;
        let ended = run
            .processes
            .terminate_all(&mut nothing_to_prepare)
            .await
            .unwrap();
        assert_eq!(ended.len(), 1);
        assert_gone(&run, &children, "node stopped");
    }
}

#[tokio::test]
async fn a_run_that_ends_by_itself_leaves_no_process() {
    for last in ["exit 0", "kill -KILL $$"] {
        let (mut run, children) =
            family(AllocationRole::Worker, Duration::from_secs(600), last).await;
        let waiting = Instant::now();
        while run
            .processes
            .reap_finished(&mut nothing_to_prepare)
            .await
            .unwrap()
            .is_empty()
        {
            assert!(waiting.elapsed() < Duration::from_secs(10));
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_gone(&run, &children, last);
    }
}

/// A process that has ended but stays in the process table, because its parent, this test, does
/// not ask for it yet. It stands for one that waits for a disk and cannot be ended.
fn process_that_stays(group: u32) -> std::process::Child {
    use std::os::unix::process::CommandExt as _;
    std::process::Command::new("/bin/sleep")
        .arg("300")
        .process_group(i32::try_from(group).unwrap())
        .spawn()
        .unwrap()
}

async fn first_number(path: &std::path::Path) -> u32 {
    let waiting = Instant::now();
    loop {
        let printed = std::fs::read_to_string(path).unwrap();
        if let Some(number) = printed.lines().next().and_then(|line| line.parse().ok()) {
            return number;
        }
        assert!(waiting.elapsed() < Duration::from_secs(10), "{printed}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn a_run_that_does_not_end_leaves_the_others_alone() {
    let mut processes = AllocationProcesses::default();
    let mut runs = Vec::new();
    for (id, seconds) in [("lease-1", 1), ("lease-2", 1), ("lease-3", 600)] {
        let (sandbox, directory) = add(
            &mut processes,
            id,
            AllocationRole::Worker,
            Duration::from_secs(seconds),
            4_000_000_000_000,
            "echo $$\nsleep 300",
        )
        .await;
        runs.push((first_number(&sandbox.stdout).await, directory));
    }
    let mut staying = process_that_stays(runs[0].0);
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    let now = || chrono::Utc::now().timestamp_millis();
    let ended = processes
        .enforce_local_limits(now(), &mut nothing_to_prepare)
        .await
        .unwrap();
    let ended = ended.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    assert_eq!(ended, ["lease-2"]);
    assert!(!is_process_alive(runs[1].0));
    assert!(processes.contains("lease-1"), "the owner must stay");
    assert!(is_process_alive(runs[2].0), "a neighbor was ended");

    // The next attempt waits a while, so that the loop of the service serves the others.
    staying.wait().unwrap();
    let paused = Instant::now();
    loop {
        let ended = processes
            .enforce_local_limits(now(), &mut nothing_to_prepare)
            .await
            .unwrap();
        if let Some((id, _)) = ended.into_iter().find(|(id, _)| id != "lease-2") {
            assert_eq!(id, "lease-1");
            break;
        }
        assert!(paused.elapsed() < Duration::from_secs(15), "no new attempt");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(paused.elapsed() > Duration::from_secs(5));
    assert!(is_process_alive(runs[2].0), "a neighbor was ended");
    processes
        .terminate_all(&mut nothing_to_prepare)
        .await
        .unwrap();
    assert!(!is_process_alive(runs[2].0));
}

/// The parent of a process in the group of the run has left that group and never asks for it.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_parent_outside_the_group_does_not_hold_up_the_end() {
    let family = "( sleep 300 & exec setsid sleep 300 ) & echo $!\nsleep 1";
    for ended_by_itself in [false, true] {
        let last = if ended_by_itself { "" } else { "sleep 300" };
        let script = format!("{family}\n{last}");
        let mut run = launch(AllocationRole::Worker, Duration::from_secs(600), &script).await;
        let parent = first_number(&run.sandbox.stdout).await;
        tokio::time::sleep(Duration::from_millis(1_500)).await;
        assert!(is_process_alive(parent));
        let ending = Instant::now();
        let ended = if ended_by_itself {
            run.processes.reap_finished(&mut nothing_to_prepare).await
        } else {
            run.processes.terminate_all(&mut nothing_to_prepare).await
        };
        assert_eq!(ended.unwrap().len(), 1, "by itself: {ended_by_itself}");
        assert!(ending.elapsed() < Duration::from_secs(3));
        assert!(!is_process_alive(parent));
    }
}

#[tokio::test]
async fn a_finished_run_may_store_its_result_until_its_allocation_ends() {
    let wall = Duration::from_secs(1);
    let file = "\"$RUNMAT_EXECUTION_RUN_FINISHED_FILE\"";
    // The driver of an earlier attempt left its file; the last allocation ends with its time.
    for (touched, allocated, expected, reason) in [
        (file, 4_000, 4_000, "the run had finished"),
        ("finished-earlier", 4_000, 1_250, "the end of its cluster"),
        (file, 1_000, 1_250, "the run had finished"),
    ] {
        let mut processes = AllocationProcesses::default();
        let now = || chrono::Utc::now().timestamp_millis();
        let started = now();
        let (sandbox, _directory) = add(
            &mut processes,
            "lease-1",
            AllocationRole::Driver,
            wall,
            started + allocated,
            &format!("touch {touched}\nsleep 300"),
        )
        .await;
        let ended = loop {
            let ended = processes
                .enforce_local_limits(now(), &mut nothing_to_prepare)
                .await
                .unwrap();
            if !ended.is_empty() {
                break now() - started;
            }
            assert!(now() - started < 10_000, "nothing ended the run");
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let log = std::fs::read_to_string(&sandbox.stderr).unwrap();
        assert!(log.contains(reason), "{touched}, {allocated}: {log}");
        assert!(
            (expected..expected + 1_500).contains(&ended),
            "{touched}, {allocated}: ended after {ended} ms"
        );
    }
}

/// One server gives the allocation an hour more for sending the files, another does not.
#[tokio::test]
async fn the_cluster_time_counts_from_the_first_start_of_the_driver() {
    let wall = Duration::from_secs(3);
    let now = || chrono::Utc::now().timestamp_millis();
    for more in [62 * 60_000, 2 * 60_000] {
        let state = tempfile::tempdir().unwrap();
        let mut first = None;
        let begin = now();
        let expires = begin + 3_000 + more;
        // The second start is that of another node agent, on the same allocation.
        for _ in 0..2 {
            let mut processes = AllocationProcesses::recorded_in(state.path());
            let script = "echo $RUNMAT_EXECUTION_RUN_END_UNIX_MILLIS\nsleep 300";
            let role = AllocationRole::Driver;
            let (sandbox, _directory) =
                add(&mut processes, "lease-1", role, wall, expires, script).await;
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            let end = std::fs::read_to_string(&sandbox.stdout).unwrap();
            let end = end.trim().parse::<i64>().unwrap();
            assert!((begin + 3_000..begin + 4_000).contains(&end), "{more}");
            assert_eq!(*first.get_or_insert(end), end, "{more}");
            let ended = processes
                .enforce_local_limits(end - 1, &mut nothing_to_prepare)
                .await
                .unwrap();
            assert_eq!(ended.len(), 0, "{more}");
            // The driver may use a quarter of so short a time to report the end itself.
            let ended = processes
                .enforce_local_limits(end + 751, &mut nothing_to_prepare)
                .await
                .unwrap();
            assert_eq!(ended.len(), 1, "{more}");
        }
        // The server does not list the allocation any more.
        let processes = AllocationProcesses::recorded_in(state.path());
        processes.forget_starts(&[]).unwrap();
        let left = std::fs::read_dir(state.path().join("run-processes")).unwrap();
        let left = left.map(|entry| entry.unwrap().path());
        assert_eq!(
            left.filter(|path| path.ends_with("lease-1.started"))
                .count(),
            0
        );
    }
}

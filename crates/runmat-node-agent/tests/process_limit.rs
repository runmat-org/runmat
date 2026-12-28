#![cfg(unix)]
//! The number of processes is limited for each run, whatever else its user runs.

use std::time::{Duration, Instant};

use runmat_execution_transport_native::control::AllocationRole;
use runmat_node_agent::allocation::{maximum_run_processes, WorkerRetirementScope};
use runmat_process_host::is_process_alive;

mod support;
use support::{launch, waiting, Run};

const THREADS: &str = "RUNMAT_TEST_THREADS";
const LONG: Duration = Duration::from_secs(600);

/// Not a test of its own: a process with many threads, launched by a test below.
#[test]
fn threaded_process() {
    let Ok(threads) = std::env::var(THREADS) else {
        return;
    };
    for _ in 0..threads.parse::<usize>().unwrap() {
        std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(|| std::thread::sleep(LONG))
            .unwrap();
    }
    println!("complete");
    std::thread::sleep(LONG);
}

fn nothing_to_prepare(
    _: &str,
    _: Option<&WorkerRetirementScope>,
) -> runmat_node_agent::AgentResult<()> {
    Ok(())
}

async fn printed(run: &Run) -> String {
    loop {
        let printed = std::fs::read_to_string(&run.sandbox.stdout).unwrap();
        if printed.contains("complete") {
            return printed;
        }
        assert!(
            run.started.elapsed() < Duration::from_secs(30),
            "{printed}{}",
            std::fs::read_to_string(&run.sandbox.stderr).unwrap()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn overdue(run: &mut Run) -> usize {
    run.processes
        .enforce_local_limits(
            chrono::Utc::now().timestamp_millis(),
            &mut nothing_to_prepare,
        )
        .await
        .unwrap()
        .len()
}

#[tokio::test]
async fn a_run_keeps_the_limit_the_administrator_chose() {
    let limits = "ulimit -S -u; ulimit -H -u";
    let own = std::process::Command::new("/bin/bash")
        .args(["-c", limits])
        .output()
        .unwrap();
    let own = String::from_utf8(own.stdout).unwrap();
    for role in [AllocationRole::Driver, AllocationRole::Worker] {
        let run = launch(role, LONG, &format!("{limits}\necho complete")).await;
        assert_eq!(printed(&run).await, format!("{own}complete\n"));
    }
}

#[tokio::test]
async fn threads_do_not_count() {
    let threads = 2 * maximum_run_processes();
    let script = format!(
        "export MALLOC_ARENA_MAX=1 {THREADS}={threads}\nexec '{}' --exact threaded_process --nocapture",
        std::env::current_exe().unwrap().display()
    );
    let mut run = launch(AllocationRole::Worker, LONG, &script).await;
    printed(&run).await;
    assert_eq!(overdue(&mut run).await, 0);
    run.processes
        .terminate_all(&mut nothing_to_prepare)
        .await
        .unwrap();
}

/// Unix systems count the threads of all programs of a user together.
#[tokio::test]
async fn a_worker_starts_its_threads_while_its_user_runs_many_others() {
    let threads = |count: usize| {
        let test = std::env::current_exe().unwrap();
        format!(
            "export MALLOC_ARENA_MAX=1 {THREADS}={count}\nexec '{}' --exact threaded_process --nocapture",
            test.display()
        )
    };
    let directory = tempfile::tempdir().unwrap();
    let log = directory.path().join("others.log");
    let mut others = std::process::Command::new("/bin/bash")
        .args(["-c", &threads(500)])
        .stdout(std::fs::File::create(&log).unwrap())
        .spawn()
        .unwrap();
    let waiting = Instant::now();
    while !std::fs::read_to_string(&log).unwrap().contains("complete") {
        assert!(waiting.elapsed() < Duration::from_secs(30));
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let mut run = launch(AllocationRole::Worker, LONG, &threads(8)).await;
    printed(&run).await;
    run.processes
        .terminate_all(&mut nothing_to_prepare)
        .await
        .unwrap();
    others.kill().unwrap();
    others.wait().unwrap();
}

#[tokio::test]
async fn a_run_with_too_many_processes_ends_and_its_neighbour_does_not() {
    let limit = maximum_run_processes();
    let half = limit / 2 + 5;
    // Every second process loses its parent and leaves the process group of the run.
    let crowd = waiting(
        2 * half,
        &format!("set -m\nfor i in $(seq {half}); do waiting & ( waiting & ); done"),
    ) + "echo complete\nwait";
    let small = "sleep 300 & echo $!\necho complete\nwait";
    let mut neighbour = launch(AllocationRole::Worker, LONG, small).await;
    let beside = printed(&neighbour).await;
    let mut crowded = launch(AllocationRole::Worker, LONG, &crowd).await;
    let children = printed(&crowded).await;

    let looking = Instant::now();
    assert_eq!(overdue(&mut crowded).await, 1);
    println!("ended {limit} processes in {:?}", looking.elapsed());
    let alive = |printed: &str| {
        let ids = printed.lines().filter_map(|line| line.parse().ok());
        ids.filter(|id| is_process_alive(*id)).count()
    };
    assert_eq!(alive(&children), 0);
    let log = std::fs::read_to_string(&crowded.sandbox.stderr).unwrap();
    let count = 2 * half + 1;
    assert!(
        log.contains(&format!(
            "run {} was ended: it had {count} processes at once, and one run may have {limit}",
            "run"
        )),
        "{log}"
    );

    assert_eq!(overdue(&mut neighbour).await, 0);
    assert_eq!(alive(&beside), 1);
    neighbour
        .processes
        .terminate_all(&mut nothing_to_prepare)
        .await
        .unwrap();
}

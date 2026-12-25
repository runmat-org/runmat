#![cfg(unix)]
//! A cluster run lasts until its clock ends it, however many cores it uses.

use std::time::Duration;

use runmat_execution_transport_native::control::AllocationRole;
use runmat_node_agent::allocation::WorkerRetirementScope;

mod support;
use support::{launch, Run};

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
        let mut run = launch(role, WALL, &busy(cores)).await;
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
    let mut run = launch(AllocationRole::Driver, WALL, "kill -XCPU $$").await;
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

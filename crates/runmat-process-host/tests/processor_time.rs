#![cfg(unix)]
//! The processor-time limit counts the time of all cores of a process together.

use std::time::{Duration, Instant};

use runmat_process_host::{HostCommand, ResourceLimits};

const BUSY: &str = "RUNMAT_TEST_BUSY_CORES";

/// Not a test of its own: the process that the test below launches.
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
    spin()
}

#[tokio::test]
async fn processor_time_adds_up_over_cores_and_its_end_is_recognized() {
    for cores in [1, 2] {
        let mut command = HostCommand::new(std::env::current_exe().unwrap());
        command.arguments = vec!["--exact".into(), "busy_process".into()];
        command.environment.insert(BUSY.into(), cores.to_string());
        command.resource_limits = ResourceLimits {
            cpu_seconds: Some(4),
            ..ResourceLimits::default()
        };
        let started = Instant::now();
        let mut child = command.spawn().await.unwrap();
        let exit = tokio::time::timeout(Duration::from_secs(60), child.wait())
            .await
            .expect("the system ends the process")
            .unwrap();
        println!("{cores} busy core(s): ended after {:?}", started.elapsed());
        assert!(exit.reached_processor_time(), "{exit:?}");
        // Two cores may use the four seconds in two, but not faster.
        assert!(started.elapsed() > Duration::from_millis(3_500 / cores));
    }
}

#[tokio::test]
async fn an_ordinary_exit_did_not_reach_its_processor_time() {
    for script in ["exit 0", "exit 24", "kill -KILL $$"] {
        let mut command = HostCommand::new("/bin/sh");
        command.arguments = vec!["-c".into(), script.into()];
        let exit = command.spawn().await.unwrap().wait().await.unwrap();
        assert!(!exit.reached_processor_time(), "{script}: {exit:?}");
    }
}

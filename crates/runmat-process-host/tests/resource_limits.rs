#![cfg(unix)]

use runmat_process_host::{HostCommand, ResourceLimits};

#[tokio::test]
async fn supported_resource_limits_are_applied_before_exec() {
    let limits = vec![ResourceLimits {
        cpu_seconds: Some(60),
        ..ResourceLimits::default()
    }];
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let limits = {
        let mut limits = limits;
        limits.extend([
            ResourceLimits {
                memory_bytes: Some(8 * 1024 * 1024 * 1024),
                ..ResourceLimits::default()
            },
            ResourceLimits {
                process_count: Some(64),
                ..ResourceLimits::default()
            },
        ]);
        limits
    };
    for limits in limits {
        let mut command = HostCommand::new("/usr/bin/true");
        command.resource_limits = limits;
        let mut child = command.spawn().await.unwrap();
        assert!(child.wait().await.unwrap().success);
    }
}

#[tokio::test]
async fn a_process_ends_after_its_elapsed_time_without_its_owner() {
    use std::time::{Duration, Instant};

    let directory = tempfile::tempdir().unwrap();
    let started_by_it = directory.path().join("child");
    let started = Instant::now();
    let mut command = HostCommand::new("/bin/sh");
    command.arguments = vec![
        "-c".into(),
        "sleep 300 & echo $! > \"$0\"; wait".into(),
        started_by_it.to_string_lossy().into_owned(),
    ];
    command.resource_limits = ResourceLimits {
        elapsed_seconds: Some(2),
        ..ResourceLimits::default()
    };
    // Nothing here ends the process; only its state is read.
    let mut child = command.spawn().await.unwrap();
    let exit = tokio::time::timeout(Duration::from_secs(30), child.wait())
        .await
        .expect("the system ends the process")
        .unwrap();
    assert_eq!(exit.signal, Some(14), "{exit:?}");
    assert!(started.elapsed() >= Duration::from_millis(1_900));
    // The limit reaches only the process itself: a program it started stays.
    let left = std::fs::read_to_string(started_by_it).unwrap();
    let left = left.trim().parse::<u32>().unwrap();
    assert!(runmat_process_host::is_process_alive(left));
    // SAFETY: the number belongs to the living process this test started.
    assert_eq!(unsafe { libc::kill(left as i32, libc::SIGKILL) }, 0);
}

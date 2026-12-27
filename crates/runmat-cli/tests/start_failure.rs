#![cfg(target_os = "linux")]
//! A driver or worker that cannot start for lack of memory ends and says why.

use std::os::unix::process::ExitStatusExt as _;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn a_process_without_memory_for_its_threads_ends() {
    let directory = tempfile::tempdir().unwrap();
    let program = env!("CARGO_BIN_EXE_runmat");
    let program_bytes = std::fs::metadata(program).unwrap().len();
    let mut explained = 0;
    // How far a start gets depends on the cores of the machine, so several limits are tried.
    for mebibytes in [512_u64, 768, 1024, 1536, 2048, 4096] {
        for mode in ["--__runmat-execution-worker", "--__runmat-execution-driver"] {
            let error = directory.path().join("stderr");
            let mut child = Command::new("bash")
                .arg("-c")
                .arg(format!(
                    "ulimit -v {}; exec \"$0\" {mode}",
                    mebibytes * 1024
                ))
                .arg(program)
                .env("RUNMAT_EXECUTION_WORKER_REMOTE", "1")
                .env("RUNMAT_EXECUTION_DRIVER_LEASE_ID", "lease")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(std::fs::File::create(&error).unwrap())
                .spawn()
                .unwrap();
            let started = Instant::now();
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break status;
                }
                if started.elapsed() > Duration::from_secs(10) {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!(
                        "{mode} with {mebibytes} MiB hangs after: {}",
                        std::fs::read_to_string(&error).unwrap()
                    );
                }
                std::thread::sleep(Duration::from_millis(50));
            };
            assert!(!status.success(), "{mode} with {mebibytes} MiB: {status}");
            if matches!(status.signal(), Some(9 | 11)) && mebibytes << 20 < program_bytes {
                // Linux has no room to load the program itself, which then cannot say anything.
                // A debug build can be larger than 1 GiB.
                continue;
            }
            let reason = std::fs::read_to_string(&error).unwrap();
            assert!(
                !reason.trim().is_empty(),
                "{mode} with {mebibytes} MiB says nothing: {status}, program of {program_bytes} bytes"
            );
            explained += 1;
        }
    }
    assert!(explained >= 2, "no limit let the program start");
}

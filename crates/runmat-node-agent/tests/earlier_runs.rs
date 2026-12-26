#![cfg(target_os = "linux")]
//! A node agent ends what a killed one has left behind, and nothing else.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use runmat_execution_transport_native::control::AllocationRole;
use runmat_node_agent::allocation::{
    active_runs, end_earlier_runs, AllocationProcesses, EarlierRun, Sandbox,
};
use runmat_process_host::is_process_alive;

mod support;
use support::add;

/// One child in the group of the run, one in its own group, and one whose parent has ended.
const FAMILY: &str = "echo $$
sleep 300 & echo $!
set -m
sleep 300 & echo $!
( sleep 300 & echo $! )
echo complete
wait";

struct Left {
    state: tempfile::TempDir,
    processes: Vec<u32>,
    _directory: tempfile::TempDir,
}

/// A node agent that starts a run and is then killed.
async fn left_behind(role: AllocationRole) -> Left {
    let state = tempfile::tempdir().unwrap();
    let mut agent = AllocationProcesses::recorded_in(state.path());
    let wall = Duration::from_secs(600);
    let run = add(
        &mut agent,
        "lease-old",
        role,
        wall,
        4_000_000_000_000,
        FAMILY,
    )
    .await;
    let (sandbox, _directory): (Sandbox, _) = run;
    let processes = printed(&sandbox.stdout).await;
    // A killed process runs no destructor.
    std::mem::forget(agent);
    Left {
        state,
        processes,
        _directory,
    }
}

async fn printed(log: &Path) -> Vec<u32> {
    let waiting = Instant::now();
    loop {
        let printed = std::fs::read_to_string(log).unwrap_or_default();
        if printed.contains("complete") {
            let numbers = printed.lines().filter_map(|line| line.parse().ok());
            return numbers.collect();
        }
        assert!(waiting.elapsed() < Duration::from_secs(20), "{printed}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// The leader stays a zombie of this test, because nobody waits for it.
fn runs(process: u32) -> bool {
    let status = std::fs::read_to_string(format!("/proc/{process}/stat")).unwrap_or_default();
    is_process_alive(process) && !status.contains(") Z ")
}

fn bash() -> PathBuf {
    std::fs::canonicalize("/bin/bash").unwrap()
}

fn run(allocation_id: &str, driver: bool) -> EarlierRun {
    EarlierRun {
        allocation_id: allocation_id.into(),
        driver,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_of_a_killed_node_agent_is_ended_with_all_its_processes() {
    for role in [AllocationRole::Driver, AllocationRole::Worker] {
        let left = left_behind(role).await;
        assert_eq!(left.processes.len(), 4);
        let active = || active_runs(left.state.path()).unwrap().unwrap();
        assert_eq!(active(), [run("lease-old", role == AllocationRole::Driver)]);
        let (ended, failure) = end_earlier_runs(left.state.path(), Path::new("/none"))
            .await
            .unwrap();
        assert!(failure.is_none(), "{failure:?}");
        assert_eq!(ended, [run("lease-old", role == AllocationRole::Driver)]);
        for process in &left.processes {
            assert!(!runs(*process), "process {process} goes on");
        }
        assert_eq!(active(), []);
    }
}

/// The system has given the number of the ended run to a program of somebody else.
#[tokio::test(flavor = "multi_thread")]
async fn another_program_with_the_same_number_is_left_alone() {
    let left = left_behind(AllocationRole::Driver).await;
    let path = left.state.path().join("run-processes/lease-old.json");
    let written = std::fs::read(&path).unwrap();
    let kept: serde_json::Value = serde_json::from_slice(&written).unwrap();
    let (ended, _) = end_earlier_runs(left.state.path(), Path::new("/none"))
        .await
        .unwrap();
    assert_eq!(ended.len(), 1);

    let mut foreign = Foreign::start(&[], "").await;
    // Each time, all but one of the recorded properties are those of the foreign program.
    let own = serde_json::json!({
        "processId": foreign.child.id(),
        "startedAtSeconds": started_at(foreign.child.id()),
        "program": bash(),
        "processGroup": runmat_process_host::process_group(foreign.child.id()),
    });
    for different in ["startedAtSeconds", "program", "processGroup"] {
        let mut record = kept.clone();
        for (name, value) in own.as_object().unwrap() {
            record[name] = value.clone();
        }
        record[different] = match different {
            "program" => "/usr/bin/another".into(),
            _ => (own[different].as_u64().unwrap() - 100).into(),
        };
        std::fs::write(&path, record.to_string()).unwrap();
        let active = active_runs(left.state.path()).unwrap();
        assert_eq!(
            active,
            Some(Vec::new()),
            "counted despite another {different}"
        );
        let (ended, failure) = end_earlier_runs(left.state.path(), Path::new("/none"))
            .await
            .unwrap();
        assert!(foreign.goes_on(), "ended despite another {different}");
        // Nothing of the run itself is left, so its place can be returned.
        assert_eq!(ended, [run("lease-old", true)]);
        assert!(failure.is_none());
    }
}

/// Earlier versions wrote no record, so only the environment of the program tells.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_without_a_record_is_ended_only_if_it_is_certain() {
    let state = tempfile::tempdir().unwrap();
    let identity = |state: &Path| {
        let sandbox = state.join("allocations/lease-old/endpoint-identity.json");
        ("RUNMAT_EXECUTION_ENDPOINT_IDENTITY_FILE", sandbox)
    };
    let nonce = |nonce: &str| ("RUNMAT_EXECUTION_DRIVER_PROCESS_NONCE", nonce.into());
    let mut other_state = state.path().as_os_str().to_owned();
    other_state.push("-of-another-agent");
    let mut without_nonce = Foreign::start(&[identity(state.path())], DRIVER).await;
    let mut elsewhere =
        Foreign::start(&[identity(Path::new(&other_state)), nonce("other")], DRIVER).await;
    let mut otherwise_started =
        Foreign::start(&[identity(state.path()), nonce("script")], "run.m").await;
    let mut own = Foreign::start(&[identity(state.path()), nonce("own")], DRIVER).await;

    let active = active_runs(state.path()).unwrap();
    assert_eq!(active, Some(vec![run("lease-old", true)]));
    // The new node agent starts another RunMat than the earlier one did.
    let another = Path::new("/usr/bin/another");
    let (ended, _) = end_earlier_runs(state.path(), another).await.unwrap();
    assert_eq!(ended, [run("lease-old", true)]);
    assert!(!own.goes_on());
    assert!(without_nonce.goes_on());
    assert!(otherwise_started.goes_on());
    assert!(elsewhere.goes_on());
}

const DRIVER: &str = "--__runmat-execution-driver";

/// A shell with a child, in a group of its own, that is no run of the node agent under test.
struct Foreign {
    child: Child,
}

impl Foreign {
    async fn start(environment: &[(&str, PathBuf)], argument: &str) -> Self {
        let mut command = Command::new(bash());
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        let child = command
            .args(["-c", "sleep 300 & wait", "runmat", argument])
            .envs(environment.iter().map(|(name, value)| (name, value)))
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        Self { child }
    }

    fn goes_on(&mut self) -> bool {
        self.child.try_wait().unwrap().is_none()
    }
}

impl Drop for Foreign {
    fn drop(&mut self) {
        let group = format!("-{}", self.child.id());
        let _ = Command::new("kill").args(["-9", "--", &group]).status();
        let _ = self.child.wait();
    }
}

fn started_at(process: u32) -> u64 {
    let process = sysinfo::Pid::from_u32(process);
    let mut system = sysinfo::System::new();
    system.refresh_process(process);
    system.process(process).unwrap().start_time()
}

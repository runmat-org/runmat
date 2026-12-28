//! A local `.fea` run stops on Ctrl-C and at `--time-limit`: soon, without a worker process left
//! and without a saved result.
#![cfg(unix)]

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[allow(dead_code)]
#[path = "support/fea_admission.rs"]
mod fea_admission;
#[allow(dead_code)]
#[path = "support/local_offline.rs"]
mod local_offline;

/// A beam whose mesh and solve take far longer than these tests wait.
fn write_study(root: &Path) {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    let study = std::fs::read_to_string(examples.join("cantilever-static.fea")).unwrap();
    assert!(study.contains("target_size = 0.15 m"));
    std::fs::write(
        root.join("beam.fea"),
        study.replace("target_size = 0.15 m", "target_size = 0.008 m"),
    )
    .unwrap();
    let material = "cantilever-static.materials.module";
    std::fs::copy(examples.join(material), root.join(material)).unwrap();
    std::fs::create_dir(root.join("geometry")).unwrap();
    let geometry = "geometry/cantilever.step";
    std::fs::copy(examples.join(geometry), root.join(geometry)).unwrap();
}

fn start(root: &Path, limit: &[&str]) -> (Child, fea_admission::AdmissionServer) {
    write_study(root);
    let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
    local_offline::configure(&mut command, root);
    let server = fea_admission::AdmissionServer::configure(&mut command, root);
    let child = command
        .current_dir(root)
        .args(["run", "beam.fea"])
        .args(limit)
        .env("RUNMAT_FEA_PROGRESS", "json")
        .env("RUNMAT_FEA_STUDY_ARTIFACT_ROOT", root.join("results"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    (child, server)
}

fn workers_of(parent: u32) -> Vec<String> {
    let output = Command::new("ps")
        .args(["-A", "-o", "pid=,ppid="])
        .output()
        .unwrap();
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let pid = fields.next()?;
            (fields.next()? == parent.to_string()).then(|| pid.to_owned())
        })
        .collect()
}

/// The state and parent of a process that still runs. One that ended and only waits to be collected
/// does not run.
fn running(pid: &str) -> Option<String> {
    let output = Command::new("ps")
        .args(["-p", pid, "-o", "stat=,ppid="])
        .output()
        .unwrap();
    let state = String::from_utf8(output.stdout).unwrap();
    let state = state.trim();
    (!state.is_empty() && !state.starts_with('Z')).then(|| format!("{pid} ({state})"))
}

/// The system may still be ending a killed worker when the run is over, so this waits a little.
fn assert_workers_end(workers: &[String], text: &str) {
    let ended = Instant::now();
    loop {
        let left: Vec<_> = workers.iter().filter_map(|pid| running(pid)).collect();
        if left.is_empty() {
            return;
        }
        assert!(
            ended.elapsed() < Duration::from_secs(5),
            "5 s after the run, workers {left:?} (state, parent) are still running: {text}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Waits until `child` runs a worker, and returns the workers and its standard error.
fn wait_for_worker(child: &mut Child) -> (Vec<String>, BufReader<std::process::ChildStderr>) {
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut seen = String::new();
    loop {
        let start = seen.len();
        assert_ne!(
            stderr.read_line(&mut seen).unwrap(),
            0,
            "the run ended before it meshed: {seen}"
        );
        if seen[start..].contains("\"phase\":\"mesh_prep\"") {
            break;
        }
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let workers = workers_of(child.id());
        if !workers.is_empty() {
            return (workers, stderr);
        }
        assert!(Instant::now() < deadline, "no worker started: {seen}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Reads the rest of standard error while the run ends, then checks what it left behind.
fn assert_stopped(
    mut child: Child,
    mut stderr: BufReader<std::process::ChildStderr>,
    workers: &[String],
    root: &Path,
    longest: Duration,
) -> String {
    let started = Instant::now();
    let mut rest = String::new();
    stderr.read_to_string(&mut rest).unwrap();
    let status = child.wait().unwrap();
    assert!(!status.success(), "{rest}");
    assert!(
        started.elapsed() < longest,
        "stopping took {:?}: {rest}",
        started.elapsed()
    );
    assert_workers_end(workers, &rest);
    let mut directories = vec![root.join("results")];
    while let Some(directory) = directories.pop() {
        for entry in std::fs::read_dir(directory).into_iter().flatten() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                directories.push(path);
            } else {
                let name = path.to_string_lossy().into_owned();
                assert!(!name.contains("manifest"), "a result was saved: {name}");
            }
        }
    }
    rest
}

#[test]
fn ctrl_c_stops_the_run_and_its_workers() {
    let project = tempfile::tempdir().unwrap();
    let (mut child, _server) = start(project.path(), &[]);
    let (workers, stderr) = wait_for_worker(&mut child);
    // SAFETY: `child` is running and has not been waited for.
    assert_eq!(
        unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
        0
    );
    let text = assert_stopped(
        child,
        stderr,
        &workers,
        project.path(),
        Duration::from_secs(15),
    );
    assert!(
        text.contains("the run was cancelled; no result was saved"),
        "{text}"
    );
}

#[test]
fn a_run_stops_at_its_time_limit_and_says_how_to_go_on() {
    let project = tempfile::tempdir().unwrap();
    let (mut child, _server) = start(project.path(), &["--time-limit", "20s"]);
    let (workers, stderr) = wait_for_worker(&mut child);
    let text = assert_stopped(
        child,
        stderr,
        &workers,
        project.path(),
        Duration::from_secs(40),
    );
    assert!(
        text.contains("The run reached its time limit of 20 s while"),
        "{text}"
    );
    assert!(
        text.contains("Run it again with a longer `--time-limit`, or without it for no limit."),
        "{text}"
    );
}

//! A local study names its steps on a terminal, and nowhere else.
#![cfg(unix)]

use std::fs;
use std::io::Read;
use std::os::fd::{FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use tempfile::TempDir;

#[path = "support/local_offline.rs"]
mod local_offline;

const STUDY: &str = include_str!("fixtures/typed_box_loaded_static.fea");
const FIRST_STEPS: [&str; 4] = [
    "Loading the geometry",
    "Meshing",
    "Assembling the equations",
    "Solving",
];

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Project(TempDir);

impl Project {
    fn new(study: &str) -> Self {
        let directory = TempDir::new().unwrap();
        fs::create_dir_all(directory.path().join("geometry")).unwrap();
        fs::write(
            directory.path().join("geometry/box.brep"),
            include_bytes!("../../runmat-geometry/io/tests/fixtures/box.brep"),
        )
        .unwrap();
        fs::write(
            directory.path().join("materials.module"),
            include_str!("fixtures/materials.module"),
        )
        .unwrap();
        fs::write(directory.path().join("study.fea"), study).unwrap();
        Self(directory)
    }

    /// A published example with the geometry and materials it imports.
    fn example(name: &str) -> Self {
        let examples = repository().join("docs/simulation/examples");
        let project = Self::new(&fs::read_to_string(examples.join(name)).unwrap());
        for (from, to) in [
            (examples.clone(), project.0.path().to_path_buf()),
            (examples.join("geometry"), project.0.path().join("geometry")),
        ] {
            for entry in fs::read_dir(from).unwrap() {
                let path = entry.unwrap().path();
                if path.is_file() && path.extension().is_none_or(|kind| kind != "fea") {
                    fs::copy(&path, to.join(path.file_name().unwrap())).unwrap();
                }
            }
        }
        project
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
        command
            .current_dir(self.0.path())
            .args(["--offline", "run", "study.fea"])
            .args(args)
            .env_remove("RUST_LOG")
            .stdin(Stdio::null());
        local_offline::configure(&mut command, self.0.path());
        command
    }
}

/// Runs the command with standard error on a pseudo-terminal and returns what it showed.
fn on_a_terminal(command: Command) -> (ExitStatus, String, String) {
    on_a_terminal_until(command, None)
}

/// As [`on_a_terminal`], and interrupts the command once the terminal shows the line `last`.
fn on_a_terminal_until(mut command: Command, last: Option<&str>) -> (ExitStatus, String, String) {
    let (mut master, mut slave) = (0, 0);
    // SAFETY: openpty fills both descriptors on success; the optional arguments may be null.
    let (master, slave) = unsafe {
        assert_eq!(
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            0
        );
        (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave))
    };
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::from(slave))
        .spawn()
        .unwrap();
    // The command keeps a copy of the terminal; without this the reader never sees its end.
    drop(command);
    let mut last = last.map(|line| format!("{line}\r\n"));
    let process = child.id() as libc::pid_t;
    let reader = std::thread::spawn(move || {
        let mut shown = Vec::new();
        let mut terminal = fs::File::from(master);
        let mut block = [0_u8; 4096];
        // Linux reports the end of a terminal as an error.
        while let Ok(count @ 1..) = terminal.read(&mut block) {
            shown.extend_from_slice(&block[..count]);
            let so_far = String::from_utf8_lossy(&shown);
            if last.as_ref().is_some_and(|line| so_far.contains(line)) {
                last = None;
                // SAFETY: the command holds the terminal open, so it is still running.
                assert_eq!(unsafe { libc::kill(process, libc::SIGINT) }, 0);
            }
        }
        String::from_utf8(shown).unwrap().replace("\r\n", "\n")
    });
    let mut stdout = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut stdout)
        .unwrap();
    let status = child.wait().unwrap();
    (status, stdout, reader.join().unwrap())
}

fn assert_no_steps(shown: &str) {
    for step in FIRST_STEPS.iter().chain(&["Saving the results"]) {
        assert!(!shown.lines().any(|line| line == *step), "{shown}");
    }
}

#[test]
fn a_terminal_shows_each_step_once_in_order() {
    let (status, _, shown) = on_a_terminal(Project::new(STUDY).command(&[]));
    assert!(status.success(), "{shown}");
    let lines = shown.lines().collect::<Vec<_>>();
    assert_eq!(lines[..4], FIRST_STEPS, "{shown}");
    assert!(lines.contains(&"Saving the results"), "{shown}");
    let mut unique = lines.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), lines.len(), "{shown}");
}

#[test]
fn a_file_receives_no_steps() {
    let project = Project::new(STUDY);
    let path = project.0.path().join("stderr.txt");
    let status = project
        .command(&[])
        .stdout(Stdio::null())
        .stderr(fs::File::create(&path).unwrap())
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(fs::read_to_string(path).unwrap(), "");
}

#[test]
fn a_pipe_receives_no_steps() {
    let output = Project::new(STUDY).command(&[]).output().unwrap();
    assert!(output.status.success());
    assert_eq!(String::from_utf8_lossy(&output.stderr), "");
}

#[test]
fn json_output_shows_no_steps_on_a_terminal() {
    let (status, stdout, shown) = on_a_terminal(Project::new(STUDY).command(&["--json"]));
    assert!(status.success(), "{shown}");
    serde_json::from_str::<serde_json::Value>(&stdout).unwrap();
    assert_eq!(shown, "");
}

#[test]
fn a_terminal_with_the_run_log_shows_no_steps_beside_it() {
    let project = Project::new(STUDY);
    let mut command = project.command(&[]);
    command.env("RUST_LOG", "info");
    let (status, _, shown) = on_a_terminal(command);
    assert!(status.success(), "{shown}");
    assert!(shown.contains("Saving the results"), "{shown}");
    assert_no_steps(&shown);
}

#[test]
fn a_sweep_shows_no_steps() {
    let project = Project::example("bar-cooling-sweep.fea");
    let (status, _, shown) = on_a_terminal(project.command(&["--sweep", "cooling"]));
    assert!(status.success(), "{shown}");
    assert_no_steps(&shown);
}

#[test]
fn a_study_with_several_analyses_shows_no_steps() {
    let project = Project::example("modal-response-spectrum.fea");
    let (status, _, shown) = on_a_terminal(project.command(&[]));
    assert!(status.success(), "{shown}");
    assert_no_steps(&shown);
}

#[test]
fn ctrl_c_ends_the_step_lines_with_its_own_message() {
    let project = Project::example("cantilever-static.fea");
    let path = project.0.path().join("study.fea");
    let study = fs::read_to_string(&path).unwrap();
    // A mesh and solve far longer than this test waits.
    assert!(study.contains("target_size = 0.15 m"));
    fs::write(
        &path,
        study.replace("target_size = 0.15 m", "target_size = 0.008 m"),
    )
    .unwrap();
    let (status, _, shown) = on_a_terminal_until(project.command(&[]), Some("Meshing"));
    assert!(!status.success(), "{shown}");
    let lines = shown.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[..3],
        [
            "Loading the geometry",
            "Meshing",
            "Cancelling. Press Ctrl-C again to stop now.",
        ],
        "{shown}"
    );
    assert_no_steps(&lines[3..].join("\n"));
    assert!(
        shown.contains("the run was cancelled; no result was saved"),
        "{shown}"
    );
}

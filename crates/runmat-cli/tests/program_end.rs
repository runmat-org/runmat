//! Python, a MEX file and a native library run in processes of their own. Those processes end when
//! the program that started them is gone, also while they are busy.
#![cfg(unix)]

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Runs `script`, whose code writes its process number to `running` and then stays busy, and kills
/// the RunMat process as a crash would.
fn ends_with_a_killed_program(folder: &Path, script: &str) {
    std::fs::write(folder.join("main.m"), script).unwrap();
    std::fs::write(
        folder.join("runmat.toml"),
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .unwrap();
    let mut run = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .arg(folder.join("main.m"))
        .current_dir(folder)
        .env("RUNMAT_CONFIG", folder.join("runmat.toml"))
        .env("RUNMAT_EXECUTION_STATE_DIR", folder.join("state"))
        .env("NO_GUI", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let started = Instant::now();
    let program = loop {
        let noted = std::fs::read_to_string(folder.join("running")).unwrap_or_default();
        if let Ok(process) = noted.trim().parse::<u32>() {
            break process;
        }
        assert!(run.try_wait().unwrap().is_none(), "the script ended early");
        assert!(started.elapsed() < Duration::from_secs(60), "never started");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_ne!(program, run.id(), "it runs in a process of its own");
    // Being busy does not end it.
    std::thread::sleep(Duration::from_secs(3));
    assert!(runmat_process_host::is_process_alive(program));
    run.kill().unwrap();
    run.wait().unwrap();
    let killed = Instant::now();
    while runmat_process_host::is_process_alive(program) {
        assert!(
            killed.elapsed() < Duration::from_secs(20),
            "still running after the program that started it"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

const BUSY: &str = "
    FILE *noted = fopen(\"running\", \"w\");
    fprintf(noted, \"%d\\n\", (int)getpid());
    fclose(noted);
    volatile unsigned long spin = 0;
    for (;;) spin++;
";

#[test]
fn python_ends_with_a_killed_program() {
    let request = runmat_python::PythonDiscoveryRequest::default();
    if runmat_python::discover_python(&request).is_err() {
        eprintln!("skipped: no CPython on this computer");
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(
        folder.path().join("busy.py"),
        "import os\nwith open('running', 'w') as noted:\n    noted.write(str(os.getpid()))\nwhile True:\n    pass\n",
    )
    .unwrap();
    ends_with_a_killed_program(
        folder.path(),
        "pyenv(\"ExecutionMode\", \"OutOfProcess\");\npyrunfile(\"busy.py\");\n",
    );
}

#[test]
fn a_mex_file_ends_with_a_killed_program() {
    let folder = tempfile::tempdir().unwrap();
    let source = folder.path().join("busy_mex.c");
    std::fs::write(
        &source,
        format!(
            "#include \"mex.h\"\n#include <stdio.h>\n#include <unistd.h>\nvoid mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {{\n    (void)nlhs; (void)plhs; (void)nrhs; (void)prhs;{BUSY}}}\n"
        ),
    )
    .unwrap();
    let built = runmat_mex::MexBuild::new(&source, folder.path())
        .compile()
        .unwrap();
    // Without its manifest a MEX file runs in a process of its own.
    std::fs::remove_file(&built.manifest).unwrap();
    ends_with_a_killed_program(folder.path(), "busy_mex();\n");
}

#[test]
fn a_native_library_ends_with_a_killed_program() {
    library_ends_with_a_killed_program("");
}

#[test]
fn a_native_library_whose_exit_handler_never_returns_ends_too() {
    library_ends_with_a_killed_program("    atexit(never_returns);\n");
}

fn library_ends_with_a_killed_program(first: &str) {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("skipped: no clang on this computer");
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let (source, header) = (folder.path().join("busy.c"), folder.path().join("busy.h"));
    std::fs::write(&header, "void busy_library(void);\n").unwrap();
    std::fs::write(
        &source,
        format!("#include <stdio.h>\n#include <stdlib.h>\n#include <unistd.h>\nstatic void never_returns(void) {{ for (;;) sleep(1); }}\nvoid (*const kept)(void) = never_returns;\nvoid busy_library(void) {{\n{first}{BUSY}}}\n"),
    )
    .unwrap();
    let library = folder.path().join(if cfg!(target_os = "macos") {
        "libbusy.dylib"
    } else {
        "libbusy.so"
    });
    let built = Command::new("clang")
        .args(["-shared", "-fPIC"])
        .arg(&source)
        .arg("-o")
        .arg(&library)
        .status()
        .unwrap();
    assert!(built.success());
    ends_with_a_killed_program(
        folder.path(),
        &format!(
            "loadlibrary('{}', '{}', 'alias', 'busy');\ncalllib('busy', 'busy_library');\n",
            library.display(),
            header.display()
        ),
    );
}

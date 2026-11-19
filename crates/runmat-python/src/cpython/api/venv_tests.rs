use super::CpythonApi;
use crate::{
    discover_python, PythonCall, PythonDiscoveryRequest, PythonInstallation, PythonSession,
    PythonSessionConfig, PythonValue,
};
use runmat_process_host::private_bytes::PrivateByteLease;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CHILD_ROOT: &str = "RUNMAT_TEST_PYTHON_VENV_ROOT";
const CHILD_MODE: &str = "RUNMAT_TEST_PYTHON_VENV_MODE";

#[test]
fn selected_venv_keeps_launcher_and_process_identity() {
    if let Some(root) = std::env::var_os(CHILD_ROOT) {
        let root = PathBuf::from(root);
        let mode = std::env::var(CHILD_MODE).expect("test child mode");
        check_child(&root, &mode);
        return;
    }

    let base = discover_python(&PythonDiscoveryRequest::default()).expect("a loadable CPython");
    let root = PrivateByteLease::new_private("runmat-python-venv-").expect("private fixture");
    let first = root.path().join("first");
    let second = root.path().join("second");
    require_success(
        Command::new(&base.executable)
            .args(["-I", "-m", "venv", "--without-pip", "--symlinks"])
            .arg(&first)
            .arg(&second)
            .output()
            .expect("create sibling venvs"),
    );
    let first_marker = write_marker(&first, "first");
    let second_marker = write_marker(&second, "second");
    assert_ne!(first_marker, second_marker);

    let qualified = module_path!()
        .split_once("::")
        .expect("crate module path")
        .1;
    let test = format!("{qualified}::selected_venv_keeps_launcher_and_process_identity");
    for mode in ["owned", "preinitialized", "conflicting-environment"] {
        let mut child = Command::new(std::env::current_exe().expect("test executable"));
        child
            .args(["--exact", &test, "--nocapture"])
            .env(CHILD_ROOT, root.path())
            .env(CHILD_MODE, mode)
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONPLATLIBDIR")
            .env_remove("PYTHONUSERBASE")
            .env_remove("PYTHONEXECUTABLE")
            .env_remove("__PYVENV_LAUNCHER__");
        if mode == "conflicting-environment" {
            child.env("PYTHONPATH", &second);
        }
        let stdout = require_success(child.output().expect("run fresh libtest process"));
        assert!(
            String::from_utf8_lossy(&stdout).contains("1 passed"),
            "expected the selected fixture to run: {}",
            String::from_utf8_lossy(&stdout)
        );
    }
}

fn launcher(venv: &Path) -> PathBuf {
    venv.join("bin/python")
}

fn write_marker(venv: &Path, marker: &str) -> PathBuf {
    let executable = launcher(venv);
    assert!(std::fs::symlink_metadata(&executable)
        .expect("venv launcher")
        .file_type()
        .is_symlink());
    let output = require_success(
        Command::new(&executable)
            .args([
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ])
            .output()
            .expect("probe venv purelib"),
    );
    let purelib = PathBuf::from(std::str::from_utf8(&output).unwrap().trim_end());
    assert!(purelib.starts_with(venv), "purelib belongs to the venv");
    let marker_file = purelib.join("runmat_test_venv_marker.py");
    std::fs::write(&marker_file, format!("marker = {marker:?}\n")).expect("venv marker module");
    marker_file
}

fn check_child(root: &Path, mode: &str) {
    let discover = |name: &str| {
        let prefix = root.join(name);
        let executable = launcher(&prefix);
        let installation = discover_python(&PythonDiscoveryRequest {
            executable: Some(executable.clone()),
            ..PythonDiscoveryRequest::default()
        })
        .expect("discover a selected venv");
        assert_eq!(installation.executable, executable);
        assert_eq!(installation.prefix, prefix);
        assert_ne!(installation.prefix, installation.home);
        installation
    };
    let first = discover("first");
    let second = discover("second");
    assert_eq!(first.library, second.library);
    assert_eq!(first.home, second.home);

    let start = |installation: &PythonInstallation| {
        PythonSession::start(PythonSessionConfig {
            installation: installation.clone(),
            module_paths: Vec::new(),
        })
    };
    if mode == "preinitialized" {
        let mut foreign = CpythonApi::load(&first.library).expect("load the foreign interpreter");
        // This child owns the fixture process. Initialize CPython without
        // registering it in the RunMat process owner.
        unsafe {
            assert_eq!((foreign.py_is_initialized)(), 0);
            foreign.program_name = foreign.decode_path(&first.executable).unwrap();
            (foreign.py_set_program_name)(foreign.program_name);
            (foreign.py_initialize_ex)(0);
            assert_ne!((foreign.py_is_initialized)(), 0);
            foreign.initialized = true;
            let _ = (foreign.py_eval_save_thread)();
        }
        let error = start(&first).err().expect("unknown owner must be refused");
        assert!(error.message.contains("no verified RunMat owner"));
        return;
    }
    if mode == "conflicting-environment" {
        let error = start(&first)
            .err()
            .expect("conflicting path must be refused");
        assert!(error.message.contains("conflicts with PYTHONPATH"));
        let api = CpythonApi::load(&first.library).unwrap();
        assert_eq!(unsafe { (api.py_is_initialized)() }, 0);
        assert!(super::CAPSULE_GET_POINTER.get().is_none());
        return;
    }
    assert_eq!(mode, "owned");
    let original = start(&first).expect("start selected venv");
    let repeat = start(&first).expect("reuse verified selected venv");
    let error = start(&second)
        .err()
        .expect("same-library venv switch must fail");
    assert!(error.message.contains("already owns CPython"));
    assert!(error.message.contains("OutOfProcess"));
    for session in [original, repeat] {
        let values = session
            .invoke(PythonCall::ExecutePersistent {
                code: "import sys\nimport runmat_test_venv_marker as module\nlauncher = sys.executable\nprefix = sys.prefix\nbase = sys.base_prefix\nmarker = module.marker\norigin = module.__file__".into(),
                inputs: vec![],
                outputs: ["launcher", "prefix", "base", "marker", "origin"]
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
            })
            .expect("selected venv exposes its own package without a module path override");
        let [PythonValue::String(observed_launcher), PythonValue::String(prefix), PythonValue::String(base), PythonValue::String(marker), PythonValue::String(origin)] =
            values.as_slice()
        else {
            panic!("expected five selected venv observations: {values:?}");
        };
        assert_eq!(Path::new(observed_launcher), first.executable);
        assert_eq!(Path::new(prefix), first.prefix);
        assert_eq!(std::fs::canonicalize(base).unwrap(), first.home);
        assert_eq!(marker, "first");
        assert!(Path::new(origin).starts_with(&first.prefix));
    }
}

fn require_success(output: Output) -> Vec<u8> {
    assert!(
        output.status.success(),
        "process failed: {}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

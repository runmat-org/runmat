//! What a solver process sees of the environment of the process that starts it.
use super::*;

const PARENT: &str = "RUNMAT_TEST_CLUSTER_PARENT";

/// The names a solver process receives from this process, which stands for its parent.
async fn names_of_a_solver_process() -> BTreeSet<String> {
    let directory = tempfile::tempdir().expect("directory for the names");
    let listing = directory.path().join("names");
    // The process ends without an answer; only its environment counts here.
    let (_temporary, driver) = shell_driver(&format!("env > '{}'", listing.display()));
    run_process(
        &driver,
        WorkerLaunchRequest::Direct(Box::new(request())),
        &TaskCompletion::new(),
    )
    .await
    .expect_err("a shell can't answer a solver request");
    std::fs::read_to_string(&listing)
        .expect("the solver process lists its environment")
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(name, _)| name.to_owned())
        .collect()
}

#[tokio::test]
async fn parent_process_for_the_environment_tests() {
    let Ok(place) = std::env::var(PARENT) else {
        return;
    };
    let names = names_of_a_solver_process().await;
    assert!(
        names.contains(crate::NATIVE_OBJECT_STORE_ROOT_ENV),
        "the variables set for the process arrive: {names:?}"
    );
    assert!(names.contains("OPENBLAS_THREAD_TIMEOUT"), "{names:?}");
    let on_a_cluster = place == "cluster";
    for name in [
        PARENT,
        "RUNMAT_EXECUTION_DRIVER_LEASE_ID",
        "RUNMAT_EXECUTION_DRIVER_CREDENTIAL",
        "RUNMAT_EXECUTION_WORKER_RELAY_TICKET",
        "RUNMAT_EXECUTION_RUN_KEY_ENVELOPE",
        "RUNMAT_EXECUTION_A_LATER_VARIABLE",
    ] {
        assert_eq!(names.contains(name), !on_a_cluster, "{place}: {name}");
    }
}

/// Runs the test above in a process of its own, because the environment belongs to a process.
fn check_in_a_parent_process(place: &str) {
    let mut command = std::process::Command::new(std::env::current_exe().expect("test program"));
    command
        .args([
            "--exact",
            "driver::process::tests::launcher::environment::parent_process_for_the_environment_tests",
            "--nocapture",
        ])
        .env(PARENT, place)
        .env("OPENBLAS_THREAD_TIMEOUT", "20")
        .env("RUNMAT_EXECUTION_DRIVER_LEASE_ID", "value")
        .env("RUNMAT_EXECUTION_DRIVER_CREDENTIAL", "value")
        .env("RUNMAT_EXECUTION_WORKER_RELAY_TICKET", "value")
        .env("RUNMAT_EXECUTION_RUN_KEY_ENVELOPE", "value")
        .env("RUNMAT_EXECUTION_A_LATER_VARIABLE", "value")
        .env_remove("RUNMAT_EXECUTION_ALLOCATION_ID");
    if place == "cluster" {
        command.env("RUNMAT_EXECUTION_ALLOCATION_ID", "allocation");
    }
    let output = command.output().expect("parent process");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("1 passed"),
        "{text}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn a_solver_process_of_a_cluster_run_receives_only_the_variables_it_uses() {
    check_in_a_parent_process("cluster");
}

#[test]
fn a_solver_process_on_the_users_computer_keeps_the_users_environment() {
    check_in_a_parent_process("computer");
}

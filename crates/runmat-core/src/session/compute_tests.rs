use super::*;
use runmat_runtime::context::RuntimeServicePorts;

/// Services a computation-only session may hold: its own state, its files and where it computes.
const KEPT: &[&str] = &[
    "deny_ambient_local",
    "selected_local",
    "call",
    "base_workspace",
    "workspace",
    "object",
    "error",
    "local_tasks",
    "source_evaluation",
    "source_analyzer",
    "callable_artifacts",
    "timing",
    "acceleration",
    "placement",
    "host_effect_resources",
    "blocking_cpu",
    "preferences",
    "user_path",
];

/// The names of the services `ports` holds, as its debug text lists them.
fn held(ports: &RuntimeServicePorts) -> Vec<String> {
    format!("{ports:?}")
        .split(['{', ',', '}'])
        .filter_map(|field| field.trim().strip_suffix(": true"))
        .map(str::to_owned)
        .collect()
}

#[test]
fn a_computation_only_session_keeps_no_service_that_reaches_outside() {
    let person = RunMatSession::with_options(false, false).unwrap();
    let ports = person.runtime_context.service_ports().clone();
    let outside: Vec<_> = held(&ports)
        .into_iter()
        .filter(|name| !KEPT.contains(&name.as_str()))
        .collect();
    assert!(
        !outside.is_empty(),
        "an ordinary session has none: {ports:?}"
    );

    let session = RunMatSession::for_computation(ComputationFiles::none()).unwrap();
    // Also when a host installs its services later.
    let later = session.runtime_context.clone().with_service_ports(ports);
    for context in [&session.runtime_context, &later] {
        let left: Vec<_> = held(context.service_ports())
            .into_iter()
            .filter(|name| !KEPT.contains(&name.as_str()))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }
}

#[test]
fn a_fork_of_a_computation_only_session_only_computes() {
    let person = RunMatSession::with_options(false, false).unwrap();
    let ports = person.runtime_context.service_ports().clone();
    let session = RunMatSession::for_computation(ComputationFiles::none()).unwrap();
    let context = &session.runtime_context;
    for fork in [
        context.fork_parallel_lab(ports).unwrap(),
        context.fork_selected_script_worker().unwrap(),
    ] {
        assert!(fork.is_computation_only());
        assert!(fork.admit_interpreted_builtin("system").is_err());
        assert!(fork.admit_interpreted_builtin("sin").is_ok());
    }
    assert!(!person.runtime_context.is_computation_only());
}

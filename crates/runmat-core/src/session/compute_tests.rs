use super::*;
use runmat_runtime::context::RuntimeServicePorts;
use std::future::Future;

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

/// Two values one thread calculates in turns, as a browser worker does.
#[test]
fn each_of_two_overlapping_values_keeps_its_own_precision() {
    let value = |digits: u32| {
        let text =
            format!("function v = value()\ndigits({digits});\npause(0.05);\nv = digits;\nend\n");
        let sources = vec![("/value.m".to_owned(), text)];
        let call = DesignCall::new(sources, "value".to_owned(), Vec::new());
        Box::pin(async move { compute_numbers(ComputationFiles::none(), &call, |_| {}).await })
    };
    let mut values = [value(20), value(40)];
    let mut answers = [None, None];
    let mut waited = [false, false];
    let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
    while answers.iter().any(Option::is_none) {
        for (at, value) in values.iter_mut().enumerate() {
            if answers[at].is_none() {
                match value.as_mut().poll(&mut cx) {
                    std::task::Poll::Ready(answer) => answers[at] = Some(answer.unwrap()),
                    std::task::Poll::Pending => waited[at] = true,
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(waited, [true, true], "the values overlap");
    assert_eq!(answers, [Some(vec![20.0]), Some(vec![40.0])]);
}

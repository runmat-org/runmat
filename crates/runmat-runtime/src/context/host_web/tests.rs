use super::*;
use crate::context::{
    HostInteraction, RuntimeHostService, RuntimeServiceFuture, RuntimeServicePorts,
};
use futures::executor::block_on;
use std::{cell::Cell, rc::Rc};

#[test]
fn external_web_target_excludes_local_and_unsupported_schemes() {
    for (input, expected) in [
        ("HTTPS://example.test/a%20b", "https://example.test/a%20b"),
        ("mailto:local@example.test", "mailto:local@example.test"),
    ] {
        let target = ExternalWebTarget::parse(input).unwrap();
        assert_eq!(target.as_str(), expected);
        assert_eq!(serde_json::to_value(target).unwrap(), expected);
    }
    for input in [
        "notes.html",
        "file:///workspace/notes.html",
        "text://<h1>Hi</h1>",
        "unknown:external",
        " https://example.test/",
        "ht\ntps://example.test/",
    ] {
        let Err(error) = ExternalWebTarget::parse(input) else {
            panic!("expected external address rejection: {input}");
        };
        assert_eq!(
            error.identifier(),
            Some("RunMat:web:InvalidExternalAddress")
        );
    }
}

struct Host {
    calls: Cell<usize>,
    response: ExternalWebLaunch,
}

impl RuntimeHostService for Host {
    fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
    fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    fn interact(
        &self,
        _: HostInteraction,
    ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>> {
        panic!("launch must not use console interaction")
    }
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        assert_eq!(target.as_str(), "https://example.test/");
        self.calls.set(self.calls.get() + 1);
        let response = self.response;
        Box::pin(async move { Ok(response) })
    }
}

struct LocalLauncher(Cell<usize>, CancellationToken);

impl RuntimeExternalWebService for LocalLauncher {
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        assert_eq!(target.as_str(), "https://example.test/");
        assert!(cancellation.same_generation(&self.1));
        self.0.set(self.0.get() + 1);
        Box::pin(async { Ok(ExternalWebLaunch::NoBrowser) })
    }
}

#[test]
fn external_web_port_applies_only_to_its_local_session() {
    use runmat_execution::identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId};

    let target = || ExternalWebTarget::parse("https://example.test").unwrap();
    let host = Rc::new(Host {
        calls: Cell::new(0),
        response: ExternalWebLaunch::Opened,
    });
    let original = runmat_execution::cancellation::CancellationSource::new();
    let launcher = Rc::new(LocalLauncher(Cell::new(0), original.token()));
    let ports = RuntimeServicePorts::default().with_external_web(launcher.clone());
    let context = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        original.token(),
    )
    .with_service_ports(ports.clone().with_host(host.clone()));
    drop(context.launch_external_web(target()));
    assert_eq!(launcher.0.get(), 0);
    assert_eq!(
        block_on(context.launch_external_web(target())).unwrap(),
        ExternalWebLaunch::NoBrowser
    );
    assert_eq!(launcher.0.get(), 1);
    assert_eq!(host.calls.get(), 0);

    let script = context.fork_selected_script_worker().unwrap();
    let lab = context.fork_parallel_lab(ports).unwrap();
    for worker in [script, lab] {
        assert_eq!(
            block_on(worker.launch_external_web(target()))
                .unwrap_err()
                .identifier(),
            Some("RunMat:host:ExternalWebUnavailable")
        );
    }
    {
        let _assignment = context.enter_execution_assignment(Some(
            runmat_execution::ProgramExecutionAssignment {
                scope_id: ExecutionScopeId::derive(&[b"web-scope"]),
                pool_id: PoolId::derive(&[b"web-pool"]),
                task_id: TaskId::derive(&[b"web-task"]),
                attempt_id: AttemptId::derive(&[b"web-attempt"]),
                worker_id: WorkerId::derive(&[b"web-worker"]),
                backend: runmat_execution::PoolBackend::LocalProcesses,
                resources: Default::default(),
            },
        ));
        // The dedicated port must not take over the installed host's route.
        assert_eq!(
            block_on(context.launch_external_web(target())).unwrap(),
            ExternalWebLaunch::Opened
        );
    }
    assert_eq!(host.calls.get(), 1);

    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let cancelled = context.with_cancellation_token(cancellation.token());
    let request = cancelled.launch_external_web(target());
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(crate::runtime_error::error_has_control_cancellation_origin(
        &block_on(request).unwrap_err()
    ));
    assert_eq!(launcher.0.get(), 1);
    assert_eq!(host.calls.get(), 1);
}

#[test]
fn external_web_uses_the_selected_host_and_observed_status() {
    let context = || RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let target = || ExternalWebTarget::parse("https://example.test").unwrap();
    let ambient_host = Rc::new(Host {
        calls: Cell::new(0),
        response: ExternalWebLaunch::Opened,
    });
    let ambient_context = context()
        .with_service_ports(RuntimeServicePorts::default().with_host(ambient_host.clone()));
    let _ambient = ambient_context.enter();
    assert_eq!(
        block_on(context().launch_external_web(target()))
            .unwrap_err()
            .identifier(),
        Some("RunMat:host:ExternalWebUnavailable")
    );
    for (response, code) in [
        (ExternalWebLaunch::Opened, 0),
        (ExternalWebLaunch::NoBrowser, 1),
        (ExternalWebLaunch::LaunchFailed, 2),
    ] {
        let host = Rc::new(Host {
            calls: Cell::new(0),
            response,
        });
        let selected =
            context().with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
        drop(selected.launch_external_web(target()));
        assert_eq!(host.calls.get(), 0);
        assert_eq!(
            block_on(selected.launch_external_web(target()))
                .unwrap()
                .status_code(),
            code,
        );
        assert_eq!(host.calls.get(), 1);
    }
    for (result, expected) in [
        ("opened", ExternalWebLaunch::Opened),
        ("no_browser", ExternalWebLaunch::NoBrowser),
        ("launch_failed", ExternalWebLaunch::LaunchFailed),
    ] {
        let reply = serde_json::from_value::<ExternalWebLaunch>(result.into()).unwrap();
        assert_eq!(reply, expected);
    }
    assert!(serde_json::from_value::<ExternalWebLaunch>(0.into()).is_err());
    assert_eq!(ambient_host.calls.get(), 0);
}

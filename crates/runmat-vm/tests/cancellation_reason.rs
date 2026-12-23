//! A stopped execution names why it stopped. A time limit, an app shutdown and a resource limit
//! each report their own cause; only a person's Stop reports "cancelled by user".
#[path = "support/mod.rs"]
mod support;

use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use runmat_runtime::builtin::RuntimeBuiltinBinding;
use runmat_runtime::context::{RuntimeBuiltinService, RuntimeContext, RuntimeServicePorts};
use std::future::Future;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

/// `sin` never finishes, standing in for a long solver call such as a dense mesh.
struct PendingBuiltin;

impl RuntimeBuiltinService for PendingBuiltin {
    fn bindings_by_name(&self, name: &str) -> Vec<RuntimeBuiltinBinding> {
        if name != "sin" {
            return vec![];
        }
        let entry = runmat_builtins::builtin_catalog_primary_entry_by_name(name).unwrap();
        vec![RuntimeBuiltinBinding::new(
            runmat_builtins::BuiltinBindingIdentity {
                builtin: entry.identity,
                variant: "default",
            },
            |_| {
                runmat_runtime::builtin::admitted_builtin_future(None, "fixture", async {
                    futures::future::pending().await
                })
            },
        )]
    }
}

struct NoWake;
impl Wake for NoWake {
    fn wake(self: Arc<Self>) {}
}

/// Stop a run suspended inside a call for `reason` and return the error it reports.
fn stop_suspended_call(reason: CancellationReason) -> runmat_runtime::RuntimeError {
    runmat_vm::reset_thread_state_for_tests();
    let bytecode = support::compile_source("x = sin(1);").unwrap();
    let source = CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(runmat_runtime::execution::RuntimeExecutionService::new()),
        source.token(),
    )
    .with_service_ports(RuntimeServicePorts::default().with_builtin(Rc::new(PendingBuiltin)));
    let mut execution = Box::pin(runmat_vm::interpret_workspace(
        &bytecode,
        runmat_vm::InterpreterVars::from_owned(vec![]),
        None,
        runtime,
        None,
        None,
    ));
    let waker = Waker::from(Arc::new(NoWake));
    let mut cx = Context::from_waker(&waker);
    assert!(execution
        .as_mut()
        .poll(&mut cx)
        .map(|execution| execution.outcome)
        .is_pending());
    source.cancel(reason);
    let Poll::Ready(Err(error)) = execution
        .as_mut()
        .poll(&mut cx)
        .map(|execution| execution.outcome)
    else {
        panic!("cancellation must end the suspended call");
    };
    drop(execution);
    runmat_vm::reset_thread_state_for_tests();
    error
}

#[test]
fn a_stopped_call_reports_why_it_stopped() {
    runmat_gc::gc_test_context(|| {
        let cases = [
            (
                CancellationReason::User,
                "RunMat:ExecutionCancelled",
                "Execution cancelled by user",
            ),
            (
                CancellationReason::Deadline,
                "RunMat:ExecutionDeadline",
                "Execution stopped: its time limit elapsed",
            ),
            (
                CancellationReason::Shutdown,
                "RunMat:ExecutionCancelled",
                "Execution stopped: the runtime shut down or restarted",
            ),
            (
                CancellationReason::Quota,
                "RunMat:ExecutionCancelled",
                "Execution stopped: a resource limit was reached",
            ),
        ];
        for (reason, identifier, message) in cases {
            let error = stop_suspended_call(reason);
            assert_eq!(error.identifier(), Some(identifier), "{reason:?}");
            assert_eq!(error.message(), message, "{reason:?}");
        }
    });
}

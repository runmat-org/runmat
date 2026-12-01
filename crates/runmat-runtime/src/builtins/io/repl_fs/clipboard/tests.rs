use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use crate::context::{
    HostInteraction, RuntimeHostService, RuntimeServiceFuture, RuntimeServicePorts,
};
use std::cell::RefCell;

struct Managed(crate::context::host_effect::ManagedHostEffectLedger);
impl crate::context::RuntimeParallelService for Managed {
    fn supports(&self, _: crate::context::ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
        let state = self.0.snapshot();
        crate::context::RuntimeParallelResources {
            memory_available_bytes: Some(state.free_bytes()),
            epoch: state.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(
        &self,
    ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

struct Host {
    request: RefCell<Option<Rc<ClipboardRequest>>>,
    response: RefCell<Option<RuntimeServiceFuture<Result<ClipboardResponse, RuntimeError>>>>,
}
impl Host {
    fn reply(response: Result<ClipboardResponse, RuntimeError>) -> Rc<Self> {
        Rc::new(Self {
            request: RefCell::new(None),
            response: RefCell::new(Some(Box::pin(async move { response }))),
        })
    }
}
impl RuntimeHostService for Host {
    fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
    fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    fn interact(
        &self,
        _: HostInteraction,
    ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>> {
        panic!("clipboard must not use console input");
    }
    fn request_clipboard(
        &self,
        request: Rc<ClipboardRequest>,
    ) -> RuntimeServiceFuture<Result<ClipboardResponse, RuntimeError>> {
        self.request.replace(Some(request));
        self.response.borrow_mut().take().expect("one fake request")
    }
}
fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
}
fn selected(host: Rc<Host>) -> RuntimeContext {
    runtime().with_service_ports(RuntimeServicePorts::default().with_host(host))
}
fn call(context: RuntimeContext, args: Vec<Value>, outputs: usize) -> BuiltinResult<Value> {
    futures::executor::block_on(clipboard_builtin(
        Some(context),
        Some(outputs),
        builtin_arguments(args),
    ))
}

#[test]
fn clipboard_text_actions_use_only_selected_host_and_preserve_permission_failures() {
    let ambient = Host::reply(Ok(ClipboardResponse::Written));
    let ambient_context = selected(ambient.clone());
    let _ambient = ambient_context.enter();
    assert_eq!(
        call(runtime(), vec![Value::from("paste")], 1)
            .unwrap_err()
            .identifier(),
        Some("RunMat:host:ClipboardUnavailable")
    );
    assert!(ambient.request.borrow().is_none());
    let copying = Host::reply(Ok(ClipboardResponse::Written));
    call(
        selected(copying.clone()),
        vec![
            Value::from("copy"),
            Value::CharArray(CharArray::new_row("fake\n🧪")),
        ],
        0,
    )
    .unwrap();
    assert_eq!(
        copying.request.borrow().as_deref(),
        Some(&ClipboardRequest::WriteText {
            text: "fake\n🧪".into()
        })
    );
    for text in [Some("fake\n🧪".to_string()), Some(String::new()), None] {
        let reading = Host::reply(Ok(ClipboardResponse::Text { text: text.clone() }));
        let value = call(selected(reading.clone()), vec![Value::from("paste")], 1).unwrap();
        let Value::CharArray(value) = value else {
            panic!("paste must return characters")
        };
        let expected = text.unwrap_or_default();
        assert_eq!(value.data().len(), expected.encode_utf16().count());
        assert!(value
            .data()
            .iter()
            .map(|unit| unit.raw())
            .eq(expected.encode_utf16()));
        assert_eq!(
            reading.request.borrow().as_deref(),
            Some(&ClipboardRequest::ReadText)
        );
    }
    let failure = crate::build_runtime_error("selected host denied permission")
        .with_identifier("Host:ClipboardPermissionDenied")
        .build();
    let denied = Host::reply(Err(failure));
    assert_eq!(
        call(selected(denied), vec![Value::from("paste")], 1)
            .unwrap_err()
            .identifier(),
        Some("Host:ClipboardPermissionDenied")
    );
    let wrong = Host::reply(Ok(ClipboardResponse::Written));
    assert_eq!(
        call(selected(wrong), vec![Value::from("paste")], 1)
            .unwrap_err()
            .identifier(),
        Some("RunMat:clipboard:InvalidHostResponse")
    );
}

#[test]
fn clipboard_rejects_unimplemented_forms_and_invalid_text_before_host_effects() {
    for (args, outputs, identifier) in [
        (
            vec![Value::from("pastespecial")],
            1,
            "RunMat:clipboard:ImportToolUnavailable",
        ),
        (
            vec![Value::from("copy"), Value::from("fake")],
            1,
            "RunMat:clipboard:InvalidArgument",
        ),
        (
            vec![Value::from("paste")],
            2,
            "RunMat:clipboard:InvalidArgument",
        ),
        (
            vec![
                Value::from("copy"),
                Value::CharArray(CharArray::from_code_units(vec![0xd800.into()], 1, 1).unwrap()),
            ],
            0,
            "RunMat:clipboard:InvalidArgument",
        ),
    ] {
        let host = Host::reply(Ok(ClipboardResponse::Written));
        assert_eq!(
            call(selected(host.clone()), args, outputs)
                .unwrap_err()
                .identifier(),
            Some(identifier)
        );
        assert!(host.request.borrow().is_none());
    }
    let host = Host::reply(Ok(ClipboardResponse::Written));
    let finite = runtime().with_service_ports(
        RuntimeServicePorts::default()
            .with_host(host.clone())
            .with_parallel(Rc::new(Managed(
                crate::context::host_effect::ManagedHostEffectLedger::new(1 << 20),
            ))),
    );
    assert_eq!(
        call(finite, vec![Value::from("copy"), Value::from("fake")], 0)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert!(host.request.borrow().is_none());
}

#[test]
fn clipboard_cancellation_retires_pending_read_without_console_or_ambient_fallback() {
    use futures::FutureExt;
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let (reply, response) = futures::channel::oneshot::channel::<ClipboardResponse>();
    let host = Rc::new(Host {
        request: RefCell::new(None),
        response: RefCell::new(Some(Box::pin(async move {
            Ok(response.await.expect("fake reply"))
        }))),
    });
    let context = selected(host.clone()).with_cancellation_token(cancellation.token());
    let mut pending = Box::pin(clipboard_builtin(
        Some(context),
        Some(1),
        builtin_arguments(vec![Value::from("paste")]),
    ));
    for _ in 0..32 {
        assert!(pending.as_mut().now_or_never().is_none());
        if host.request.borrow().is_some() {
            break;
        }
    }
    assert!(host.request.borrow().is_some());
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(futures::executor::block_on(pending).is_err());
    assert!(reply
        .send(ClipboardResponse::Text {
            text: Some("late fake text".into())
        })
        .is_err());
    let unstarted = Host::reply(Ok(ClipboardResponse::Written));
    let cancelled = selected(unstarted.clone()).with_cancellation_token(cancellation.token());
    assert!(call(
        cancelled,
        vec![Value::from("copy"), Value::from("never issued")],
        0
    )
    .is_err());
    assert!(unstarted.request.borrow().is_none());
}

/// clipboard.html: numeric and logical data are copied as mat2str text.
#[test]
fn clipboard_copies_numeric_data_as_mat2str_text() {
    use runmat_value::{LogicalArray, Tensor};
    for (data, expected) in [
        (
            Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).unwrap()),
            "[1 2;3 4]",
        ),
        (Value::Num(std::f64::consts::PI), "3.14159265358979"),
        (
            Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap()),
            "[true false]",
        ),
        (Value::Complex(1.0, -2.0), "1-2i"),
    ] {
        let host = Host::reply(Ok(ClipboardResponse::Written));
        call(selected(host.clone()), vec![Value::from("copy"), data], 0).unwrap();
        assert_eq!(
            host.request.borrow().as_deref(),
            Some(&ClipboardRequest::WriteText {
                text: expected.into()
            })
        );
    }
    let host = Host::reply(Ok(ClipboardResponse::Written));
    let cell = Value::Cell(runmat_value::CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap());
    assert_eq!(
        call(selected(host.clone()), vec![Value::from("copy"), cell], 0)
            .unwrap_err()
            .identifier(),
        Some("RunMat:clipboard:InvalidArgument")
    );
    assert!(host.request.borrow().is_none());
}

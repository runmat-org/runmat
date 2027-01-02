use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use crate::context::{
    HostInteraction, RuntimeHostService, RuntimeServiceFuture, RuntimeServicePorts,
};
use futures::{executor::block_on, FutureExt};
use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
use runmat_types::{
    CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
};
use runmat_value::{CellArray, CharArray, StringArray};
use std::cell::RefCell;

struct Host {
    request: RefCell<Option<Rc<ListDialogRequest>>>,
    response: RefCell<Option<RuntimeServiceFuture<BuiltinResult<ListDialogResponse>>>>,
}

impl RuntimeHostService for Host {
    fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
    fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    fn interact(
        &self,
        _: HostInteraction,
    ) -> RuntimeServiceFuture<BuiltinResult<crate::interaction::InteractionResponse>> {
        panic!("a list request must not fall back to console input")
    }
    fn select_list(
        &self,
        request: Rc<ListDialogRequest>,
    ) -> RuntimeServiceFuture<BuiltinResult<ListDialogResponse>> {
        assert!(self.request.replace(Some(request)).is_none());
        self.response.borrow_mut().take().expect("one request")
    }
}

fn session(
    response: RuntimeServiceFuture<BuiltinResult<ListDialogResponse>>,
) -> (RuntimeContext, Rc<Host>) {
    let host = Rc::new(Host {
        request: RefCell::new(None),
        response: RefCell::new(Some(response)),
    });
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
    (runtime, host)
}
fn ready(response: ListDialogResponse) -> (RuntimeContext, Rc<Host>) {
    session(Box::pin(async move { Ok(response) }))
}
fn text(s: &str) -> Value {
    Value::CharArray(CharArray::new_row(s))
}
fn row(numbers: &[f64]) -> Value {
    Value::Tensor(Tensor::new_2d(numbers.to_vec(), 1, numbers.len()).unwrap())
}
fn basic() -> Vec<Value> {
    vec![text("ListString"), text("A\nB\nC")]
}

#[test]
fn all_options_preserve_labels_pixel_size_and_one_based_selection() {
    let labels =
        Value::Cell(CellArray::new(vec![text("A"), text("B\r\nC"), text("D")], 1, 3).unwrap());
    let prompt = Value::StringArray(
        StringArray::new(vec!["Step 1".into(), "Pick rows".into()], vec![2, 1]).unwrap(),
    );
    let args = vec![
        text("Name"),
        text("Samples"),
        text("PromptString"),
        prompt,
        text("ListSize"),
        row(&[200., 420.]),
        text("ListString"),
        labels,
        text("OKString"),
        text("Keep"),
        text("InitialValue"),
        row(&[3., 1.]),
        text("CancelString"),
        text("Skip"),
        text("selectionmode"),
        text("Multiple"),
    ];
    let (runtime, host) = ready(ListDialogResponse::Selected {
        indices: vec![3, 1],
    });
    let result = block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
        &runtime, NAME, &args, 2,
    ))
    .unwrap();
    let request = host.request.borrow();
    let request = request.as_deref().unwrap();
    assert_eq!(request.title, "Samples");
    assert_eq!(request.items, ["A", "B", "C", "D"]);
    assert_eq!(request.prompt, ["Step 1", "Pick rows"]);
    assert_eq!(request.list_size, [200, 420]);
    assert_eq!(request.initial, [0, 2]);
    assert!(request.multiple);
    assert_eq!(request.ok_label, "Keep");
    assert_eq!(request.cancel_label, "Skip");
    assert_eq!(
        result.value().iter().cloned().collect::<Vec<_>>(),
        [row(&[2., 4.]), Value::Bool(true)]
    );
}

#[test]
fn single_selection_and_cancel_take_different_paths() {
    let mut args = basic();
    args.extend([
        text("SelectionMode"),
        text("single"),
        text("InitialValue"),
        Value::Num(2.),
    ]);
    let (runtime, host) = ready(ListDialogResponse::Selected { indices: vec![2] });
    let result = block_on(listdlg_builtin(Some(runtime), builtin_arguments(args))).unwrap();
    assert_eq!(result, Value::Num(3.));
    let request = host.request.borrow();
    let request = request.as_deref().unwrap();
    assert_eq!(request.initial, [1]);
    assert!(!request.multiple);
    assert_eq!(request.list_size, [160, 300]);
    assert!(request.title.is_empty() && request.prompt.is_empty());
    assert_eq!(request.ok_label, "OK");
    assert_eq!(request.cancel_label, "Cancel");
    let (runtime, host) = ready(ListDialogResponse::Dismissed);
    let result = block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
        &runtime,
        NAME,
        &basic(),
        2,
    ))
    .unwrap();
    let values = result.value().iter().cloned().collect::<Vec<_>>();
    assert_eq!(
        values,
        [Value::Tensor(Tensor::zeros2(0, 0)), Value::Bool(false)]
    );
    assert_eq!(host.request.borrow().as_deref().unwrap().initial, [0]);
}

#[test]
fn rejects_malformed_or_inconsistent_host_indices() {
    let mut request = parse(&builtin_arguments(basic())).unwrap();
    for (multiple, indices) in [
        (false, vec![]),
        (false, vec![0, 1]),
        (true, vec![2, 2]),
        (true, vec![3]),
        (true, vec![usize::MAX]),
    ] {
        request.multiple = multiple;
        let error = answer(&request, ListDialogResponse::Selected { indices }).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:listdlg:InvalidHostResponse")
        );
    }
    for wire in [
        r#"{"kind":"selected","indices":[-1]}"#,
        r#"{"kind":"dismissed","indices":[]}"#,
        r#"{"kind":"selected"}"#,
    ] {
        assert!(serde_json::from_str::<ListDialogResponse>(wire).is_err());
    }
    for response in [
        ListDialogResponse::Selected {
            indices: vec![0, 1],
        },
        ListDialogResponse::Dismissed,
    ] {
        let wire = serde_json::to_string(&response).unwrap();
        assert_eq!(
            serde_json::from_str::<ListDialogResponse>(&wire).unwrap(),
            response
        );
    }
}

#[test]
fn absent_presenter_fails_without_reaching_ambient_host() {
    let (ambient, host) = ready(ListDialogResponse::Dismissed);
    let _guard = ambient.enter();
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let error = block_on(listdlg_builtin(Some(runtime), builtin_arguments(basic()))).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:host:ListDialogUnavailable")
    );
    assert!(host.request.borrow().is_none());
}

#[test]
fn cancellation_retires_pending_dialog() {
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};
    let cancel = CancellationSource::new();
    let (sender, receiver) = futures::channel::oneshot::channel();
    let (runtime, host) = session(Box::pin(async move { Ok(receiver.await.unwrap()) }));
    let runtime = runtime.with_cancellation_token(cancel.token());
    let mut call = Box::pin(listdlg_builtin(Some(runtime), builtin_arguments(basic())));
    for _ in 0..32 {
        assert!(call.as_mut().now_or_never().is_none());
        if host.request.borrow().is_some() {
            break;
        }
    }
    assert!(host.request.borrow().is_some());
    cancel.cancel(CancellationReason::User);
    assert!(block_on(call).is_err());
    assert!(sender.send(ListDialogResponse::Dismissed).is_err());
}

fn literal(value: &Value) -> LiteralValue {
    match value {
        Value::CharArray(_) => dialog_text(value, "test", invalid)
            .map(LiteralValue::Character)
            .unwrap_or(LiteralValue::Unknown),
        Value::Num(n) => LiteralValue::Number(*n),
        Value::Tensor(t) => LiteralValue::Vector(
            t.materialize_f64()
                .into_iter()
                .map(LiteralValue::Number)
                .collect(),
        ),
        _ => LiteralValue::Unknown,
    }
}

#[test]
fn checker_and_runtime_agree_before_presenting_the_dialog() {
    let entry = builtin_catalog_entry_by_name(NAME).unwrap();
    let mut cases = vec![
        (basic(), true),
        (vec![], false),
        (vec![text("Name"), text("Demo")], false),
        (vec![text("ListString")], false),
        (vec![Value::Num(5.), text("Demo")], false),
        (vec![text("ListString"), Value::Num(5.)], false),
    ];
    for (name, value, valid) in [
        ("PromptString", text("Pick"), true),
        ("Name", text("Title"), true),
        ("SelectionMode", text("single"), true),
        ("SelectionMode", text("any"), false),
        ("ListString", text("again"), false),
        ("Other", text("A"), false),
        ("ListSize", row(&[3., 7.]), true),
        ("ListSize", row(&[1., 2., 3.]), false),
        ("ListSize", row(&[0., 2.]), false),
        ("ListSize", row(&[f64::INFINITY, 4.]), false),
        ("InitialValue", row(&[1., 3.]), true),
        ("InitialValue", Value::Num(4.), false),
        ("InitialValue", Value::Num(1.5), false),
        ("InitialValue", Value::Bool(true), false),
        ("OKString", Value::Num(1.), false),
        ("CancelString", Value::Num(1.), false),
    ] {
        let mut args = basic();
        args.extend([text(name), value]);
        cases.push((args, valid));
    }
    let mut single = basic();
    single.extend([
        text("InitialValue"),
        row(&[1., 2.]),
        text("SelectionMode"),
        text("single"),
    ]);
    cases.push((single, false));
    let mut with_mode = basic();
    with_mode.extend([text("SelectionMode"), text("single")]);
    for args in [basic(), with_mode] {
        for key in (0..args.len()).step_by(2) {
            for (rows, cols) in [(0, 0), (0, 1), (1, 0)] {
                let mut bad = args.clone();
                bad[key] =
                    Value::CharArray(CharArray::from_unicode_scalars(vec![], rows, cols).unwrap());
                cases.push((bad, false));
            }
        }
    }
    for (args, valid) in cases {
        for n in 0..=3 {
            let expected = valid && n <= 2;
            let request = CallRequest {
                arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                literals: LiteralContext::new(args.iter().map(literal).collect()),
                outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
            };
            let inferred = infer_catalog_call(entry, &request);
            let (runtime, host) = ready(ListDialogResponse::Selected { indices: vec![1] });
            let result = block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, NAME, &args, n,
            ));
            assert_eq!(
                inferred.diagnostics.is_empty(),
                expected,
                "{args:?} {n} {:?}",
                inferred.diagnostics
            );
            assert_eq!(
                result.is_ok(),
                expected,
                "{args:?} {n} {:?}",
                result.as_ref().err()
            );
            assert_eq!(host.request.borrow().is_some(), expected, "{args:?} {n}");
            if let Ok(sequence) = result {
                assert_eq!(sequence.value().len(), n);
                assert_eq!(inferred.outputs.len(), n);
                for (value, fact) in sequence.value().iter().zip(&inferred.outputs) {
                    let actual = crate::value_fact::value_fact(value);
                    assert_eq!(actual.kind, fact.kind);
                    if fact.shape.element_count().is_some() {
                        assert!(fact.shape.is_proven_equivalent(&actual.shape));
                    }
                }
            }
        }
    }
}

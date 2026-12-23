use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use crate::context::{
    HostInteraction, RuntimeHostService, RuntimeServiceFuture, RuntimeServicePorts,
};
use std::cell::RefCell;

#[test]
fn questdlg_parses_defaults_custom_buttons_and_interpreter() {
    let controls = |args| parse(&builtin_arguments(args)).unwrap();
    let simple = controls(vec![Value::from("Proceed?")]);
    assert_eq!(simple.title, " ");
    assert_eq!(simple.buttons, ["Yes", "No", "Cancel"]);
    assert_eq!(simple.default_button, Some(0));
    let opts = Value::Struct(runmat_value::StructValue::from_fields_unbounded([
        ("Default".into(), Value::from("Keep")),
        ("Interpreter".into(), Value::from("tex")),
        ("Unused".into(), Value::Num(42.)),
    ]));
    let styled = controls(vec![
        Value::from(r"Keep \alpha?"),
        Value::from("Results"),
        Value::from("Keep"),
        Value::from("Discard"),
        opts,
    ]);
    assert_eq!(styled.lines, [r"Keep \alpha?"]);
    assert_eq!(styled.default_button, Some(0));
    assert_eq!(styled.interpreter, QuestionDialogInterpreter::Tex);
    let unmatched = controls(
        ["Proceed?", "Confirm", "Start", "Later", "Stop", "None"]
            .into_iter()
            .map(Value::from)
            .collect(),
    );
    assert_eq!(unmatched.buttons, ["Start", "Later", "Stop"]);
    assert_eq!(unmatched.default_button, None);
}

fn options(default: &str, interpreter: &str) -> Value {
    Value::Struct(runmat_value::StructValue::from_fields_unbounded([
        ("Default".into(), Value::from(default)),
        ("Interpreter".into(), Value::from(interpreter)),
    ]))
}

/// Every R2026a call form: question only, title, default button, two
/// or three custom buttons with a default, and the options struct after
/// the title or the buttons.
#[test]
fn questdlg_accepts_every_documented_call_form() {
    let request = |args: Vec<Value>| parse(&builtin_arguments(args));
    let yes_no_cancel = ["Yes", "No", "Cancel"];
    let form = request(vec![Value::from("Proceed?"), Value::from("Run")]).unwrap();
    assert_eq!(form.title, "Run");
    assert_eq!(form.buttons, yes_no_cancel);
    assert_eq!(form.default_button, Some(0));
    let form = request(vec![
        Value::from("Proceed?"),
        Value::from("Run"),
        Value::from("Cancel"),
    ])
    .unwrap();
    assert_eq!(form.default_button, Some(2));
    let form = request(vec![
        Value::from("Proceed?"),
        Value::from("Run"),
        options("No", "none"),
    ])
    .unwrap();
    assert_eq!(form.buttons, yes_no_cancel);
    assert_eq!(form.default_button, Some(1));
    assert_eq!(form.interpreter, QuestionDialogInterpreter::Plain);
    let form = request(vec![
        Value::from("Proceed?"),
        Value::from("Run"),
        Value::from("Start"),
        Value::String("Stop".into()),
        Value::String("Stop".into()),
    ])
    .unwrap();
    assert_eq!(form.buttons, ["Start", "Stop"]);
    assert_eq!(form.default_button, Some(1));
    let form = request(vec![
        Value::from("Proceed?"),
        Value::from("Run"),
        Value::from("Start"),
        Value::from("Stop"),
        options("Start", "tex"),
    ])
    .unwrap();
    assert_eq!(
        (form.default_button, form.interpreter),
        (Some(0), QuestionDialogInterpreter::Tex)
    );
    // A string array or cell question gives one line per element.
    let lines =
        runmat_value::StringArray::new(vec!["First line".into(), "Second line".into()], vec![2, 1])
            .unwrap();
    let form = request(vec![Value::StringArray(lines)]).unwrap();
    assert_eq!(form.lines, ["First line", "Second line"]);
    // A default that names no button leaves Enter without an answer.
    let form = request(vec![
        Value::from("Proceed?"),
        Value::from("Run"),
        Value::from("Maybe"),
    ])
    .unwrap();
    assert_eq!(form.default_button, None);
    // No syntax takes one custom button, and both option fields are required.
    for args in [
        vec![
            Value::from("Q"),
            Value::from("T"),
            Value::from("A"),
            Value::from("A"),
        ],
        vec![
            Value::from("Q"),
            Value::from("T"),
            Value::Struct(runmat_value::StructValue::from_fields_unbounded([(
                "Default".into(),
                Value::from("Yes"),
            )])),
        ],
        vec![Value::from("Q"), Value::from("T"), options("Yes", "latex")],
        vec![],
    ] {
        assert_eq!(
            request(args).unwrap_err().identifier(),
            Some("RunMat:questdlg:InvalidArgument")
        );
    }
}

fn answer_with(
    args: Vec<Value>,
    response: QuestionDialogResponse,
) -> (Rc<QuestionDialogRequest>, Value) {
    let host = Rc::new(QuestionHost {
        request: RefCell::new(None),
        response: RefCell::new(Some(Box::pin(async move { Ok(response) }))),
    });
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
    let answer =
        futures::executor::block_on(questdlg_builtin(Some(runtime), builtin_arguments(args)))
            .unwrap();
    let request = host.request.borrow().clone().unwrap();
    (request, answer)
}

/// The R2026a examples "Encode User's Choice as an Integer in Question
/// Dialog Box" and "Format Question in Dialog Box Using TeX".
#[test]
fn questdlg_runs_the_documented_examples_on_the_selected_host() {
    let (request, answer) = answer_with(
        vec![
            Value::from("Would you like a dessert?"),
            Value::from("Dessert Menu"),
            Value::from("Ice cream"),
            Value::from("Cake"),
            Value::from("No thank you"),
            Value::from("No thank you"),
        ],
        QuestionDialogResponse::Button { index: 1 },
    );
    assert_eq!(request.title, "Dessert Menu");
    assert_eq!(request.buttons, ["Ice cream", "Cake", "No thank you"]);
    assert_eq!(request.default_button, Some(2));
    assert_eq!(answer, Value::CharArray(CharArray::new_row("Cake")));

    let (request, answer) = answer_with(
        vec![
            Value::from(r"Is \Sigma(\alpha - \beta) < 0?"),
            Value::from("Boundary Condition"),
            Value::from("Yes"),
            Value::from("No"),
            Value::from("Don't know"),
            options("Don't know", "tex"),
        ],
        QuestionDialogResponse::Dismissed,
    );
    assert_eq!(request.interpreter, QuestionDialogInterpreter::Tex);
    assert_eq!(request.default_button, Some(2));
    assert_eq!(request.lines, [r"Is \Sigma(\alpha - \beta) < 0?"]);
    let Value::CharArray(empty) = answer else {
        panic!("expected char");
    };
    assert_eq!((empty.rows, empty.cols), (0, 0));
}

struct QuestionHost {
    request: RefCell<Option<Rc<QuestionDialogRequest>>>,
    response: RefCell<Option<RuntimeServiceFuture<Result<QuestionDialogResponse, RuntimeError>>>>,
}

impl RuntimeHostService for QuestionHost {
    fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
    fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    fn interact(
        &self,
        _: HostInteraction,
    ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>> {
        panic!("question must not reach the console input service")
    }
    fn ask_question(
        &self,
        request: Rc<QuestionDialogRequest>,
    ) -> RuntimeServiceFuture<Result<QuestionDialogResponse, RuntimeError>> {
        self.request.replace(Some(request));
        self.response.borrow_mut().take().expect("one request")
    }
}

#[test]
fn questdlg_uses_only_selected_host_and_maps_its_button_or_dismissal() {
    let arguments = || builtin_arguments(vec![Value::from("Proceed?")]);
    let base = || RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let result = futures::executor::block_on(questdlg_builtin(Some(base()), arguments()));
    assert_eq!(
        result.unwrap_err().identifier(),
        Some("RunMat:host:QuestionDialogUnavailable")
    );
    for (response, expected) in [
        (
            QuestionDialogResponse::Button { index: 2 },
            Ok(CharArray::new_row("Cancel")),
        ),
        (
            QuestionDialogResponse::Dismissed,
            Ok(CharArray::from_unicode_scalars(Vec::new(), 0, 0).unwrap()),
        ),
        (
            QuestionDialogResponse::Button { index: 3 },
            Err("RunMat:questdlg:InvalidHostResponse"),
        ),
    ] {
        let host = Rc::new(QuestionHost {
            request: RefCell::new(None),
            response: RefCell::new(Some(Box::pin(async move { Ok(response) }))),
        });
        let runtime =
            base().with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
        let answer = futures::executor::block_on(questdlg_builtin(Some(runtime), arguments()));
        assert_eq!(host.request.borrow().as_ref().unwrap().lines, ["Proceed?"]);
        match expected {
            Ok(text) => assert_eq!(answer.unwrap(), Value::CharArray(text)),
            Err(identifier) => assert_eq!(answer.unwrap_err().identifier(), Some(identifier)),
        }
    }
}

#[test]
fn questdlg_cancellation_drops_the_pending_host_response() {
    use futures::FutureExt;
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};

    let cancellation = CancellationSource::new();
    let (reply, response) = futures::channel::oneshot::channel::<QuestionDialogResponse>();
    let host = Rc::new(QuestionHost {
        request: RefCell::new(None),
        response: RefCell::new(Some(Box::pin(
            async move { Ok(response.await.expect("reply")) },
        ))),
    });
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        cancellation.token(),
    )
    .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
    let mut call = Box::pin(questdlg_builtin(
        Some(runtime),
        builtin_arguments(vec![Value::from("Proceed?")]),
    ));
    for _ in 0..32 {
        assert!(call.as_mut().now_or_never().is_none());
        if host.request.borrow().is_some() {
            break;
        }
    }
    assert!(host.request.borrow().is_some());
    cancellation.cancel(CancellationReason::User);
    assert!(futures::executor::block_on(call).is_err());
    assert!(reply
        .send(QuestionDialogResponse::Button { index: 0 })
        .is_err());
}

use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use runmat_value::Tensor;

#[test]
fn inputdlg_field_geometry_preserves_matlab_column_order() {
    let sizes = |data, rows, cols, count| {
        field_sizes(
            Some(&Value::Tensor(Tensor::new_2d(data, rows, cols).unwrap())),
            count,
        )
    };
    assert_eq!(sizes(vec![2.], 1, 1, 2).unwrap(), [(2, None); 2]);
    assert_eq!(sizes(vec![1., 12.], 1, 2, 2).unwrap(), [(1, Some(12)); 2]);
    assert_eq!(
        sizes(vec![1., 2.], 2, 1, 2).unwrap(),
        [(1, None), (2, None)]
    );
    assert_eq!(
        sizes(vec![1., 2., 3.], 1, 3, 3).unwrap(),
        [(1, None), (2, None), (3, None)]
    );
    assert_eq!(
        sizes(vec![1., 2., 12., 8.], 2, 2, 2).unwrap(),
        [(1, Some(12)), (2, Some(8))]
    );
    assert!(sizes(vec![1.25], 1, 1, 2).is_err());
}

#[test]
fn inputdlg_distinguishes_submit_return_and_dismissal() {
    let chr = |text: &str| Value::CharArray(CharArray::new_row(text));
    let cells = |texts: &[&str], rows, cols| {
        Value::Cell(
            CellArray::new(texts.iter().map(|text| chr(text)).collect(), rows, cols).unwrap(),
        )
    };
    let request = parse(&builtin_arguments(vec![
        cells(&["Name", "Code"], 1, 2),
        chr(""),
        Value::Num(1.),
        cells(&["α", "42"], 1, 2),
        Value::Struct(runmat_value::StructValue::from_fields_unbounded([
            ("Resize".into(), chr("on")),
            ("WindowStyle".into(), chr("normal")),
            ("Interpreter".into(), chr("tex")),
        ])),
    ]))
    .unwrap();
    assert!(request.resize);
    assert_eq!(request.window_style, InputDialogWindowStyle::Normal);
    assert_eq!(request.interpreter, QuestionDialogInterpreter::Tex);
    assert_eq!(
        answer(&request, InputDialogResponse::Default).unwrap(),
        cells(&["α", "42"], 2, 1)
    );
    assert_eq!(
        answer(&request, InputDialogResponse::Dismissed).unwrap(),
        cells(&[], 0, 0)
    );
    assert_eq!(
        answer(
            &request,
            InputDialogResponse::Submitted {
                values: vec!["β".into(), "12".into()]
            }
        )
        .unwrap(),
        cells(&["β", "12"], 2, 1)
    );
    assert!(answer(&request, InputDialogResponse::Submitted { values: vec![] }).is_err());
    let no_defaults = parse(&builtin_arguments(vec![chr("Value:")])).unwrap();
    assert_eq!(
        answer(&no_defaults, InputDialogResponse::Default).unwrap(),
        cells(&[], 0, 0)
    );
    assert!(
        serde_json::from_str::<InputDialogResponse>(r#"{"kind":"default","values":[]}"#).is_err()
    );
}

use crate::context::{
    HostInteraction, RuntimeHostService, RuntimeServiceFuture, RuntimeServicePorts,
};
use std::cell::RefCell;

struct InputHost {
    request: RefCell<Option<Rc<InputDialogRequest>>>,
    response: RefCell<Option<InputDialogResponse>>,
}

impl RuntimeHostService for InputHost {
    fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
    fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    fn interact(
        &self,
        _: HostInteraction,
    ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>> {
        panic!("inputdlg must not reach the console input service")
    }
    fn request_input(
        &self,
        request: Rc<InputDialogRequest>,
    ) -> RuntimeServiceFuture<Result<InputDialogResponse, RuntimeError>> {
        self.request.replace(Some(request));
        let response = self.response.borrow_mut().take().expect("one request");
        Box::pin(async move { Ok(response) })
    }
}

/// Run one call against a host that answers `response`; return the
/// request the host saw and the call's result.
fn run(
    args: Vec<Value>,
    response: InputDialogResponse,
) -> (Rc<InputDialogRequest>, BuiltinResult<Value>) {
    let host = Rc::new(InputHost {
        request: RefCell::new(None),
        response: RefCell::new(Some(response)),
    });
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
    let result =
        futures::executor::block_on(inputdlg_builtin(Some(runtime), builtin_arguments(args)));
    let request = host.request.borrow().clone().expect("host saw the request");
    (request, result)
}

fn chr(text: &str) -> Value {
    Value::CharArray(CharArray::new_row(text))
}

fn cellrow(texts: &[&str]) -> Value {
    Value::Cell(
        CellArray::new(texts.iter().map(|text| chr(text)).collect(), 1, texts.len()).unwrap(),
    )
}

fn answers(value: Value) -> Vec<Value> {
    let Value::Cell(cell) = value else {
        panic!("inputdlg answers a cell array")
    };
    assert_eq!((cell.rows, cell.cols), (cell.data().len(), 1));
    (0..cell.data().len())
        .map(|i| cell.get_column_major(i).unwrap().clone())
        .collect()
}

fn submitted(values: &[&str]) -> InputDialogResponse {
    InputDialogResponse::Submitted {
        values: values.iter().map(|value| value.to_string()).collect(),
    }
}

/// The R2026a documentation examples, each through a selected host.
#[test]
fn inputdlg_documentation_examples_reach_the_host_and_answer_in_field_order() {
    // Default values for the input fields, one common [height width].
    let (request, result) = run(
        vec![
            cellrow(&["Enter matrix size:", "Enter colormap name:"]),
            chr("Input"),
            Value::Tensor(Tensor::new_2d(vec![1., 35.], 1, 2).unwrap()),
            cellrow(&["20", "hsv"]),
        ],
        submitted(&["30", "parula"]),
    );
    assert_eq!(request.title, "Input");
    assert!(request.defaults_provided);
    assert_eq!(request.window_style, InputDialogWindowStyle::Modal);
    assert!(!request.resize);
    let geometry: Vec<_> = request
        .fields
        .iter()
        .map(|f| {
            (
                f.prompt.as_str(),
                f.rows,
                f.columns,
                f.default_value.as_str(),
            )
        })
        .collect();
    assert_eq!(
        geometry,
        [
            ("Enter matrix size:", 1, Some(35), "20"),
            ("Enter colormap name:", 1, Some(35), "hsv")
        ]
    );
    assert_eq!(answers(result.unwrap()), [chr("30"), chr("parula")]);

    // Different-sized fields: one [height width] row per prompt.
    let (request, _) = run(
        vec![
            cellrow(&["Enter matrix size:", "Enter colormap name:"]),
            chr("Input"),
            Value::Tensor(Tensor::new_2d(vec![1., 1., 45., 20.], 2, 2).unwrap()),
        ],
        InputDialogResponse::Dismissed,
    );
    let sizes: Vec<_> = request.fields.iter().map(|f| (f.rows, f.columns)).collect();
    assert_eq!(sizes, [(1, Some(45)), (1, Some(20))]);
    // Omitted defaults start every field empty.
    assert!(request.fields.iter().all(|f| f.default_value.is_empty()));
    assert!(!request.defaults_provided);

    // One prompt as a character vector; convert the answer with str2num.
    let (request, result) = run(
        vec![chr("Enter spot number:"), chr("Spot"), Value::Num(1.)],
        submitted(&["42"]),
    );
    assert_eq!(request.fields.len(), 1);
    assert_eq!(answers(result.unwrap()), [chr("42")]);

    // Resizable, nonmodal dialog with TeX prompts.
    let options = Value::Struct(runmat_value::StructValue::from_fields_unbounded([
        ("Resize".into(), chr("on")),
        ("WindowStyle".into(), chr("normal")),
        ("Interpreter".into(), chr("tex")),
    ]));
    let (request, result) = run(
        vec![
            cellrow(&[r"Enter the value of \alpha", r"Enter the value of \beta"]),
            chr("Parameters"),
            Value::Tensor(Tensor::new_2d(vec![1., 40.], 1, 2).unwrap()),
            cellrow(&["0.5", "2"]),
            options,
        ],
        InputDialogResponse::Default,
    );
    assert!(request.resize);
    assert_eq!(request.window_style, InputDialogWindowStyle::Normal);
    assert_eq!(request.interpreter, QuestionDialogInterpreter::Tex);
    assert_eq!(answers(result.unwrap()), [chr("0.5"), chr("2")]);

    // 'on' as the fifth input only enables resizing.
    let (request, _) = run(
        vec![
            chr("Name:"),
            chr(""),
            Value::Num(1.),
            cellrow(&["x"]),
            chr("on"),
        ],
        InputDialogResponse::Dismissed,
    );
    assert!(request.resize);
    assert_eq!(request.window_style, InputDialogWindowStyle::Modal);
    assert_eq!(request.title, "");

    // String-array prompts and defaults.
    let strings = |texts: &[&str]| {
        Value::StringArray(
            runmat_value::StringArray::new(
                texts.iter().map(|text| text.to_string()).collect(),
                vec![1, texts.len()],
            )
            .unwrap(),
        )
    };
    let (request, result) = run(
        vec![
            strings(&["Width:", "Height:"]),
            Value::from("Size"),
            Value::Num(1.),
            strings(&["4", "3"]),
        ],
        submitted(&["5", "6"]),
    );
    assert_eq!(request.fields[1].prompt, "Height:");
    assert_eq!(request.fields[1].default_value, "3");
    assert_eq!(answers(result.unwrap()), [chr("5"), chr("6")]);
}

#[test]
fn inputdlg_multiline_field_answers_a_padded_character_matrix() {
    let (_, result) = run(
        vec![
            cellrow(&["Notes:", "Code:"]),
            chr("Entry"),
            Value::Tensor(Tensor::new_2d(vec![3., 1., 40., 10.], 2, 2).unwrap()),
        ],
        submitted(&["first\r\nsecond line\nx", "A1"]),
    );
    let values = answers(result.unwrap());
    let Value::CharArray(notes) = &values[0] else {
        panic!("character answer")
    };
    assert_eq!((notes.rows, notes.cols), (3, 11));
    let expected = CharArray::from_unicode_scalars(
        "first      second linex          ".chars().collect(),
        3,
        11,
    )
    .unwrap();
    assert_eq!(values[0], Value::CharArray(expected));
    assert_eq!(values[1], chr("A1"));
    // One line in a tall field is still a row.
    assert_eq!(field_answer("one", 3).unwrap(), chr("one"));
}

#[test]
fn inputdlg_cancel_answers_an_empty_cell_and_rejects_extra_outputs() {
    let (_, result) = run(vec![chr("Name:")], InputDialogResponse::Dismissed);
    let Value::Cell(cell) = result.unwrap() else {
        panic!("cell")
    };
    assert_eq!((cell.rows, cell.cols), (0, 0));
    let base = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let missing = futures::executor::block_on(inputdlg_builtin(
        Some(base),
        builtin_arguments(vec![chr("Name:")]),
    ));
    assert_eq!(
        missing.unwrap_err().identifier(),
        Some("RunMat:host:InputDialogUnavailable")
    );
    for bad in [
        vec![
            cellrow(&["A", "B"]),
            chr(""),
            Value::Num(1.),
            cellrow(&["x"]),
        ],
        vec![chr("A"), chr(""), Value::Num(0.)],
        vec![
            chr("A"),
            chr(""),
            Value::Num(1.),
            cellrow(&["x"]),
            chr("off"),
        ],
    ] {
        let base = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let error =
            futures::executor::block_on(inputdlg_builtin(Some(base), builtin_arguments(bad)))
                .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:inputdlg:InvalidArgument"));
    }
}

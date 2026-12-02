//! Translate MATLAB input-dialog forms into a selected session host request.

use super::{dialog_text, dialog_text_array};
use crate::call::BuiltinArguments;
use crate::context::{
    host_allocation::require_unbounded_workspace, input_unavailable, request_input,
    InputDialogField, InputDialogRequest, InputDialogResponse, InputDialogWindowStyle,
    QuestionDialogInterpreter, RuntimeContext,
};
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_value::{CellArray, CharArray, Value};
use std::rc::Rc;

const NAME: &str = "inputdlg";
const TRANSPORT: &str = "input-dialog host transport requires an unbounded workspace";

#[runmat_macros::runtime_builtin(
    name = "inputdlg",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::repl_fs::file_dialog::inputdlg"
)]
async fn inputdlg_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    if crate::output_count::current_output_count_in(runtime).is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output".into()));
    }
    let runtime = runtime.ok_or_else(input_unavailable)?;
    require_unbounded_workspace(Some(runtime), NAME, TRANSPORT)?;
    let request = Rc::new(parse(&args)?);
    let response = request_input(runtime, Rc::clone(&request)).await?;
    require_unbounded_workspace(Some(runtime), NAME, TRANSPORT)?;
    answer(&request, response)
}

fn answer(request: &InputDialogRequest, response: InputDialogResponse) -> BuiltinResult<Value> {
    let values: Vec<_> = match response {
        InputDialogResponse::Default if request.defaults_provided => request
            .fields
            .iter()
            .map(|field| Value::CharArray(CharArray::new_row(&field.default_value)))
            .collect(),
        InputDialogResponse::Default | InputDialogResponse::Dismissed => Vec::new(),
        InputDialogResponse::Submitted { values } => {
            if values.len() != request.fields.len() {
                return Err(error(
                    "host returned the wrong number of answers",
                    "RunMat:inputdlg:InvalidHostResponse",
                ));
            }
            if values
                .iter()
                .zip(&request.fields)
                .any(|(value, field)| field.rows == 1 && value.contains(['\n', '\r']))
            {
                return Err(error(
                    "host returned multiple lines for a single-line field",
                    "RunMat:inputdlg:InvalidHostResponse",
                ));
            }
            values
                .iter()
                .zip(&request.fields)
                .map(|(value, field)| field_answer(value, field.rows))
                .collect::<BuiltinResult<_>>()?
        }
    };
    let rows = values.len();
    CellArray::new(values, rows, usize::from(rows != 0))
        .map(Value::Cell)
        .map_err(invalid)
}

/// A one-line field answers a character row. A taller field answers a
/// character matrix with one row per entered line, padded with spaces, the
/// shape a multiline edit field's String has in MATLAB.
fn field_answer(text: &str, rows: u32) -> BuiltinResult<Value> {
    let lines: Vec<&str> = text
        .split('\n')
        .map(|line| line.trim_end_matches('\r'))
        .collect();
    if rows == 1 || lines.len() == 1 {
        return Ok(Value::CharArray(CharArray::new_row(lines[0])));
    }
    let width = lines
        .iter()
        .map(|line| line.encode_utf16().count())
        .max()
        .unwrap_or(0);
    let mut data = Vec::with_capacity(lines.len() * width);
    for line in &lines {
        data.extend(line.chars());
        data.extend(std::iter::repeat_n(
            ' ',
            width - line.encode_utf16().count(),
        ));
    }
    CharArray::from_unicode_scalars(data, lines.len(), width)
        .map(Value::CharArray)
        .map_err(invalid)
}

fn parse(args: &BuiltinArguments) -> BuiltinResult<InputDialogRequest> {
    if args.len() > 5 {
        return Err(invalid(
            "expected a prompt and at most four optional arguments".into(),
        ));
    }
    let prompts = match args.get(0) {
        Some(value) => dialog_text_array(value, "prompt", true, invalid)?,
        None => vec!["Input:".into()],
    };
    if prompts.is_empty() {
        return Err(invalid("prompt must contain at least one label".into()));
    }
    let title = args
        .get(1)
        .map(|value| dialog_text(value, "title", invalid))
        .transpose()?
        .unwrap_or_default();
    let sizes = field_sizes(args.get(2), prompts.len())?;
    let defaults_provided = args.get(3).is_some();
    let defaults = match args.get(3) {
        Some(value) => dialog_text_array(value, "default input", false, invalid)?,
        None => vec![String::new(); prompts.len()],
    };
    if defaults.len() != prompts.len() {
        return Err(invalid(
            "default input must have one element for each prompt".into(),
        ));
    }
    let (resize, window_style, interpreter) = options(args.get(4))?;
    let fields = prompts
        .into_iter()
        .zip(sizes)
        .zip(defaults)
        .map(
            |((prompt, (rows, columns)), default_value)| InputDialogField {
                prompt,
                rows,
                columns,
                default_value,
                masked: false,
            },
        )
        .collect();
    Ok(InputDialogRequest {
        title,
        fields,
        defaults_provided,
        resize,
        window_style,
        interpreter,
    })
}

type FieldSize = (u32, Option<u32>);

fn field_sizes(value: Option<&Value>, count: usize) -> BuiltinResult<Vec<FieldSize>> {
    let Some(value) = value else {
        return Ok(vec![(1, None); count]);
    };
    let dimension = |value: f64| {
        if (1.0..=f64::from(u32::MAX)).contains(&value) && value.fract() == 0.0 {
            Ok(value as u32)
        } else {
            Err(invalid(
                "field dimensions must be positive integers within the host range".into(),
            ))
        }
    };
    let tensor = match value {
        Value::Num(value) => return Ok(vec![(dimension(*value)?, None); count]),
        Value::Int(value) => return Ok(vec![(dimension(value.to_f64())?, None); count]),
        Value::Tensor(value)
            if crate::builtins::common::shape::effective_rank(value.shape()) <= 2 =>
        {
            value
        }
        _ => {
            return Err(invalid(
                "field size must be a real scalar, vector, or matrix".into(),
            ))
        }
    };
    let at = |index| {
        dimension(
            tensor
                .numeric_value_at(index)
                .ok_or_else(|| invalid("invalid field-size shape".into()))?
                .materialize_f64(),
        )
    };
    match (tensor.rows(), tensor.cols()) {
        (1, 1) => Ok(vec![(at(0)?, None); count]),
        (1, 2) => Ok(vec![(at(0)?, Some(at(1)?)); count]),
        (rows, 2) if rows == count => (0..count)
            .map(|i| Ok((at(i)?, Some(at(i + rows)?))))
            .collect(),
        (rows, cols) if (rows == 1 || cols == 1) && tensor.len() == count => {
            (0..count).map(|i| Ok((at(i)?, None))).collect()
        }
        _ => Err(invalid("field size must be a scalar, a height-and-width pair, or have one height or size pair per prompt".into())),
    }
}

fn options(
    value: Option<&Value>,
) -> BuiltinResult<(bool, InputDialogWindowStyle, QuestionDialogInterpreter)> {
    let mut resize = false;
    let mut style = InputDialogWindowStyle::Modal;
    let mut interpreter = QuestionDialogInterpreter::Plain;
    match value {
        None => {}
        Some(Value::Struct(options)) => {
            for (name, value) in options.fields.iter() {
                let text = dialog_text(value, name, invalid)?;
                match (name, text.as_str()) {
                    ("Resize", "on") => resize = true,
                    ("Resize", "off") => resize = false,
                    ("WindowStyle", "normal") => style = InputDialogWindowStyle::Normal,
                    ("WindowStyle", "modal") => style = InputDialogWindowStyle::Modal,
                    ("Interpreter", "tex") => interpreter = QuestionDialogInterpreter::Tex,
                    ("Interpreter", "none") => interpreter = QuestionDialogInterpreter::Plain,
                    _ => return Err(invalid(format!("invalid dialog option {name} = {text:?}"))),
                }
            }
        }
        Some(value) if dialog_text(value, "options", invalid)? == "on" => resize = true,
        Some(_) => {
            return Err(invalid(
                "options must be 'on' or a scalar options struct".into(),
            ))
        }
    }
    Ok((resize, style, interpreter))
}

fn invalid(message: String) -> RuntimeError {
    error(&message, "RunMat:inputdlg:InvalidArgument")
}

fn error(message: &str, identifier: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("inputdlg: {message}"))
        .with_builtin(NAME)
        .with_identifier(identifier)
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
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
            serde_json::from_str::<InputDialogResponse>(r#"{"kind":"default","values":[]}"#)
                .is_err()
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
        ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>>
        {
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
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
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
            let base =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
            let error =
                futures::executor::block_on(inputdlg_builtin(Some(base), builtin_arguments(bad)))
                    .unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:inputdlg:InvalidArgument"));
        }
    }
}

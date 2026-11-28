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
                .map(|value| Value::CharArray(CharArray::new_row(value)))
                .collect()
        }
    };
    let rows = values.len();
    CellArray::new(values, rows, usize::from(rows != 0))
        .map(Value::Cell)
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
        None => vec![" ".into(); prompts.len()],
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
}

//! Translate MATLAB question-dialog forms into a selected session host request.
use super::{dialog_text, dialog_text_array};
use crate::call::BuiltinArguments;
use crate::context::{
    ask_question, host_allocation::require_unbounded_workspace, question_unavailable,
    QuestionDialogInterpreter, QuestionDialogRequest, QuestionDialogResponse, RuntimeContext,
};
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_value::{CharArray, Value};
use std::rc::Rc;

const NAME: &str = "questdlg";

#[runmat_macros::runtime_builtin(
    name = "questdlg",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::repl_fs::file_dialog::questdlg"
)]
async fn questdlg_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    if crate::output_count::current_output_count_in(runtime).is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output".into()));
    }
    let runtime = runtime.ok_or_else(question_unavailable)?;
    require_unbounded_workspace(
        Some(runtime),
        NAME,
        "question-dialog host transport requires an unbounded workspace",
    )?;
    let request = Rc::new(parse(&args)?);
    let response = ask_question(runtime, Rc::clone(&request)).await?;
    let answer = match response {
        // Closing the dialog answers MATLAB's empty character vector '' (0x0).
        QuestionDialogResponse::Dismissed => {
            require_unbounded_workspace(
                Some(runtime),
                NAME,
                "question-dialog host transport requires an unbounded workspace",
            )?;
            return CharArray::from_unicode_scalars(Vec::new(), 0, 0)
                .map(Value::CharArray)
                .map_err(invalid);
        }
        QuestionDialogResponse::Button { index } => request
            .buttons
            .get(index)
            .map(String::as_str)
            .ok_or_else(|| {
                crate::build_runtime_error("questdlg: host returned a button outside this request")
                    .with_builtin(NAME)
                    .with_identifier("RunMat:questdlg:InvalidHostResponse")
                    .with_gpu_gather_retry(GpuGatherRetry::Never)
                    .build()
            })?,
    };
    require_unbounded_workspace(
        Some(runtime),
        NAME,
        "question-dialog host transport requires an unbounded workspace",
    )?;
    Ok(Value::CharArray(CharArray::new_row(answer)))
}

fn parse(args: &BuiltinArguments) -> BuiltinResult<QuestionDialogRequest> {
    let custom_button_count = match args.len() {
        1..=3 => 0,
        5 => 2,
        6 => 3,
        _ => return Err(invalid("expected a question, optional title, and optional two or three button labels followed by a default or options".into())),
    };
    let lines = dialog_text_array(&args[0], "question", true, invalid)?;
    let title = match args.get(1) {
        Some(value) => text(value, "title")?,
        None => " ".into(),
    };
    let buttons: Vec<String> = if custom_button_count == 0 {
        ["Yes", "No", "Cancel"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    } else {
        args.iter()
            .skip(2)
            .take(custom_button_count)
            .map(|value| text(value, "button label"))
            .collect::<BuiltinResult<_>>()?
    };
    let (default, interpreter) = match args.get(2 + custom_button_count) {
        None => ("Yes".into(), QuestionDialogInterpreter::Plain),
        Some(Value::Struct(options)) => {
            let field = |name| {
                options
                    .fields
                    .get(name)
                    .ok_or_else(|| invalid(format!("options require a {name} field")))
            };
            let default = text(field("Default")?, "default button")?;
            let interpreter = match text(field("Interpreter")?, "interpreter")?.as_str() {
                "none" => QuestionDialogInterpreter::Plain,
                "tex" => QuestionDialogInterpreter::Tex,
                _ => return Err(invalid("Interpreter must be 'none' or 'tex'".into())),
            };
            (default, interpreter)
        }
        Some(value) => (
            text(value, "default button")?,
            QuestionDialogInterpreter::Plain,
        ),
    };
    let default_button = buttons.iter().position(|button| button == &default);
    Ok(QuestionDialogRequest {
        lines,
        title,
        buttons,
        default_button,
        interpreter,
    })
}

fn text(value: &Value, role: &str) -> BuiltinResult<String> {
    dialog_text(value, role, invalid)
}

fn invalid(message: String) -> RuntimeError {
    crate::build_runtime_error(format!("questdlg: {message}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:questdlg:InvalidArgument")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
#[path = "questdlg_tests.rs"]
mod tests;

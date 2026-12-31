//! Present a list through the selected runtime host.
use super::{dialog_text, dialog_text_array};
use crate::call::BuiltinArguments;
use crate::context::{
    host_allocation::require_unbounded_workspace, list_unavailable, select_list, ListDialogRequest,
    ListDialogResponse, RuntimeContext,
};
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_builtins::{ListDialogForm, ListDialogOption::*};
use runmat_value::{Tensor, Value};
use std::rc::Rc;

const NAME: &str = "listdlg";
const TRANSPORT: &str = "list-dialog host transport requires an unbounded workspace";

#[runmat_macros::runtime_builtin(
    name = "listdlg",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::repl_fs::file_dialog::listdlg"
)]
async fn listdlg_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = crate::output_count::current_output_count_in(runtime.as_ref());
    if outputs.is_some_and(|count| count > ListDialogForm::output_limit()) {
        return Err(invalid("expected at most two outputs".into()));
    }
    let runtime = runtime.as_ref().ok_or_else(list_unavailable)?;
    require_unbounded_workspace(Some(runtime), NAME, TRANSPORT)?;
    let request = Rc::new(parse(&args)?);
    let response = select_list(runtime, Rc::clone(&request)).await?;
    require_unbounded_workspace(Some(runtime), NAME, TRANSPORT)?;
    let (rows, confirmed) = answer(&request, response)?;
    Ok(match outputs {
        Some(count) => {
            crate::output_count::output_list_with_padding(count, vec![rows, Value::Bool(confirmed)])
        }
        None => rows,
    })
}

fn error(message: &str, identifier: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("listdlg: {message}"))
        .with_builtin(NAME)
        .with_identifier(identifier)
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn invalid(message: String) -> RuntimeError {
    error(&message, "RunMat:listdlg:InvalidArgument")
}

fn invalid_response(message: &str) -> RuntimeError {
    error(message, "RunMat:listdlg:InvalidHostResponse")
}

fn controls(value: &Value, key: &str) -> BuiltinResult<Vec<u32>> {
    let number = |v| {
        ListDialogForm::positive_integer(v).ok_or_else(|| {
            invalid(format!(
                "{key} requires positive integers within the host range"
            ))
        })
    };
    match value {
        Value::Num(n) => Ok(vec![number(*n)?]),
        Value::Int(n) => Ok(vec![number(n.to_f64())?]),
        Value::Tensor(t)
            if crate::builtins::common::shape::effective_rank(t.shape()) <= 2
                && (t.rows() == 1 || t.cols() == 1 || (t.rows() == 0 && t.cols() == 0)) =>
        {
            (0..t.len())
                .map(|index| {
                    let n = t
                        .numeric_value_at(index)
                        .ok_or_else(|| invalid(format!("invalid {key} shape")))?;
                    number(n.materialize_f64())
                })
                .collect()
        }
        _ => Err(invalid(format!("{key} must be a real numeric vector"))),
    }
}

fn lines(value: &Value, key: &str) -> BuiltinResult<Vec<String>> {
    let mut result = Vec::new();
    for text in dialog_text_array(value, key, true, invalid)? {
        result.extend(
            text.split('\n')
                .map(|line| line.trim_end_matches('\r').to_owned()),
        );
    }
    Ok(result)
}

fn parse(args: &BuiltinArguments) -> BuiltinResult<ListDialogRequest> {
    let form = ListDialogForm::select(args.len(), |i| {
        let key = args.get(i).ok_or("missing option name")?;
        dialog_text(key, "option name", invalid)
            .map(Some)
            .map_err(|_| "option names must be text scalars")
    })
    .map_err(|(i, message)| invalid(format!("argument {}: {message}", i + 1)))?;
    let get = |option| form.value(option).and_then(|i| args.get(i));
    let text = |option, key: &str, default: &str| match get(option) {
        Some(value) => dialog_text(value, key, invalid),
        None => Ok(default.to_owned()),
    };
    let items = lines(
        get(ListString).ok_or_else(|| invalid("ListString is required".into()))?,
        "ListString",
    )?;
    if items.is_empty() {
        return Err(invalid("ListString must contain at least one item".into()));
    }
    let prompt = get(PromptString)
        .map(|v| lines(v, "PromptString"))
        .transpose()?
        .unwrap_or_default();
    let mode = text(SelectionMode, "SelectionMode", "multiple")?;
    let multiple = ListDialogForm::multiple(&mode)
        .ok_or_else(|| invalid("SelectionMode must be 'single' or 'multiple'".into()))?;
    let list_size = match get(ListSize) {
        Some(v) => controls(v, "ListSize")?
            .try_into()
            .map_err(|_| invalid("ListSize must specify width and height".into()))?,
        None => [160, 300],
    };
    let mut initial = match get(InitialValue) {
        Some(v) => controls(v, "InitialValue")?
            .into_iter()
            .map(|n| n as usize - 1)
            .collect::<Vec<_>>(),
        None => vec![0],
    };
    if !multiple && initial.len() != 1 {
        return Err(invalid("single selection requires one initial row".into()));
    }
    if initial.iter().any(|&i| i >= items.len()) {
        return Err(invalid(
            "InitialValue exceeds the number of list items".into(),
        ));
    }
    initial.sort_unstable();
    initial.dedup();
    Ok(ListDialogRequest {
        title: text(Name, "Name", "")?,
        prompt,
        items,
        multiple,
        initial,
        list_size,
        ok_label: text(OkString, "OKString", "OK")?,
        cancel_label: text(CancelString, "CancelString", "Cancel")?,
    })
}

fn answer(
    request: &ListDialogRequest,
    response: ListDialogResponse,
) -> BuiltinResult<(Value, bool)> {
    let ListDialogResponse::Selected { mut indices } = response else {
        return Ok((Value::Tensor(Tensor::zeros2(0, 0)), false));
    };
    if !request.multiple && indices.len() != 1 {
        return Err(invalid_response(
            "the host must return exactly one selected row",
        ));
    }
    if indices.len() > request.items.len() || indices.iter().any(|&i| i >= request.items.len()) {
        return Err(invalid_response("the host returned a row outside the list"));
    }
    indices.sort_unstable();
    if indices.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid_response("the host returned a row twice"));
    }
    let rows = match indices.as_slice() {
        [] => Value::Tensor(Tensor::zeros2(0, 0)),
        [index] => Value::Num((*index + 1) as f64),
        _ => {
            let count = indices.len();
            let data = indices.into_iter().map(|i| (i + 1) as f64).collect();
            Value::Tensor(Tensor::new_2d(data, 1, count).map_err(invalid)?)
        }
    };
    Ok((rows, true))
}

#[cfg(test)]
mod tests;

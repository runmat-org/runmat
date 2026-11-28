//! Text clipboard forms through the exact selected host.
use crate::context::{ClipboardRequest, ClipboardResponse, RuntimeContext};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{CharArray, Value};
use std::rc::Rc;

fn error(identifier: &str, message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("clipboard")
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
fn invalid(message: String) -> RuntimeError {
    error("RunMat:clipboard:InvalidArgument", message)
}

#[runmat_macros::runtime_builtin(
    name = "clipboard",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::io::repl_fs::file_dialog::clipboard"
)]
async fn clipboard_builtin(
    runtime: Option<RuntimeContext>,
    outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime
        .as_ref()
        .ok_or_else(crate::context::clipboard_unavailable)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "clipboard",
        "clipboard host transport and text projection require an unrestricted workspace",
    )?;
    if args.is_empty() || args.len() > 2 {
        return Err(invalid(
            "clipboard expects an action and optional copy data".into(),
        ));
    }
    let action = text(&args[0])?;
    let request = match action.as_str() {
        "copy" if args.len() == 2 => {
            if outputs.is_some_and(|n| n > 0) { return Err(invalid("clipboard('copy',data) returns no outputs".into())); }
            ClipboardRequest::WriteText { text: copy_text(&args[1]).await? }
        }
        "paste" if args.len() == 1 => {
            if outputs.is_some_and(|n| n > 1) { return Err(invalid("clipboard('paste') returns one character vector".into())); }
            ClipboardRequest::ReadText
        }
        "pastespecial" if args.len() == 1 => return Err(error("RunMat:clipboard:ImportToolUnavailable",
            "clipboard('pastespecial') requires a selected interactive Import Tool and typed imported-result transport")),
        _ => return Err(invalid("clipboard expects 'copy' with data, 'paste', or 'pastespecial'".into())),
    };
    let writing = matches!(&request, ClipboardRequest::WriteText { .. });
    let response = crate::context::request_clipboard(runtime, Rc::new(request)).await?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "clipboard",
        "clipboard result projection requires an unrestricted workspace",
    )?;
    match response {
        ClipboardResponse::Written if writing => {
            crate::aggregate::structure::operations::empty_numeric_in_context(Some(runtime))
        }
        ClipboardResponse::Text { text } if !writing => {
            let text = text.as_deref().unwrap_or("");
            Ok(Value::CharArray(if text.is_empty() {
                CharArray::from_code_units(Vec::new(), 0, 0).expect("empty character matrix")
            } else {
                CharArray::new_row(text)
            }))
        }
        _ => Err(error(
            "RunMat:clipboard:InvalidHostResponse",
            "clipboard host response differs from the issued action",
        )),
    }
}

/// clipboard.html: data is a numeric array, character vector or string
/// scalar. Numeric and logical arrays are copied as their `mat2str` text
/// (`[1 2;3 4]`), the conversion the page refers readers to.
async fn copy_text(value: &Value) -> BuiltinResult<String> {
    let numeric = matches!(
        value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Bool(_)
            | Value::Complex(..)
            | Value::Tensor(_)
            | Value::ComplexTensor(_)
            | Value::LogicalArray(_)
            | Value::GpuTensor(_)
    );
    if !numeric {
        return text(value);
    }
    let value = crate::gather_if_needed_async(value).await?;
    crate::builtins::strings::core::compat::mat2str_value(&value, None, false)
        .map_err(|cause| invalid(format!("clipboard: {}", cause.message)))
}

fn text(value: &Value) -> BuiltinResult<String> {
    if let Value::CharArray(chars) = value {
        chars.validate_layout().map_err(invalid)?;
        if crate::builtins::common::shape::effective_rank(&chars.shape) <= 2
            && (chars.rows == 1 || chars.cols == 1 || chars.data().is_empty())
        {
            return crate::builtins::io::utf16::decode_utf16_with_error(chars.data(), || {
                invalid("clipboard text contains malformed UTF-16".into())
            });
        }
    }
    super::scalar_text(value, "clipboard text", invalid)
}

#[cfg(test)]
#[path = "clipboard/tests.rs"]
mod tests;

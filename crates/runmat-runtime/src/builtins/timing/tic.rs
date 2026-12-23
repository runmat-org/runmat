//! Session-owned stopwatch start and opaque token creation.

use runmat_builtins::{
    BuiltinErrorDescriptor, TIC_ERROR_CONTEXT_UNAVAILABLE, TIC_ERROR_TOKEN_EXHAUSTED,
};
use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, Value};

use crate::context::RuntimeContext;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

fn tic_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin("tic");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "tic",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::timing::tic"
)]
pub async fn tic_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| tic_error(&TIC_ERROR_CONTEXT_UNAVAILABLE))?;
    let now = runtime.service_ports().timing()?.monotonic_elapsed();
    // A missing count is treated as observed for direct API callers and
    // nested `toc(tic)` expressions without an enclosing output scope. A
    // statement `tic` / `tic;` requests nothing: it starts the timer and
    // returns no value, so ans is unchanged.
    let statement = requested_outputs.is_none() && crate::output_count::no_outputs_requested();
    let publish = requested_outputs != Some(0) && !statement;
    let token = runtime.state().timing.borrow_mut().start(now, publish);
    if statement {
        return Ok(Value::output_list(Vec::new()));
    }
    match token {
        Some(token) => Ok(Value::Int(IntValue::U64(token.raw()))),
        None if !publish => Ok(Value::Int(IntValue::U64(0))),
        None => Err(tic_error(&TIC_ERROR_TOKEN_EXHAUSTED)),
    }
}

#[cfg(test)]
mod tests;

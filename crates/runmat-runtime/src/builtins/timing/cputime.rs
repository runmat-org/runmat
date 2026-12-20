//! Process CPU accounting through the invocation's timing capability.

use runmat_builtins::{
    BuiltinErrorDescriptor, CPUTIME_ERROR_TOO_MANY_INPUTS, CPUTIME_ERROR_UNAVAILABLE,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

fn cputime_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin("cputime");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "cputime",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::timing::cputime"
)]
fn cputime_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if !args.is_empty() {
        return Err(cputime_error(&CPUTIME_ERROR_TOO_MANY_INPUTS));
    }
    let seconds = runtime
        .as_ref()
        .map(|runtime| runtime.service_ports().timing())
        .transpose()?
        .and_then(|timing| timing.process_cpu_seconds())
        .ok_or_else(|| cputime_error(&CPUTIME_ERROR_UNAVAILABLE))?;
    Ok(Value::Num(seconds))
}

#[cfg(test)]
mod tests;

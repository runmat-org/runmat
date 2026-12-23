//! Clear-console control event.

use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::{console, runtime_descriptor_error, BuiltinResult};

const BUILTIN_NAME: &str = "clc";

#[runtime_builtin(
    name = "clc",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::clc"
)]
async fn clc_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if !args.is_empty() {
        return Err(argument_count_error());
    }
    console::record_clear_screen()?;
    Ok(empty_return_value())
}

fn argument_count_error() -> crate::RuntimeError {
    runtime_descriptor_error(BUILTIN_NAME, &runmat_builtins::CLC_ERROR_ARG_COUNT)
}

fn empty_return_value() -> Value {
    Value::Tensor(Tensor::zeros(vec![0, 0]))
}

#[cfg(test)]
mod tests;

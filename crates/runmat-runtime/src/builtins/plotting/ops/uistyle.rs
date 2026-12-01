//! Language routes for `uistyle`, `addStyle` and `removeStyle`.
//!
//! The Style object and the table style transaction live with their owners
//! (`properties::ui_style`, `state::app_table::styles`); these builtins only
//! admit the call and its output count.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::Value;

use super::properties::ui_style;
use super::state::app_table::styles;

fn no_outputs(builtin: &'static str, requested: Option<usize>) -> BuiltinResult<()> {
    if requested.is_some_and(|count| count != 0) {
        return Err(failure(builtin, "returns no outputs", "TooManyOutputs"));
    }
    Ok(())
}

fn failure(builtin: &'static str, detail: &str, id: &str) -> RuntimeError {
    crate::build_runtime_error(format!("{builtin}: {detail}"))
        .with_builtin(builtin)
        .with_identifier(format!("RunMat:{builtin}:{id}"))
        .build()
}

fn selected<'a>(
    runtime: Option<&'a RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<&'a RuntimeContext> {
    runtime.ok_or_else(|| failure(builtin, "requires a selected session", "Unavailable"))
}

#[runmat_macros::runtime_builtin(
    name = "uistyle",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::uistyle"
)]
pub async fn uistyle_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(failure("uistyle", "returns one Style", "TooManyOutputs"));
    }
    let runtime = selected(runtime.as_ref(), "uistyle")?;
    ui_style::construct(runtime, arguments.view())
}

#[runmat_macros::runtime_builtin(
    name = "addStyle",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::uistyle"
)]
pub async fn add_style_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<Value> {
    no_outputs("addStyle", requested_outputs)?;
    let runtime = selected(runtime.as_ref(), "addStyle")?;
    styles::add_arguments(runtime, arguments.view()).await?;
    Ok(Value::output_list(Vec::new()))
}

#[runmat_macros::runtime_builtin(
    name = "removeStyle",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::uistyle"
)]
pub async fn remove_style_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<Value> {
    no_outputs("removeStyle", requested_outputs)?;
    let runtime = selected(runtime.as_ref(), "removeStyle")?;
    styles::remove_arguments(runtime, arguments.view()).await?;
    Ok(Value::output_list(Vec::new()))
}

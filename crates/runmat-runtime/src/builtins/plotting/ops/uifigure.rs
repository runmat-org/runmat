//! Create an app figure through the shared graphics registry.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_builtins::{UIFIGURE_DESCRIPTOR, UIFIGURE_ERROR_TOO_MANY_OUTPUTS};

use super::coordinate_admission::{terminal, CoordinateWork};
use super::properties::prepare_app_figure;
use super::state::create_app_figure;

const BUILTIN: &str = "uifigure";

#[runmat_macros::runtime_builtin(
    name = "uifigure",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::uifigure"
)]
pub fn uifigure_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let _scope = runtime.as_ref().map(RuntimeContext::enter);
    crate::output_count::validate_fixed_outputs(
        &UIFIGURE_DESCRIPTOR,
        &UIFIGURE_ERROR_TOO_MANY_OUTPUTS,
        BUILTIN,
    )
    .map_err(terminal)?;
    let work = CoordinateWork::admit(runtime.as_ref(), BUILTIN)?;
    let (initial, tag) = prepare_app_figure(arguments.view(), BUILTIN).map_err(terminal)?;
    create_app_figure(initial, tag, || work.check()).map_err(terminal)
}

#[cfg(test)]
#[path = "uifigure/tests.rs"]
mod tests;

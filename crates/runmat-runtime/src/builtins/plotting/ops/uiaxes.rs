//! Create app axes through the shared Figure registry and coordinate renderer.

use super::coordinate_admission::{terminal, CoordinateWork};
use super::properties::prepare_app_axes;
use super::state::{create_app_axes, create_grid_app_axes};
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_builtins::{UIAXES_DESCRIPTOR, UIAXES_ERROR_TOO_MANY_OUTPUTS};

const BUILTIN: &str = "uiaxes";

#[runmat_macros::runtime_builtin(
    name = "uiaxes",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::uiaxes"
)]
pub fn uiaxes_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let _scope = runtime.as_ref().map(RuntimeContext::enter);
    crate::output_count::validate_fixed_outputs(
        &UIAXES_DESCRIPTOR,
        &UIAXES_ERROR_TOO_MANY_OUTPUTS,
        BUILTIN,
    )
    .map_err(terminal)?;
    let work = CoordinateWork::admit(runtime.as_ref(), BUILTIN)?;
    let plan = prepare_app_axes(runtime.as_ref(), arguments, BUILTIN).map_err(terminal)?;
    if plan
        .parent
        .as_ref()
        .is_some_and(|parent| parent.parent_slot().is_some())
    {
        return create_grid_app_axes(
            runtime
                .as_ref()
                .expect("selected grid parent requires its runtime"),
            &work,
            plan.parent.expect("selected grid present"),
            plan.edits,
        )
        .map_err(terminal);
    }
    create_app_axes(runtime.as_ref(), plan.parent, plan.edits, || work.check()).map_err(terminal)
}

#[cfg(test)]
#[path = "uiaxes/tests.rs"]
mod tests;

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
pub async fn uiaxes_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let (axes, deferred) = {
        let _scope = runtime.as_ref().map(RuntimeContext::enter);
        construct(runtime.as_ref(), arguments)?
    };
    // Deferred Name/Value pairs apply (and are checked) with or without a
    // Runtime; only the CreateFcn needs one.
    if !deferred.is_empty() {
        if let Err(error) = super::properties::set_receiver_properties_with_runtime(
            runtime.as_ref(),
            axes.value(),
            crate::call::FunctionArgumentView::from_slice(&deferred),
            BUILTIN,
        )
        .await
        {
            // A refused Name/Value pair leaves no partial UIAxes behind.
            let _ = super::state::app_axes::try_delete(runtime.as_ref(), axes.value()).await;
            return Err(error);
        }
    }
    let Some(runtime) = runtime.as_ref() else {
        return Ok(axes);
    };
    if let Some(selection) = super::properties::select_graphics_property(axes.value(), BUILTIN)? {
        super::state::axes_language::run_lifecycle(runtime, &selection, true, BUILTIN).await?;
    }
    Ok(axes)
}

fn construct(
    runtime: Option<&RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<(RootedValue, Vec<runmat_value::Value>)> {
    crate::output_count::validate_fixed_outputs(
        &UIAXES_DESCRIPTOR,
        &UIAXES_ERROR_TOO_MANY_OUTPUTS,
        BUILTIN,
    )
    .map_err(terminal)?;
    let work = CoordinateWork::admit(runtime, BUILTIN)?;
    let mut plan = prepare_app_axes(runtime, arguments, BUILTIN).map_err(terminal)?;
    let deferred = std::mem::take(&mut plan.deferred);
    if plan
        .parent
        .as_ref()
        .is_some_and(|parent| parent.parent_slot().is_some())
    {
        return create_grid_app_axes(
            runtime.expect("selected grid parent requires its runtime"),
            &work,
            plan.parent.expect("selected grid present"),
            plan.edits,
        )
        .map(|axes| (axes, deferred))
        .map_err(terminal);
    }
    create_app_axes(runtime, plan.parent, plan.edits, || work.check())
        .map(|axes| (axes, deferred))
        .map_err(terminal)
}

#[cfg(test)]
#[path = "uiaxes/tests.rs"]
mod tests;

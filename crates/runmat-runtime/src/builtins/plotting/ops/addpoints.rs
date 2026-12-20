//! MATLAB-compatible `addpoints` builtin.

use runmat_builtins::{ADDPOINTS_DESCRIPTOR, ADDPOINTS_ERROR_TOO_MANY_OUTPUTS};

use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use super::op_common::line_inputs::NumericInput;
use super::plotting_error;
use super::properties::{resolve_plot_handle, PlotHandle};
use super::state::{append_points_to_animated_line, PlotChildHandleState};
use crate::builtins::common::tensor as tensor_utils;
use crate::BuiltinResult;

const BUILTIN_NAME: &str = "addpoints";

#[runtime_builtin(
    name = "addpoints",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::addpoints"
)]
pub async fn addpoints_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<String> {
    {
        let _scope = runtime.as_ref().map(|runtime| runtime.enter());
        crate::output_count::validate_fixed_outputs(
            &ADDPOINTS_DESCRIPTOR,
            &ADDPOINTS_ERROR_TOO_MANY_OUTPUTS,
            "addpoints",
        )
        .map_err(super::coordinate_admission::terminal)?;
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "addpoints")?;
    let result = if let Some(runtime) = runtime.as_ref() {
        runtime.scope(addpoints_impl(arguments.view(), &work)).await
    } else {
        addpoints_impl(arguments.view(), &work).await
    };
    work.finish(result)
}

async fn addpoints_impl(
    args: crate::call::FunctionArgumentView<'_>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<String> {
    if args.len() != 3 && args.len() != 4 {
        return Err(addpoints_err(
            "expected addpoints(an, x, y) or addpoints(an, x, y, z)",
        ));
    }

    let state = match resolve_plot_handle(&args[0], BUILTIN_NAME)? {
        PlotHandle::PlotChild(_, child) => match *child {
            PlotChildHandleState::AnimatedLine(state) => state,
            _ => {
                return Err(addpoints_err(
                    "first argument must be an animatedline handle",
                ))
            }
        },
        _ => {
            return Err(addpoints_err(
                "first argument must be an animatedline handle",
            ))
        }
    };

    let x = numeric_vector(args[1].clone(), "X", work).await?;
    let y = numeric_vector(args[2].clone(), "Y", work).await?;
    let z = if args.len() == 4 {
        Some(numeric_vector(args[3].clone(), "Z", work).await?)
    } else {
        None
    };
    work.check()?;
    append_points_to_animated_line(&state, x, y, z)
        .map_err(|err| plotting_error(BUILTIN_NAME, err))?;
    Ok("ok".to_string())
}

async fn numeric_vector(
    value: Value,
    name: &str,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<Vec<f64>> {
    if matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
        return Err(addpoints_err(format!("{name} must not be logical data")));
    }
    let tensor = NumericInput::from_value(value, BUILTIN_NAME)?
        .into_tensor_async(BUILTIN_NAME)
        .await?;
    work.check()?;
    if !is_vector_tensor(&tensor) {
        return Err(addpoints_err(format!("{name} must be a scalar or vector")));
    }
    Ok(tensor_utils::tensor_into_values_f64(tensor))
}

fn is_vector_tensor(tensor: &Tensor) -> bool {
    (tensor.rows() == 1 || tensor.cols() == 1)
        && tensor.shape().iter().skip(2).all(|&extent| extent == 1)
}

fn addpoints_err(detail: impl AsRef<str>) -> crate::RuntimeError {
    plotting_error(BUILTIN_NAME, detail.as_ref().to_string())
}

#[cfg(test)]
#[path = "addpoints_tests.rs"]
mod tests;

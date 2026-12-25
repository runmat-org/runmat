//! Per-axes hold policy through the shared graphics state.
use super::op_common::axes_target::{prepare_axes_call, PreparedAxesTarget};
use super::op_common::cmd_parsing::parse_hold_mode;
use super::state::{set_hold_for_axes_target, HoldMode};
use runmat_builtins::{HOLD_DESCRIPTOR, HOLD_ERROR_TOO_MANY_OUTPUTS};
use runmat_value::Value;
#[runmat_macros::runtime_builtin(
    name = "hold",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::hold"
)]
pub fn hold_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &HOLD_DESCRIPTOR,
        &HOLD_ERROR_TOO_MANY_OUTPUTS,
        "hold",
    )?;
    hold_state(runtime.as_ref(), args).map_err(|mut error| {
        if error.identifier.is_none() {
            error.identifier = Some("RunMat:hold:InvalidArgument".into());
        }
        error.context = error.context.with_builtin("hold");
        error
    })
}

fn hold_state(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let (axes_target, rest) =
        if args.len() == 1 && !matches!(args.first(), Some(Value::HandleObject(_))) {
            (PreparedAxesTarget::current(runtime), args.view())
        } else {
            prepare_axes_call(runtime, "hold", args.view())?
        };
    let mode = match rest.len() {
        0 => HoldMode::Toggle,
        1 => parse_hold_mode(&rest[0])?,
        _ => {
            return Err(crate::builtins::plotting::plotting_error(
                "hold",
                "hold: expected an optional axes handle followed by an optional mode",
            ))
        }
    };
    let target = axes_target.resolve("hold")?;
    set_hold_for_axes_target(&target, mode)
        .map_err(|source| super::plotting_error_with_source("hold", source.to_string(), source))?;
    Ok(Value::output_list(Vec::new()))
}

#[cfg(test)]
pub(crate) fn hold_builtin_source(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    hold_builtin(
        None,
        crate::call::BuiltinArguments::from_borrowed(&args, None)?,
    )
}

#[cfg(test)]
#[path = "hold_tests.rs"]
mod tests;

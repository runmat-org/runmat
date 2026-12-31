//! Select a y ruler without replacing the target axes.
use super::op_common::{axes_target::prepare_axes_call, cmd_parsing::as_lower_str};
use runmat_builtins::{YYAXIS_DESCRIPTOR, YYAXIS_ERROR_TOO_MANY_OUTPUTS};
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "yyaxis",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::yyaxis"
)]
pub fn yyaxis_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &YYAXIS_DESCRIPTOR,
        &YYAXIS_ERROR_TOO_MANY_OUTPUTS,
        "yyaxis",
    )?;
    let invalid = || {
        crate::runtime_error::semantic_error(
            "RunMat:yyaxis:InvalidArgument",
            "yyaxis: expected an optional axes handle followed by 'left' or 'right'",
        )
    };
    let (target, rest) = prepare_axes_call(runtime.as_ref(), "yyaxis", args.view())?;
    if rest.len() != 1 || !YYAXIS_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(invalid());
    }
    let right = match as_lower_str(&rest[0])
        .map_err(|source| super::plotting_error_with_source("yyaxis", source.to_string(), source))?
        .as_deref()
    {
        Some("left") => false,
        Some("right") => true,
        _ => return Err(invalid()),
    };
    let target = target.resolve("yyaxis")?;
    super::state::select_y_side_for_target(&target, right).map_err(|source| {
        super::plotting_error_with_source("yyaxis", source.to_string(), source)
    })?;
    Ok(Value::output_list(Vec::new()))
}

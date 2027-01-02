use runmat_value::Value;

use super::axis_ticks::TickAxis;
use super::op_common::tick_property::{bind, TickCall};
use super::state::{
    axis_tick_formats_snapshot_for_axes_for_property, set_axis_tick_formats_for_axes_for_property,
};
use super::{plotting_error, plotting_error_with_source};

use crate::builtins::plotting::style::value_as_string;
use crate::BuiltinResult;

const DEFAULT_TICK_FORMAT: &str = "%g";

pub fn axis_tick_format_builtin(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    axis: TickAxis,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    match bind(runtime, builtin, &args)? {
        TickCall::Query(target) => query_format(builtin, axis, &target.resolve(builtin)?),
        TickCall::Set(targets, value) => {
            let format = format_from_value(value, builtin)?;
            super::op_common::axes_output::validate_setter_output(builtin)?;
            for target in targets {
                set_format(builtin, axis, &target.resolve(builtin)?, format.clone())?;
            }
            Ok(Value::string(format))
        }
    }
}

fn query_format(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let (handle, index) = target.coordinates();
    let (x, y) =
        axis_tick_formats_snapshot_for_axes_for_property(target.authority(), handle, index)
            .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
    Ok(Value::string(
        match axis {
            TickAxis::X => x,
            TickAxis::Y => y,
        }
        .unwrap_or_else(|| DEFAULT_TICK_FORMAT.into()),
    ))
}

fn set_format(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
    format: String,
) -> BuiltinResult<()> {
    let (handle, index) = target.coordinates();
    let property = target.authority();
    let (x, y) = axis_tick_formats_snapshot_for_axes_for_property(property, handle, index)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
    let (x, y) = match axis {
        TickAxis::X => (Some(format), y),
        TickAxis::Y => (x, Some(format)),
    };
    set_axis_tick_formats_for_axes_for_property(property, handle, index, x, y)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))
}

fn format_from_value(value: &Value, builtin: &'static str) -> BuiltinResult<String> {
    let format = match value {
        Value::StringArray(_) => {
            crate::builtins::common::validation::value_text_scalar_string(value)
        }
        _ => value_as_string(value).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?,
    }
    .ok_or_else(|| {
        plotting_error(
            builtin,
            format!("{builtin}: tick format must be a string scalar"),
        )
    })?;
    Ok(runmat_plot::core::plot_renderer::plot_utils::canonical_tick_label_format(&format))
}

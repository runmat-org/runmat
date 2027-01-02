use runmat_value::Value;

use super::axis_ticks::TickAxis;
use super::op_common::tick_property::{bind, TickCall};
use super::state::{
    axis_tick_angles_snapshot_for_axes_for_property, set_axis_tick_angles_for_axes_for_property,
};
use super::{plotting_error, plotting_error_with_source};
use crate::builtins::common::tensor;
use crate::BuiltinResult;

pub fn axis_tick_angle_builtin(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    axis: TickAxis,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    match bind(runtime, builtin, &args)? {
        TickCall::Query(target) => query_angle(builtin, axis, &target.resolve(builtin)?),
        TickCall::Set(targets, value) => {
            let angle = angle_from_value(value, builtin)?;
            super::op_common::axes_output::validate_setter_output(builtin)?;
            for target in targets {
                set_angle(builtin, axis, &target.resolve(builtin)?, angle)?;
            }
            Ok(Value::Num(angle))
        }
    }
}

fn query_angle(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
) -> BuiltinResult<Value> {
    let (handle, index) = target.coordinates();
    let (x, y) = axis_tick_angles_snapshot_for_axes_for_property(target.authority(), handle, index)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
    Ok(Value::Num(match axis {
        TickAxis::X => x.unwrap_or(0.0),
        TickAxis::Y => y.unwrap_or(0.0),
    }))
}

fn set_angle(
    builtin: &'static str,
    axis: TickAxis,
    target: &super::state::ResolvedAxesTarget,
    angle: f64,
) -> BuiltinResult<()> {
    let (handle, index) = target.coordinates();
    let property = target.authority();
    let (x, y) = axis_tick_angles_snapshot_for_axes_for_property(property, handle, index)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))?;
    let (x, y) = match axis {
        TickAxis::X => (Some(angle), y),
        TickAxis::Y => (x, Some(angle)),
    };
    set_axis_tick_angles_for_axes_for_property(property, handle, index, x, y)
        .map_err(|err| plotting_error_with_source(builtin, format!("{builtin}: {err}"), err))
}

fn angle_from_value(value: &Value, builtin: &'static str) -> BuiltinResult<f64> {
    let angle = scalar_numeric_value(value)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: tick angle must be numeric")))?;
    if angle.is_finite() {
        Ok(angle)
    } else {
        Err(plotting_error(
            builtin,
            format!("{builtin}: tick angle must be finite"),
        ))
    }
}

fn scalar_numeric_value(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            Some(tensor::tensor_value_f64(tensor, 0))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{IntegerStorage, Tensor};

    #[test]
    fn axis_tick_angle_scalar_reads_typed_integer_storage_exactly() {
        let tensor = Tensor::new_integer(IntegerStorage::I16(vec![45]), vec![1, 1]).unwrap();

        assert_eq!(scalar_numeric_value(&Value::Tensor(tensor)), Some(45.0));
    }
}
